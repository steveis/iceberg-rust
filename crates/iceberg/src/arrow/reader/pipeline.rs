// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! The main `ArrowReader` pipeline: reading a stream of `FileScanTask`s,
//! opening Parquet files and resolving schemas, then wiring projection,
//! predicates, row-group / row selection, and delete handling into a stream
//! of transformed Arrow `RecordBatch`es.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use futures::{StreamExt, TryStreamExt};
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowReaderMetadata, ArrowReaderOptions, RowFilter,
};
use parquet::arrow::{PARQUET_FIELD_ID_META_KEY, ParquetRecordBatchStreamBuilder};

use super::{
    ArrowFileReader, ArrowReader, ParquetReadOptions, add_fallback_field_ids_to_arrow_schema,
    apply_name_mapping_to_arrow_schema,
};
use crate::arrow::caching_delete_file_loader::CachingDeleteFileLoader;
use crate::arrow::int96::coerce_int96_timestamps;
use crate::arrow::record_batch_transformer::RecordBatchTransformerBuilder;
use crate::arrow::scan_metrics::{CountingFileRead, ScanMetrics, ScanResult};
use crate::error::Result;
use crate::io::{FileIO, FileMetadata, FileRead};
use crate::metadata_columns::{RESERVED_FIELD_ID_FILE, is_metadata_field};
use crate::scan::{ArrowRecordBatchStream, FileScanTask, FileScanTaskStream};
use crate::spec::Datum;
use crate::{Error, ErrorKind};

impl ArrowReader {
    /// Take a stream of FileScanTasks and reads all the files.
    /// Returns a [`ScanResult`] containing the record batch stream and scan metrics.
    pub fn read(self, tasks: FileScanTaskStream) -> Result<ScanResult> {
        let concurrency_limit_data_files = self.concurrency_limit_data_files;
        let scan_metrics = ScanMetrics::new();

        let task_reader = FileScanTaskReader {
            batch_size: self.batch_size,
            file_io: self.file_io,
            delete_file_loader: self
                .delete_file_loader
                .with_scan_metrics(scan_metrics.clone()),
            row_group_filtering_enabled: self.row_group_filtering_enabled,
            row_selection_enabled: self.row_selection_enabled,
            scan_row_filter: self.scan_row_filter,
            parquet_read_options: self.parquet_read_options,
            scan_metrics: scan_metrics.clone(),
            metadata_cache: FileMetadataCache::default(),
        };

        // Fast-path for single concurrency to avoid overhead of try_flatten_unordered
        let stream: ArrowRecordBatchStream = if concurrency_limit_data_files == 1 {
            Box::pin(
                tasks
                    .and_then(move |task| task_reader.clone().process(task))
                    .map_err(|err| {
                        Error::new(ErrorKind::Unexpected, "file scan task generate failed")
                            .with_source(err)
                    })
                    .try_flatten(),
            )
        } else {
            Box::pin(
                tasks
                    .map_ok(move |task| task_reader.clone().process(task))
                    .map_err(|err| {
                        Error::new(ErrorKind::Unexpected, "file scan task generate failed")
                            .with_source(err)
                    })
                    .try_buffer_unordered(concurrency_limit_data_files)
                    .try_flatten_unordered(concurrency_limit_data_files),
            )
        };

        Ok(ScanResult::new(stream, scan_metrics))
    }
}

/// Per-scan state for processing [`FileScanTask`]s. Created once per
/// [`ArrowReader::read`] call and cloned per task.
#[derive(Clone)]
struct FileScanTaskReader {
    batch_size: Option<usize>,
    file_io: FileIO,
    delete_file_loader: CachingDeleteFileLoader,
    row_group_filtering_enabled: bool,
    row_selection_enabled: bool,
    scan_row_filter: bool,
    parquet_read_options: ParquetReadOptions,
    scan_metrics: ScanMetrics,
    metadata_cache: FileMetadataCache,
}

/// ARGON: ONE LOAD OF A DATA FILE'S PARQUET METADATA PER SCAN, SHARED BY ITS
/// SPLITS. The planner cuts a large data file into splits of
/// `DEFAULT_SPLIT_SIZE` (`scan/mod.rs`), each its own `FileScanTask`, and
/// until this cache each task read and parsed the file's whole footer (and its
/// page indexes) for itself: a 532 MB file of 118 row groups x 40 columns is
/// about 64 splits, so one scan read its 636 KB footer and 324 KB of indexes
/// about 64 times and held up to one parsed copy per task in flight
/// (measured by ArgonDB on a box). Now the first task of a file loads it and
/// every other task of that file awaits and clones the same
/// `ArrowReaderMetadata` (an `Arc` inside).
/// An entry lives only while a task of its file holds it (a `Weak` here, the
/// `Arc` in each task's stream), so a scan of many files holds no more parsed
/// footers than it has files open, and nothing outlives the scan. The key is
/// the path and the three preload choices, so a task that needs the page
/// index never shares a load made without it.
#[derive(Clone, Default)]
struct FileMetadataCache {
    entries: Arc<Mutex<HashMap<MetadataKey, Weak<MetadataCell>>>>,
}

type MetadataCell = tokio::sync::OnceCell<ArrowReaderMetadata>;
type MetadataKey = (String, bool, bool, bool);

impl FileMetadataCache {
    /// The shared cell for `path` under `options`, made if no live task holds one.
    fn cell(&self, path: &str, options: &ParquetReadOptions) -> Arc<MetadataCell> {
        let key = (
            path.to_string(),
            options.preload_column_index,
            options.preload_offset_index,
            options.preload_page_index,
        );
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cell) = entries.get(&key).and_then(Weak::upgrade) {
            return cell;
        }
        entries.retain(|_, w| w.strong_count() > 0);
        let cell = Arc::new(MetadataCell::new());
        entries.insert(key, Arc::downgrade(&cell));
        cell
    }
}

impl FileScanTaskReader {
    /// The Parquet read options of one task: the page index where a row
    /// selection uses it (as before), and the column and offset indexes only
    /// where this task can use them (ARGON, below).
    fn read_options_for(&self, task: &FileScanTask) -> ParquetReadOptions {
        let should_load_page_index =
            (self.row_selection_enabled && task.predicate.is_some()) || !task.deletes.is_empty();
        let mut parquet_read_options = self.parquet_read_options;
        parquet_read_options.preload_page_index = should_load_page_index;
        // ARGON: THE COLUMN AND OFFSET INDEXES ONLY WHERE THIS TASK USES THEM.
        // They feed page-level skipping, which needs a row selection: one built
        // from the scan's predicate (`row_selection_enabled`), from positional
        // deletes, or from a parquet `RowFilter` (the scan's predicate unless
        // `with_scan_row_filter(false)`, or an equality-delete predicate). A
        // task with none of them reads whole column chunks of its selected row
        // groups and never consults either index, yet loaded and parsed both at
        // every open (`preload_column_index` / `preload_offset_index` default
        // true, `options.rs`): 324 KB a file of 118 row groups x 40 columns.
        let uses_page_indexes =
            should_load_page_index || (self.scan_row_filter && task.predicate.is_some());
        if !uses_page_indexes {
            parquet_read_options.preload_column_index = false;
            parquet_read_options.preload_offset_index = false;
        }

        parquet_read_options
    }

    async fn process(self, task: FileScanTask) -> Result<ArrowRecordBatchStream> {
        let parquet_read_options = self.read_options_for(&task);

        let delete_filter_rx = self
            .delete_file_loader
            .load_deletes(&task.deletes, Arc::clone(&task.schema));

        // Open the Parquet file, its metadata loaded once per scan for all its
        // splits (ARGON: `FileMetadataCache`); `metadata_hold` keeps the shared
        // load alive for as long as this task's stream is.
        let metadata_hold = self
            .metadata_cache
            .cell(&task.data_file_path, &parquet_read_options);
        let (parquet_file_reader, arrow_metadata) = ArrowReader::open_parquet_file_shared(
            &task.data_file_path,
            &self.file_io,
            task.file_size_in_bytes,
            parquet_read_options,
            self.scan_metrics.bytes_read_counter(),
            &metadata_hold,
            &self.scan_metrics,
        )
        .await?;

        // Check if Parquet file has embedded field IDs
        // Corresponds to Java's ParquetSchemaUtil.hasIds()
        // Reference: parquet/src/main/java/org/apache/iceberg/parquet/ParquetSchemaUtil.java:118
        let missing_field_ids = arrow_metadata
            .schema()
            .fields()
            .iter()
            .next()
            .is_some_and(|f| f.metadata().get(PARQUET_FIELD_ID_META_KEY).is_none());

        // Position-based fallback applies only when the file has no embedded field IDs
        // AND no name mapping is available. With a name mapping, field IDs are assigned
        // to the Arrow schema below, and projection/predicate planning must use them
        // (see #2403).
        let use_position_fallback = missing_field_ids && task.name_mapping.is_none();

        // Three-branch schema resolution strategy matching Java's ReadConf constructor
        //
        // Per Iceberg spec Column Projection rules:
        // "Columns in Iceberg data files are selected by field id. The table schema's column
        //  names and order may change after a data file is written, and projection must be done
        //  using field ids."
        // https://iceberg.apache.org/spec/#column-projection
        //
        // When Parquet files lack field IDs (e.g., Hive/Spark migrations via add_files),
        // we must assign field IDs BEFORE reading data to enable correct projection.
        //
        // Java's ReadConf determines field ID strategy:
        // - Branch 1: hasIds(fileSchema) → trust embedded field IDs, use pruneColumns()
        // - Branch 2: nameMapping present → applyNameMapping(), then pruneColumns()
        // - Branch 3: fallback → addFallbackIds(), then pruneColumnsFallback()
        let arrow_metadata = if missing_field_ids {
            // Parquet file lacks field IDs - must assign them before reading
            let arrow_schema = if let Some(name_mapping) = &task.name_mapping {
                // Branch 2: Apply name mapping to assign correct Iceberg field IDs
                // Per spec rule #2: "Use schema.name-mapping.default metadata to map field id
                // to columns without field id"
                // Corresponds to Java's ParquetSchemaUtil.applyNameMapping()
                apply_name_mapping_to_arrow_schema(
                    Arc::clone(arrow_metadata.schema()),
                    name_mapping,
                )?
            } else {
                // Branch 3: No name mapping - use position-based fallback IDs
                // Corresponds to Java's ParquetSchemaUtil.addFallbackIds()
                add_fallback_field_ids_to_arrow_schema(arrow_metadata.schema())
            };

            let options = ArrowReaderOptions::new().with_schema(arrow_schema);
            ArrowReaderMetadata::try_new(Arc::clone(arrow_metadata.metadata()), options).map_err(
                |e| {
                    Error::new(
                        ErrorKind::Unexpected,
                        "Failed to create ArrowReaderMetadata with field ID schema",
                    )
                    .with_source(e)
                },
            )?
        } else {
            // Branch 1: File has embedded field IDs - trust them
            arrow_metadata
        };

        // Coerce INT96 timestamp columns to the resolution specified by the Iceberg schema.
        // This must happen before building the stream reader to avoid i64 overflow in arrow-rs.
        let arrow_metadata = if let Some(coerced_schema) =
            coerce_int96_timestamps(arrow_metadata.schema(), &task.schema)
        {
            let options = ArrowReaderOptions::new().with_schema(Arc::clone(&coerced_schema));
            ArrowReaderMetadata::try_new(Arc::clone(arrow_metadata.metadata()), options).map_err(
                |e| {
                    Error::new(
                        ErrorKind::Unexpected,
                        format!(
                            "Failed to create ArrowReaderMetadata with INT96-coerced schema: {coerced_schema}"
                        ),
                    )
                    .with_source(e)
                },
            )?
        } else {
            arrow_metadata
        };

        // Build the stream reader, reusing the already-opened file reader
        let mut record_batch_stream_builder =
            ParquetRecordBatchStreamBuilder::new_with_metadata(parquet_file_reader, arrow_metadata);

        // Filter out metadata fields for Parquet projection (they don't exist in files)
        let project_field_ids_without_metadata: Vec<i32> = task
            .project_field_ids
            .iter()
            .filter(|&&id| !is_metadata_field(id))
            .copied()
            .collect();

        // Create projection mask based on field IDs
        // - If file has embedded IDs: field-ID-based projection
        // - If name mapping applied: field-ID-based projection using the IDs the name
        //   mapping assigned to the Arrow schema
        // - Otherwise: position-based fallback projection
        let projection_mask = ArrowReader::get_arrow_projection_mask(
            &project_field_ids_without_metadata,
            &task.schema,
            record_batch_stream_builder.parquet_schema(),
            record_batch_stream_builder.schema(),
            use_position_fallback, // Whether to use position-based (true) or field-ID-based (false) projection
        )?;

        record_batch_stream_builder =
            record_batch_stream_builder.with_projection(projection_mask.clone());

        // RecordBatchTransformer performs any transformations required on the RecordBatches
        // that come back from the file, such as type promotion, default column insertion,
        // column re-ordering, partition constants, and virtual field addition (like _file)
        let mut record_batch_transformer_builder =
            RecordBatchTransformerBuilder::new(task.schema_ref(), task.project_field_ids());

        // Add the _file metadata column if it's in the projected fields
        if task.project_field_ids().contains(&RESERVED_FIELD_ID_FILE) {
            let file_datum = Datum::string(task.data_file_path.clone());
            record_batch_transformer_builder =
                record_batch_transformer_builder.with_constant(RESERVED_FIELD_ID_FILE, file_datum);
        }

        if let (Some(partition_spec), Some(partition_data)) =
            (task.partition_spec.clone(), task.partition.clone())
        {
            record_batch_transformer_builder =
                record_batch_transformer_builder.with_partition(partition_spec, partition_data)?;
        }

        let mut record_batch_transformer = record_batch_transformer_builder.build();

        if let Some(batch_size) = self.batch_size {
            record_batch_stream_builder = record_batch_stream_builder.with_batch_size(batch_size);
        }

        let delete_filter = delete_filter_rx.await.unwrap()?;
        let delete_predicate = delete_filter.build_equality_delete_predicate(&task).await?;
        // ARGON: the equality-delete files loaded as hash sets
        // (`eq_delete_set.rs`) are NOT folded into the predicate below — each
        // is its own row-filter predicate, one membership probe per row.
        let eq_delete_sets = delete_filter.equality_delete_sets(&task).await?;

        // In addition to the optional predicate supplied in the `FileScanTask`,
        // we also have an optional predicate resulting from equality delete files.
        // If both are present, we logical-AND them together to form a single filter
        // predicate that we can pass to the `RecordBatchStreamBuilder`.
        // ARGON: the combined predicate is attached as a parquet `RowFilter`
        // unless the caller asked for none (`with_scan_row_filter(false)`)
        // and no equality-delete predicate is part of it: a delete predicate
        // must reach every row, so its file keeps the `RowFilter` as before.
        let attach_row_filter = self.scan_row_filter || delete_predicate.is_some();
        let final_predicate = match (&task.predicate, delete_predicate) {
            (None, None) => None,
            (Some(predicate), None) => Some(predicate.clone()),
            (None, Some(ref predicate)) => Some(predicate.clone()),
            (Some(filter_predicate), Some(delete_predicate)) => {
                Some(filter_predicate.clone().and(delete_predicate))
            }
        };

        // There are three possible sources for potential lists of selected RowGroup indices,
        // and two for `RowSelection`s.
        // Selected RowGroup index lists can come from three sources:
        //   * When task.start and task.length specify a byte range (file splitting);
        //   * When there are equality delete files that are applicable;
        //   * When there is a scan predicate and row_group_filtering_enabled = true.
        // `RowSelection`s can be created in either or both of the following cases:
        //   * When there are positional delete files that are applicable;
        //   * When there is a scan predicate and row_selection_enabled = true
        // Note that row group filtering from predicates only happens when
        // there is a scan predicate AND row_group_filtering_enabled = true,
        // but we perform row selection filtering if there are applicable
        // equality delete files OR (there is a scan predicate AND row_selection_enabled),
        // since the only implemented method of applying positional deletes is
        // by using a `RowSelection`.
        let mut selected_row_group_indices = None;
        let mut row_selection = None;

        // Filter row groups based on byte range from task.start and task.length.
        // If both start and length are 0, read the entire file (backwards compatibility).
        if task.start != 0 || task.length != 0 {
            let byte_range_filtered_row_groups = ArrowReader::filter_row_groups_by_byte_range(
                record_batch_stream_builder.metadata(),
                task.start,
                task.length,
            )?;
            selected_row_group_indices = Some(byte_range_filtered_row_groups);
        }

        let mut row_filter_predicates: Vec<Box<dyn ArrowPredicate>> = Vec::new();
        if let Some(predicate) = final_predicate {
            let (iceberg_field_ids, field_id_map) = ArrowReader::build_field_id_set_and_map(
                record_batch_stream_builder.parquet_schema(),
                record_batch_stream_builder.schema(),
                &predicate,
                use_position_fallback,
            )?;

            if attach_row_filter {
                row_filter_predicates.push(ArrowReader::get_arrow_predicate(
                    &predicate,
                    record_batch_stream_builder.parquet_schema(),
                    &iceberg_field_ids,
                    &field_id_map,
                )?);
            }

            if self.row_group_filtering_enabled {
                let predicate_filtered_row_groups = ArrowReader::get_selected_row_group_indices(
                    &predicate,
                    record_batch_stream_builder.metadata(),
                    &field_id_map,
                    &task.schema,
                )?;

                // Merge predicate-based filtering with byte range filtering (if present)
                // by taking the intersection of both filters
                selected_row_group_indices = match selected_row_group_indices {
                    Some(byte_range_filtered) => {
                        // Keep only row groups that are in both filters
                        let intersection: Vec<usize> = byte_range_filtered
                            .into_iter()
                            .filter(|idx| predicate_filtered_row_groups.contains(idx))
                            .collect();
                        Some(intersection)
                    }
                    None => Some(predicate_filtered_row_groups),
                };
            }

            if self.row_selection_enabled {
                row_selection = ArrowReader::get_row_selection_for_filter_predicate(
                    &predicate,
                    record_batch_stream_builder.metadata(),
                    &selected_row_group_indices,
                    &field_id_map,
                    &task.schema,
                )?;
            }
        }

        if !eq_delete_sets.is_empty() {
            let field_id_map = ArrowReader::build_field_id_map_for(
                record_batch_stream_builder.parquet_schema(),
                record_batch_stream_builder.schema(),
                use_position_fallback,
            )?;
            for set in &eq_delete_sets {
                row_filter_predicates.push(
                    set.arrow_predicate(
                        record_batch_stream_builder.parquet_schema(),
                        &field_id_map,
                    ),
                );
            }
        }
        if !row_filter_predicates.is_empty() {
            record_batch_stream_builder =
                record_batch_stream_builder.with_row_filter(RowFilter::new(row_filter_predicates));
        }

        let positional_delete_indexes = delete_filter.get_delete_vector(&task);

        if let Some(positional_delete_indexes) = positional_delete_indexes {
            let delete_row_selection = {
                let positional_delete_indexes = positional_delete_indexes.lock().unwrap();

                ArrowReader::build_deletes_row_selection(
                    record_batch_stream_builder.metadata().row_groups(),
                    &selected_row_group_indices,
                    &positional_delete_indexes,
                )
            }?;

            // merge the row selection from the delete files with the row selection
            // from the filter predicate, if there is one from the filter predicate
            row_selection = match row_selection {
                None => Some(delete_row_selection),
                Some(filter_row_selection) => {
                    Some(filter_row_selection.intersection(&delete_row_selection))
                }
            };
        }

        if let Some(row_selection) = row_selection {
            record_batch_stream_builder =
                record_batch_stream_builder.with_row_selection(row_selection);
        }

        if let Some(selected_row_group_indices) = selected_row_group_indices {
            record_batch_stream_builder =
                record_batch_stream_builder.with_row_groups(selected_row_group_indices);
        }

        // Build the batch stream and send all the RecordBatches that it generates
        // to the requester.
        let record_batch_stream = record_batch_stream_builder
            .build()?
            .map(move |batch| {
                let _hold = &metadata_hold;
                batch
            })
            .map(move |batch| match batch {
                Ok(batch) => {
                    // Process the record batch (type promotion, column reordering, virtual fields, etc.)
                    record_batch_transformer.process_record_batch(batch)
                }
                Err(err) => Err(err.into()),
            });

        Ok(Box::pin(record_batch_stream) as ArrowRecordBatchStream)
    }
}

impl ArrowReader {
    /// Opens a Parquet file and loads its metadata, wrapping the reader with
    /// [`CountingFileRead`] so all I/O is accumulated into `bytes_read`.
    pub(crate) async fn open_parquet_file(
        data_file_path: &str,
        file_io: &FileIO,
        file_size_in_bytes: u64,
        parquet_read_options: ParquetReadOptions,
        bytes_read: &Arc<AtomicU64>,
    ) -> Result<(ArrowFileReader, ArrowReaderMetadata)> {
        let parquet_file = file_io.new_input(data_file_path)?;
        let counting_reader =
            CountingFileRead::new(parquet_file.reader().await?, Arc::clone(bytes_read));
        Self::build_parquet_reader(
            Box::new(counting_reader),
            file_size_in_bytes,
            parquet_read_options,
        )
        .await
    }

    /// ARGON: [`Self::open_parquet_file`] with the metadata taken from `cell`
    /// when another split of the same file already loaded it, loaded into it
    /// (and counted in `loads`) when this split is the first.
    pub(crate) async fn open_parquet_file_shared(
        data_file_path: &str,
        file_io: &FileIO,
        file_size_in_bytes: u64,
        parquet_read_options: ParquetReadOptions,
        bytes_read: &Arc<AtomicU64>,
        cell: &tokio::sync::OnceCell<ArrowReaderMetadata>,
        metrics: &ScanMetrics,
    ) -> Result<(ArrowFileReader, ArrowReaderMetadata)> {
        let loads_index = parquet_read_options.preload_column_index
            || parquet_read_options.preload_offset_index
            || parquet_read_options.preload_page_index;
        let parquet_file = file_io.new_input(data_file_path)?;
        let counting_reader =
            CountingFileRead::new(parquet_file.reader().await?, Arc::clone(bytes_read));
        let mut reader = ArrowFileReader::new(
            FileMetadata {
                size: file_size_in_bytes,
            },
            Box::new(counting_reader),
        )
        .with_parquet_read_options(parquet_read_options);
        let arrow_metadata = cell
            .get_or_try_init(|| async {
                metrics.metadata_loads_counter().fetch_add(1, Ordering::Relaxed);
                if loads_index {
                    metrics
                        .page_index_loads_counter()
                        .fetch_add(1, Ordering::Relaxed);
                }
                ArrowReaderMetadata::load_async(&mut reader, Default::default())
                    .await
                    .map_err(|e| {
                        Error::new(ErrorKind::Unexpected, "Failed to load Parquet metadata")
                            .with_source(e)
                    })
            })
            .await?
            .clone();
        Ok((reader, arrow_metadata))
    }

    async fn build_parquet_reader(
        parquet_reader: Box<dyn FileRead>,
        file_size_in_bytes: u64,
        parquet_read_options: ParquetReadOptions,
    ) -> Result<(ArrowFileReader, ArrowReaderMetadata)> {
        let mut reader = ArrowFileReader::new(
            FileMetadata {
                size: file_size_in_bytes,
            },
            parquet_reader,
        )
        .with_parquet_read_options(parquet_read_options);

        let arrow_metadata = ArrowReaderMetadata::load_async(&mut reader, Default::default())
            .await
            .map_err(|e| {
                Error::new(ErrorKind::Unexpected, "Failed to load Parquet metadata").with_source(e)
            })?;

        Ok((reader, arrow_metadata))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs::File;
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::{Array, ArrayRef, RecordBatch};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;
    use tempfile::TempDir;

    use super::{FileMetadataCache, FileScanTaskReader, ParquetReadOptions};
    use crate::Runtime;
    use crate::arrow::ArrowReaderBuilder;
    use crate::arrow::caching_delete_file_loader::CachingDeleteFileLoader;
    use crate::arrow::scan_metrics::ScanMetrics;
    use crate::io::FileIO;
    use crate::scan::{FileScanTask, FileScanTaskStream};
    use crate::spec::{DataFileFormat, NestedField, PrimitiveType, Schema, SchemaRef, Type};

    // INT96 encoding: [nanos_low_u32, nanos_high_u32, julian_day_u32]
    // Julian day 2_440_588 = Unix epoch (1970-01-01)
    const UNIX_EPOCH_JULIAN: i64 = 2_440_588;
    const MICROS_PER_DAY: i64 = 86_400_000_000;
    // Noon on 3333-01-01 (Julian day 2_953_529) — outside the i64 nanosecond range (~1677-2262).
    const INT96_TEST_NANOS_WITHIN_DAY: u64 = 43_200_000_000_000;
    const INT96_TEST_JULIAN_DAY: u32 = 2_953_529;

    fn make_int96_test_value() -> (parquet::data_type::Int96, i64) {
        let mut val = parquet::data_type::Int96::new();
        val.set_data(
            (INT96_TEST_NANOS_WITHIN_DAY & 0xFFFFFFFF) as u32,
            (INT96_TEST_NANOS_WITHIN_DAY >> 32) as u32,
            INT96_TEST_JULIAN_DAY,
        );
        let expected_micros = (INT96_TEST_JULIAN_DAY as i64 - UNIX_EPOCH_JULIAN) * MICROS_PER_DAY
            + (INT96_TEST_NANOS_WITHIN_DAY / 1_000) as i64;
        (val, expected_micros)
    }

    async fn read_int96_batches(
        file_path: &str,
        schema: SchemaRef,
        project_field_ids: Vec<i32>,
    ) -> Vec<RecordBatch> {
        let file_io = FileIO::new_with_fs();
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current()).build();

        let file_size = std::fs::metadata(file_path).unwrap().len();
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(file_size)
            .with_start(0)
            .with_length(file_size)
            .with_data_file_path(file_path.to_string())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema)
            .with_project_field_ids(project_field_ids)
            .with_case_sensitive(false)
            .build();

        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        reader
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect()
            .await
            .unwrap()
    }

    // ArrowWriter cannot write INT96, so we use SerializedFileWriter directly.
    fn write_int96_parquet_file(
        table_location: &str,
        filename: &str,
        with_field_ids: bool,
    ) -> (String, Vec<i64>) {
        use parquet::basic::{Repetition, Type as PhysicalType};
        use parquet::data_type::{Int32Type, Int96, Int96Type};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::types::Type as SchemaType;

        let file_path = format!("{table_location}/{filename}");

        let mut ts_builder = SchemaType::primitive_type_builder("ts", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL);
        let mut id_builder = SchemaType::primitive_type_builder("id", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED);

        if with_field_ids {
            ts_builder = ts_builder.with_id(Some(1));
            id_builder = id_builder.with_id(Some(2));
        }

        let schema = SchemaType::group_type_builder("schema")
            .with_fields(vec![
                Arc::new(ts_builder.build().unwrap()),
                Arc::new(id_builder.build().unwrap()),
            ])
            .build()
            .unwrap();

        // Dates outside the i64 nanosecond range (~1677-2262) overflow without coercion.
        const NOON_NANOS: u64 = INT96_TEST_NANOS_WITHIN_DAY;
        const JULIAN_3333: u32 = INT96_TEST_JULIAN_DAY;
        const JULIAN_2100: u32 = 2_488_070;

        let test_data: Vec<(u32, u32, u32, i64)> = vec![
            // 3333-01-01 00:00:00
            (
                0,
                0,
                JULIAN_3333,
                (JULIAN_3333 as i64 - UNIX_EPOCH_JULIAN) * MICROS_PER_DAY,
            ),
            // 3333-01-01 12:00:00
            (
                (NOON_NANOS & 0xFFFFFFFF) as u32,
                (NOON_NANOS >> 32) as u32,
                JULIAN_3333,
                (JULIAN_3333 as i64 - UNIX_EPOCH_JULIAN) * MICROS_PER_DAY
                    + (NOON_NANOS / 1_000) as i64,
            ),
            // 2100-01-01 00:00:00
            (
                0,
                0,
                JULIAN_2100,
                (JULIAN_2100 as i64 - UNIX_EPOCH_JULIAN) * MICROS_PER_DAY,
            ),
        ];

        let int96_values: Vec<Int96> = test_data
            .iter()
            .map(|(lo, hi, day, _)| {
                let mut v = Int96::new();
                v.set_data(*lo, *hi, *day);
                v
            })
            .collect();

        let id_values: Vec<i32> = (0..test_data.len() as i32).collect();
        let expected_micros: Vec<i64> = test_data.iter().map(|(_, _, _, m)| *m).collect();

        let file = File::create(&file_path).unwrap();
        let mut writer =
            SerializedFileWriter::new(file, Arc::new(schema), Default::default()).unwrap();

        let mut row_group = writer.next_row_group().unwrap();
        {
            // def=1: ts is OPTIONAL and present. No repetition levels (top-level columns).
            let mut col = row_group.next_column().unwrap().unwrap();
            col.typed::<Int96Type>()
                .write_batch(&int96_values, Some(&vec![1; test_data.len()]), None)
                .unwrap();
            col.close().unwrap();
        }
        {
            let mut col = row_group.next_column().unwrap().unwrap();
            col.typed::<Int32Type>()
                .write_batch(&id_values, None, None)
                .unwrap();
            col.close().unwrap();
        }
        row_group.close().unwrap();
        writer.close().unwrap();

        (file_path, expected_micros)
    }

    async fn assert_int96_read_matches(
        file_path: &str,
        schema: SchemaRef,
        project_field_ids: Vec<i32>,
        expected_micros: &[i64],
    ) {
        use arrow_array::TimestampMicrosecondArray;

        let batches = read_int96_batches(file_path, schema, project_field_ids).await;

        assert_eq!(batches.len(), 1);
        let ts_array = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("Expected TimestampMicrosecondArray");

        for (i, expected) in expected_micros.iter().enumerate() {
            assert_eq!(
                ts_array.value(i),
                *expected,
                "Row {i}: got {}, expected {expected}",
                ts_array.value(i)
            );
        }
    }

    /// Test that concurrency=1 reads all files correctly and in deterministic order.
    /// This verifies the fast-path optimization for single concurrency.
    #[tokio::test]
    async fn test_read_with_concurrency_one() {
        use arrow_array::Int32Array;

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::required(2, "file_num", Type::Primitive(PrimitiveType::Int))
                        .into(),
                ])
                .build()
                .unwrap(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
            Field::new("file_num", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "2".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_io = FileIO::new_with_fs();

        // Create 3 parquet files with different data
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();

        for file_num in 0..3 {
            let id_data = Arc::new(Int32Array::from_iter_values(
                file_num * 10..(file_num + 1) * 10,
            )) as ArrayRef;
            let file_num_data = Arc::new(Int32Array::from(vec![file_num; 10])) as ArrayRef;

            let to_write =
                RecordBatch::try_new(arrow_schema.clone(), vec![id_data, file_num_data]).unwrap();

            let file = File::create(format!("{table_location}/file_{file_num}.parquet")).unwrap();
            let mut writer =
                ArrowWriter::try_new(file, to_write.schema(), Some(props.clone())).unwrap();
            writer.write(&to_write).expect("Writing batch");
            writer.close().unwrap();
        }

        // Read with concurrency=1 (fast-path)
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current())
            .with_data_file_concurrency_limit(1)
            .build();

        // Create tasks in a specific order: file_0, file_1, file_2
        let tasks = vec![
            Ok(FileScanTask::builder()
                .with_file_size_in_bytes(
                    std::fs::metadata(format!("{table_location}/file_0.parquet"))
                        .unwrap()
                        .len(),
                )
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{table_location}/file_0.parquet"))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1, 2])
                .with_case_sensitive(false)
                .build()),
            Ok(FileScanTask::builder()
                .with_file_size_in_bytes(
                    std::fs::metadata(format!("{table_location}/file_1.parquet"))
                        .unwrap()
                        .len(),
                )
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{table_location}/file_1.parquet"))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1, 2])
                .with_case_sensitive(false)
                .build()),
            Ok(FileScanTask::builder()
                .with_file_size_in_bytes(
                    std::fs::metadata(format!("{table_location}/file_2.parquet"))
                        .unwrap()
                        .len(),
                )
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{table_location}/file_2.parquet"))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1, 2])
                .with_case_sensitive(false)
                .build()),
        ];

        let tasks_stream = Box::pin(futures::stream::iter(tasks)) as FileScanTaskStream;

        let result = reader
            .read(tasks_stream)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap();

        // Verify we got all 30 rows (10 from each file)
        let total_rows: usize = result.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 30, "Should have 30 total rows");

        // Collect all ids and file_nums to verify data
        let mut all_ids = Vec::new();
        let mut all_file_nums = Vec::new();

        for batch in &result {
            let id_col = batch
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>();
            let file_num_col = batch
                .column(1)
                .as_primitive::<arrow_array::types::Int32Type>();

            for i in 0..batch.num_rows() {
                all_ids.push(id_col.value(i));
                all_file_nums.push(file_num_col.value(i));
            }
        }

        assert_eq!(all_ids.len(), 30);
        assert_eq!(all_file_nums.len(), 30);

        // With concurrency=1 and sequential processing, files should be processed in order
        // file_0: ids 0-9, file_num=0
        // file_1: ids 10-19, file_num=1
        // file_2: ids 20-29, file_num=2
        for i in 0..10 {
            assert_eq!(all_file_nums[i], 0, "First 10 rows should be from file_0");
            assert_eq!(all_ids[i], i as i32, "IDs should be 0-9");
        }
        for i in 10..20 {
            assert_eq!(all_file_nums[i], 1, "Next 10 rows should be from file_1");
            assert_eq!(all_ids[i], i as i32, "IDs should be 10-19");
        }
        for i in 20..30 {
            assert_eq!(all_file_nums[i], 2, "Last 10 rows should be from file_2");
            assert_eq!(all_ids[i], i as i32, "IDs should be 20-29");
        }
    }

    /// ARGON: an equality-delete file is applied through the scan pipeline as
    /// a hash set (`eq_delete_set.rs`), BOTH POLARITIES in one read path: the
    /// keys it names are gone, every other row survives, and the equality
    /// column need not be projected for the delete to apply. The control
    /// (no delete file) reads every row.
    #[tokio::test]
    async fn an_equality_delete_file_drops_its_keys_through_the_pipeline() {
        use arrow_array::Int64Array;

        use crate::scan::FileScanTaskDeleteFile;
        use crate::spec::DataContentType;

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "v", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );
        let field = |name: &str, id: &str| {
            Field::new(name, DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                id.to_string(),
            )]))
        };
        let tmp_dir = TempDir::new().unwrap();
        let loc = tmp_dir.path().to_str().unwrap().to_string();
        let write = |path: &str, batch: RecordBatch| {
            let file = File::create(path).unwrap();
            let mut w = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();
        };
        let data_schema = Arc::new(ArrowSchema::new(vec![field("id", "1"), field("v", "2")]));
        write(
            &format!("{loc}/data.parquet"),
            RecordBatch::try_new(data_schema, vec![
                Arc::new(Int64Array::from_iter_values(0..100)) as ArrayRef,
                Arc::new(Int64Array::from_iter_values((0..100).map(|i| i * 10))) as ArrayRef,
            ])
            .unwrap(),
        );
        let del_schema = Arc::new(ArrowSchema::new(vec![field("id", "1")]));
        write(
            &format!("{loc}/eq-del.parquet"),
            RecordBatch::try_new(del_schema, vec![
                Arc::new(Int64Array::from(vec![3, 50, 99, 1000])) as ArrayRef,
            ])
            .unwrap(),
        );
        let eq_del = FileScanTaskDeleteFile::builder()
            .with_file_path(format!("{loc}/eq-del.parquet"))
            .with_file_size_in_bytes(
                std::fs::metadata(format!("{loc}/eq-del.parquet"))
                    .unwrap()
                    .len(),
            )
            .with_file_type(DataContentType::EqualityDeletes)
            .with_partition_spec_id(0)
            .with_equality_ids(Some(vec![1]))
            .build();
        let read = |deletes: Vec<FileScanTaskDeleteFile>| {
            let task = FileScanTask::builder()
                .with_file_size_in_bytes(
                    std::fs::metadata(format!("{loc}/data.parquet"))
                        .unwrap()
                        .len(),
                )
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{loc}/data.parquet"))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![2])
                .with_deletes(deletes)
                .with_case_sensitive(false)
                .build();
            let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current()).build();
            let stream = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
            async move {
                let batches: Vec<RecordBatch> = reader
                    .read(stream)
                    .unwrap()
                    .stream()
                    .try_collect()
                    .await
                    .unwrap();
                let mut v: Vec<i64> = batches
                    .iter()
                    .flat_map(|b| {
                        assert_eq!(b.num_columns(), 1, "only `v` was projected");
                        b.column(0)
                            .as_primitive::<arrow_array::types::Int64Type>()
                            .values()
                            .to_vec()
                    })
                    .collect();
                v.sort_unstable();
                v
            }
        };
        let control = read(Vec::new()).await;
        assert_eq!(control.len(), 100, "no delete file: every row");
        let deleted = read(vec![eq_del]).await;
        assert_eq!(
            deleted.len(),
            97,
            "ids 3, 50 and 99 deleted; 1000 matches nothing"
        );
        for gone in [30, 500, 990] {
            assert!(!deleted.contains(&gone), "v={gone} belongs to a deleted id");
        }
        assert!(deleted.contains(&40) && deleted.contains(&980));
    }

    #[tokio::test]
    async fn test_read_int96_timestamps_with_field_ids() {
        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::optional(1, "ts", Type::Primitive(PrimitiveType::Timestamp))
                        .into(),
                    NestedField::required(2, "id", Type::Primitive(PrimitiveType::Int)).into(),
                ])
                .build()
                .unwrap(),
        );

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let (file_path, expected_micros) =
            write_int96_parquet_file(&table_location, "with_ids.parquet", true);

        assert_int96_read_matches(&file_path, schema, vec![1, 2], &expected_micros).await;
    }

    #[tokio::test]
    async fn test_read_int96_timestamps_without_field_ids() {
        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::optional(1, "ts", Type::Primitive(PrimitiveType::Timestamp))
                        .into(),
                    NestedField::required(2, "id", Type::Primitive(PrimitiveType::Int)).into(),
                ])
                .build()
                .unwrap(),
        );

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let (file_path, expected_micros) =
            write_int96_parquet_file(&table_location, "no_ids.parquet", false);

        assert_int96_read_matches(&file_path, schema, vec![1, 2], &expected_micros).await;
    }

    #[tokio::test]
    async fn test_read_int96_timestamps_in_struct() {
        use arrow_array::{StructArray, TimestampMicrosecondArray};
        use parquet::basic::{Repetition, Type as PhysicalType};
        use parquet::data_type::Int96Type;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::types::Type as SchemaType;

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/struct_int96.parquet");

        let ts_type = SchemaType::primitive_type_builder("ts", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(Some(2))
            .build()
            .unwrap();

        let struct_type = SchemaType::group_type_builder("data")
            .with_repetition(Repetition::REQUIRED)
            .with_id(Some(1))
            .with_fields(vec![Arc::new(ts_type)])
            .build()
            .unwrap();

        let parquet_schema = SchemaType::group_type_builder("schema")
            .with_fields(vec![Arc::new(struct_type)])
            .build()
            .unwrap();

        let (int96_val, expected_micros) = make_int96_test_value();

        let file = File::create(&file_path).unwrap();
        let mut writer =
            SerializedFileWriter::new(file, Arc::new(parquet_schema), Default::default()).unwrap();

        // def=1: struct is REQUIRED so no level, ts is OPTIONAL and present (1).
        // No repetition levels needed (no repeated groups).
        let mut row_group = writer.next_row_group().unwrap();
        {
            let mut col = row_group.next_column().unwrap().unwrap();
            col.typed::<Int96Type>()
                .write_batch(&[int96_val], Some(&[1]), None)
                .unwrap();
            col.close().unwrap();
        }
        row_group.close().unwrap();
        writer.close().unwrap();

        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(
                        1,
                        "data",
                        Type::Struct(crate::spec::StructType::new(vec![
                            NestedField::optional(
                                2,
                                "ts",
                                Type::Primitive(PrimitiveType::Timestamp),
                            )
                            .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        let batches = read_int96_batches(&file_path, iceberg_schema, vec![1]).await;

        assert_eq!(batches.len(), 1);
        let struct_array = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .expect("Expected StructArray");
        let ts_array = struct_array
            .column(0)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("Expected TimestampMicrosecondArray inside struct");

        assert_eq!(
            ts_array.value(0),
            expected_micros,
            "INT96 in struct: got {}, expected {expected_micros}",
            ts_array.value(0)
        );
    }

    #[tokio::test]
    async fn test_read_int96_timestamps_in_list() {
        use arrow_array::{ListArray, TimestampMicrosecondArray};
        use parquet::basic::{Repetition, Type as PhysicalType};
        use parquet::data_type::Int96Type;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::types::Type as SchemaType;

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/list_int96.parquet");

        // 3-level LIST encoding:
        //   optional group timestamps (LIST) {
        //     repeated group list {
        //       optional int96 element;
        //     }
        //   }
        let element_type = SchemaType::primitive_type_builder("element", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(Some(2))
            .build()
            .unwrap();

        let list_group = SchemaType::group_type_builder("list")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![Arc::new(element_type)])
            .build()
            .unwrap();

        let list_type = SchemaType::group_type_builder("timestamps")
            .with_repetition(Repetition::OPTIONAL)
            .with_id(Some(1))
            .with_logical_type(Some(parquet::basic::LogicalType::List))
            .with_fields(vec![Arc::new(list_group)])
            .build()
            .unwrap();

        let parquet_schema = SchemaType::group_type_builder("schema")
            .with_fields(vec![Arc::new(list_type)])
            .build()
            .unwrap();

        let (int96_val, expected_micros) = make_int96_test_value();

        let file = File::create(&file_path).unwrap();
        let mut writer =
            SerializedFileWriter::new(file, Arc::new(parquet_schema), Default::default()).unwrap();

        // Write a single row with a list containing one INT96 element.
        // def=3: list present (1) + repeated group (2) + element present (3)
        // rep=0: start of a new list
        let mut row_group = writer.next_row_group().unwrap();
        {
            let mut col = row_group.next_column().unwrap().unwrap();
            col.typed::<Int96Type>()
                .write_batch(&[int96_val], Some(&[3]), Some(&[0]))
                .unwrap();
            col.close().unwrap();
        }
        row_group.close().unwrap();
        writer.close().unwrap();

        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::optional(
                        1,
                        "timestamps",
                        Type::List(crate::spec::ListType {
                            element_field: NestedField::optional(
                                2,
                                "element",
                                Type::Primitive(PrimitiveType::Timestamp),
                            )
                            .into(),
                        }),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        let batches = read_int96_batches(&file_path, iceberg_schema, vec![1]).await;

        assert_eq!(batches.len(), 1);
        let list_array = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<ListArray>()
            .expect("Expected ListArray");
        let ts_array = list_array
            .values()
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("Expected TimestampMicrosecondArray inside list");

        assert_eq!(
            ts_array.value(0),
            expected_micros,
            "INT96 in list: got {}, expected {expected_micros}",
            ts_array.value(0)
        );
    }

    #[tokio::test]
    async fn test_read_int96_timestamps_in_map() {
        use arrow_array::{MapArray, TimestampMicrosecondArray};
        use parquet::basic::{Repetition, Type as PhysicalType};
        use parquet::data_type::{ByteArrayType, Int96Type};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::types::Type as SchemaType;

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/map_int96.parquet");

        // MAP encoding:
        //   optional group ts_map (MAP) {
        //     repeated group key_value {
        //       required binary key (UTF8);
        //       optional int96 value;
        //     }
        //   }
        let key_type = SchemaType::primitive_type_builder("key", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(Some(parquet::basic::LogicalType::String))
            .with_id(Some(2))
            .build()
            .unwrap();

        let value_type = SchemaType::primitive_type_builder("value", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(Some(3))
            .build()
            .unwrap();

        let key_value_group = SchemaType::group_type_builder("key_value")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![Arc::new(key_type), Arc::new(value_type)])
            .build()
            .unwrap();

        let map_type = SchemaType::group_type_builder("ts_map")
            .with_repetition(Repetition::OPTIONAL)
            .with_id(Some(1))
            .with_logical_type(Some(parquet::basic::LogicalType::Map))
            .with_fields(vec![Arc::new(key_value_group)])
            .build()
            .unwrap();

        let parquet_schema = SchemaType::group_type_builder("schema")
            .with_fields(vec![Arc::new(map_type)])
            .build()
            .unwrap();

        let (int96_val, expected_micros) = make_int96_test_value();

        let file = File::create(&file_path).unwrap();
        let mut writer =
            SerializedFileWriter::new(file, Arc::new(parquet_schema), Default::default()).unwrap();

        // Write a single row with a map containing one key-value pair.
        // rep=0 for both columns: start of a new map.
        // key def=2: map present (1) + key_value entry present (2), key is REQUIRED.
        // value def=3: map present (1) + key_value entry present (2) + value present (3).
        let mut row_group = writer.next_row_group().unwrap();
        {
            let mut col = row_group.next_column().unwrap().unwrap();
            col.typed::<ByteArrayType>()
                .write_batch(
                    &[parquet::data_type::ByteArray::from("event_time")],
                    Some(&[2]),
                    Some(&[0]),
                )
                .unwrap();
            col.close().unwrap();
        }
        {
            let mut col = row_group.next_column().unwrap().unwrap();
            col.typed::<Int96Type>()
                .write_batch(&[int96_val], Some(&[3]), Some(&[0]))
                .unwrap();
            col.close().unwrap();
        }
        row_group.close().unwrap();
        writer.close().unwrap();

        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::optional(
                        1,
                        "ts_map",
                        Type::Map(crate::spec::MapType {
                            key_field: NestedField::required(
                                2,
                                "key",
                                Type::Primitive(PrimitiveType::String),
                            )
                            .into(),
                            value_field: NestedField::optional(
                                3,
                                "value",
                                Type::Primitive(PrimitiveType::Timestamp),
                            )
                            .into(),
                        }),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        let batches = read_int96_batches(&file_path, iceberg_schema, vec![1]).await;

        assert_eq!(batches.len(), 1);
        let map_array = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<MapArray>()
            .expect("Expected MapArray");
        let ts_array = map_array
            .values()
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("Expected TimestampMicrosecondArray as map values");

        assert_eq!(
            ts_array.value(0),
            expected_micros,
            "INT96 in map: got {}, expected {expected_micros}",
            ts_array.value(0)
        );
    }

    /// ARGON: a `date` file of `rows` rows in row groups of `rg_rows`, the
    /// date of row `i` given by `day_of(i)`; returns the task for it and its
    /// schema. Field ids: 1 `id` (long), 2 `day` (date).
    fn write_dated_file(
        dir: &str,
        name: &str,
        rows: i64,
        rg_rows: usize,
        day_of: impl Fn(i64) -> i32,
    ) -> (FileScanTask, SchemaRef) {
        use arrow_array::{Date32Array, Int64Array};
        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "day", Type::Primitive(PrimitiveType::Date)).into(),
                ])
                .build()
                .unwrap(),
        );
        let field = |n: &str, t: DataType, id: &str| {
            Field::new(n, t, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                id.to_string(),
            )]))
        };
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field("id", DataType::Int64, "1"),
            field("day", DataType::Date32, "2"),
        ]));
        let batch = RecordBatch::try_new(arrow_schema, vec![
            Arc::new(Int64Array::from_iter_values(0..rows)) as ArrayRef,
            Arc::new(Date32Array::from_iter_values((0..rows).map(&day_of))) as ArrayRef,
        ])
        .unwrap();
        let path = format!("{dir}/{name}");
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_row_count(Some(rg_rows))
            .build();
        let mut w = ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), Some(props))
            .unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(&path).unwrap().len())
            .with_start(0)
            .with_length(0)
            .with_data_file_path(path)
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![1, 2])
            .with_case_sensitive(false)
            .build();
        (task, schema)
    }

    /// ARGON: reads `task` with `predicate` bound to it, the scan's
    /// `RowFilter` on or off; returns `(id, day)` of every row returned.
    async fn read_dated(
        mut task: FileScanTask,
        schema: SchemaRef,
        predicate: crate::expr::Predicate,
        scan_row_filter: bool,
    ) -> Vec<(i64, i32)> {
        use crate::expr::Bind;
        task.predicate = Some(predicate.bind(schema, true).unwrap());
        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .with_scan_row_filter(scan_row_filter)
            .build();
        let stream = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        let batches: Vec<RecordBatch> = reader
            .read(stream)
            .unwrap()
            .stream()
            .try_collect()
            .await
            .unwrap();
        batches
            .iter()
            .flat_map(|b| {
                let id = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
                let day = b.column(1).as_primitive::<arrow_array::types::Date32Type>();
                (0..b.num_rows())
                    .map(|i| (id.value(i), day.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn one_day(day: i32) -> crate::expr::Predicate {
        use crate::expr::Reference;
        use crate::spec::Datum;
        Reference::new("day")
            .greater_than_or_equal_to(Datum::date(day))
            .and(Reference::new("day").less_than(Datum::date(day + 1)))
    }

    /// ARGON: where every row group holds every date, statistics can skip
    /// none of them; with the scan's `RowFilter` off the reader returns every
    /// row of every row group (the caller filters), with it on only the day's.
    /// A filtered scan over such files paid a second dependent fetch round per
    /// row group for the `RowFilter` and was about three times slower than
    /// the same scan unfiltered.
    #[tokio::test]
    async fn scan_row_filter_off_returns_the_rows_of_row_groups_that_hold_every_date() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().to_str().unwrap();
        // 400 rows, 4 row groups of 100, day = id mod 40: every row group holds all 40 days.
        let (task, schema) = write_dated_file(dir, "spread.parquet", 400, 100, |i| (i % 40) as i32);

        let on = read_dated(task.clone(), schema.clone(), one_day(7), true).await;
        assert_eq!(on.len(), 10, "with the RowFilter: the day's ten rows");
        assert!(on.iter().all(|(_, d)| *d == 7));

        let off = read_dated(task, schema, one_day(7), false).await;
        assert_eq!(
            off.len(),
            400,
            "without it: every row of the four row groups"
        );
        let mut kept: Vec<i64> = off
            .iter()
            .filter(|(_, d)| *d == 7)
            .map(|(i, _)| *i)
            .collect();
        kept.sort_unstable();
        let mut want: Vec<i64> = on.iter().map(|(i, _)| *i).collect();
        want.sort_unstable();
        assert_eq!(
            kept, want,
            "the caller's filter keeps exactly the same rows"
        );
    }

    /// ARGON: with the scan's `RowFilter` off, row-group statistics still
    /// skip every row group the filter excludes: a file in date order returns
    /// only the row group holding the day.
    #[tokio::test]
    async fn scan_row_filter_off_still_skips_the_row_groups_statistics_exclude() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().to_str().unwrap();
        // 400 rows in date order, day = id / 50: four row groups of two days each.
        let (task, schema) =
            write_dated_file(dir, "ordered.parquet", 400, 100, |i| (i / 50) as i32);

        let off = read_dated(task.clone(), schema.clone(), one_day(3), false).await;
        assert_eq!(off.len(), 100, "only the row group of days 2 and 3 is read");
        assert!(off.iter().all(|(_, d)| *d == 2 || *d == 3));
        assert_eq!(off.iter().filter(|(_, d)| *d == 3).count(), 50);

        let on = read_dated(task, schema, one_day(3), true).await;
        assert_eq!(
            on.len(),
            50,
            "with the RowFilter: the day's rows of that row group"
        );
    }

    /// ARGON: an equality-delete file is applied whether or not the scan's
    /// `RowFilter` is on: a deleted row never comes back.
    #[tokio::test]
    async fn scan_row_filter_off_still_applies_an_equality_delete_file() {
        use arrow_array::Int64Array;

        use crate::scan::FileScanTaskDeleteFile;
        use crate::spec::DataContentType;

        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().to_str().unwrap();
        let (mut task, schema) =
            write_dated_file(dir, "spread.parquet", 400, 100, |i| (i % 40) as i32);
        // Delete ids 7 and 47 (both on day 7) and 8 (day 8).
        let del_path = format!("{dir}/eq-del.parquet");
        let del_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));
        let del = RecordBatch::try_new(del_schema, vec![
            Arc::new(Int64Array::from(vec![7, 47, 8])) as ArrayRef,
        ])
        .unwrap();
        let mut w =
            ArrowWriter::try_new(File::create(&del_path).unwrap(), del.schema(), None).unwrap();
        w.write(&del).unwrap();
        w.close().unwrap();
        task.deletes = vec![
            FileScanTaskDeleteFile::builder()
                .with_file_path(del_path.clone())
                .with_file_size_in_bytes(std::fs::metadata(&del_path).unwrap().len())
                .with_file_type(DataContentType::EqualityDeletes)
                .with_partition_spec_id(0)
                .with_equality_ids(Some(vec![1]))
                .build(),
        ];

        for scan_row_filter in [true, false] {
            let rows = read_dated(task.clone(), schema.clone(), one_day(7), scan_row_filter).await;
            let ids: Vec<i64> = rows.iter().map(|(i, _)| *i).collect();
            for gone in [7, 47, 8] {
                assert!(
                    !ids.contains(&gone),
                    "id {gone} is deleted (scan_row_filter={scan_row_filter})"
                );
            }
            let day7 = rows.iter().filter(|(_, d)| *d == 7).count();
            assert_eq!(day7, 8, "day 7 keeps its ten rows less the two deleted");
            let expect = if scan_row_filter { 8 } else { 397 };
            assert_eq!(rows.len(), expect, "scan_row_filter={scan_row_filter}");
        }
    }

    /// ARGON: a file cut into splits writes rows once each and loads its
    /// metadata ONCE for the whole scan, not once per split (`FileMetadataCache`),
    /// and a task with no row selection, no row filter and no deletes loads
    /// neither page index (`FileScanTaskReader::read_options_for`).
    #[tokio::test]
    async fn test_splits_of_one_file_share_one_metadata_load_and_skip_unused_page_indexes() {
        use arrow_array::Int32Array;

        use crate::expr::Bind;
        use crate::spec::Datum;
        use parquet::file::reader::{FileReader, SerializedFileReader};

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                ])
                .build()
                .unwrap(),
        );
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));
        let tmp_dir = TempDir::new().unwrap();
        let path = format!("{}/split.parquet", tmp_dir.path().to_str().unwrap());
        // 8 row groups of 100 rows, page statistics on (the parquet default).
        let props = WriterProperties::builder()
            .set_max_row_group_size(100)
            .build();
        let ids = Arc::new(Int32Array::from_iter_values(0..800)) as ArrayRef;
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![ids]).unwrap();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), Some(props))
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let rgs: Vec<(u64, u64)> = SerializedFileReader::new(File::open(&path).unwrap())
            .unwrap()
            .metadata()
            .row_groups()
            .iter()
            .map(|rg| {
                let (s, l) = rg.column(0).byte_range();
                (s, l)
            })
            .collect();
        assert_eq!(rgs.len(), 8);

        // Four splits of two row groups each, read four at a time.
        let tasks: Vec<_> = (0..4)
            .map(|k| {
                let start = rgs[2 * k].0;
                let end = rgs[2 * k + 1].0 + rgs[2 * k + 1].1;
                Ok(FileScanTask::builder()
                    .with_file_size_in_bytes(size)
                    .with_start(start)
                    .with_length(end - start)
                    .with_data_file_path(path.clone())
                    .with_data_file_format(DataFileFormat::Parquet)
                    .with_schema(schema.clone())
                    .with_project_field_ids(vec![1])
                    .with_case_sensitive(false)
                    .build())
            })
            .collect();
        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .with_data_file_concurrency_limit(4)
            .build();
        let result = reader
            .read(Box::pin(futures::stream::iter(tasks)) as FileScanTaskStream)
            .unwrap();
        let metrics = result.metrics().clone();
        let batches: Vec<RecordBatch> = result.stream().try_collect().await.unwrap();
        let mut got: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        got.sort_unstable();
        assert_eq!(got, (0..800).collect::<Vec<i32>>(), "each row once");
        assert_eq!(
            metrics.metadata_loads(),
            1,
            "four splits of one file share one metadata load"
        );
        assert_eq!(
            metrics.page_index_loads(),
            0,
            "a plain scan loads no page index"
        );

        // A plain task (no predicate, no deletes) asks for neither page index.
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(size)
            .with_start(0)
            .with_length(size)
            .with_data_file_path(path.clone())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![1])
            .with_case_sensitive(false)
            .build();
        let reader_with = |row_selection_enabled: bool, scan_row_filter: bool| FileScanTaskReader {
            batch_size: None,
            file_io: FileIO::new_with_fs(),
            delete_file_loader: CachingDeleteFileLoader::new(
                FileIO::new_with_fs(),
                1,
                Runtime::current(),
            ),
            row_group_filtering_enabled: true,
            row_selection_enabled,
            scan_row_filter,
            parquet_read_options: ParquetReadOptions::builder().build(),
            scan_metrics: ScanMetrics::new(),
            metadata_cache: FileMetadataCache::default(),
        };
        let indexes = |o: ParquetReadOptions| {
            (o.preload_column_index, o.preload_offset_index, o.preload_page_index)
        };
        assert_eq!(
            indexes(reader_with(false, false).read_options_for(&task)),
            (false, false, false),
            "a plain task loads no page index"
        );
        // Each task that CAN use them still loads them.
        let predicate = crate::expr::Reference::new("id")
            .less_than(Datum::int(10))
            .bind(schema.clone(), true)
            .unwrap();
        let mut with_predicate = task.clone();
        with_predicate.predicate = Some(predicate);
        assert_eq!(
            indexes(reader_with(true, false).read_options_for(&with_predicate)),
            (true, true, true),
            "a row selection from the scan's predicate loads all three"
        );
        assert_eq!(
            indexes(reader_with(false, true).read_options_for(&with_predicate)),
            (true, true, false),
            "a parquet RowFilter keeps the column and offset indexes"
        );
        let mut with_deletes = task.clone();
        with_deletes.deletes = vec![crate::scan::FileScanTaskDeleteFile {
            file_path: format!("{}/pos-del.parquet", tmp_dir.path().to_str().unwrap()),
            file_size_in_bytes: 1,
            file_type: crate::spec::DataContentType::PositionDeletes,
            partition_spec_id: 0,
            equality_ids: None,
        }];
        assert_eq!(
            indexes(reader_with(false, false).read_options_for(&with_deletes)),
            (true, true, true),
            "positional deletes load all three"
        );
    }
}
