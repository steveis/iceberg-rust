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

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::ops::RangeFrom;

use futures::TryStreamExt;
use futures::stream::FuturesUnordered;
use uuid::Uuid;

use crate::error::Result;
use crate::spec::{
    DataFile, DataFileFormat, FormatVersion, MAIN_BRANCH, ManifestContentType, ManifestEntry,
    ManifestFile, ManifestListWriter, ManifestWriter, ManifestWriterBuilder, Operation, Snapshot,
    SnapshotReference, SnapshotRetention, SnapshotSummaryCollector, Struct, StructType, Summary,
    TableProperties, update_snapshot_summaries,
};
use crate::table::Table;
use crate::transaction::ActionCommit;
use crate::{Error, ErrorKind, TableRequirement, TableUpdate};

const META_ROOT_PATH: &str = "metadata";

/// A trait that defines how different table operations produce new snapshots.
///
/// `SnapshotProduceOperation` is used by [`SnapshotProducer`] to customize snapshot creation
/// based on the type of operation being performed (e.g., `Append`, `Overwrite`, `Delete`, etc.).
/// Each operation type implements this trait to specify:
/// - Which operation type to record in the snapshot summary
/// - Which existing manifest files should be included in the new snapshot
/// - Which manifest entries should be marked as deleted
///
/// # When it accomplishes
///
/// This trait is used during the snapshot creation process in [`SnapshotProducer::commit()`]:
///
/// 1. **Operation Type Recording**: The `operation()` method determines which operation type
///    (e.g., `Operation::Append`, `Operation::Overwrite`) is recorded in the snapshot summary.
///    This metadata helps track what kind of change was made to the table.
///
/// 2. **Manifest File Selection**: The `existing_manifest()` method determines which existing
///    manifest files from the current snapshot should be carried forward to the new snapshot.
///    For example:
///    - An `Append` operation typically includes all existing manifests plus new ones
///    - An `Overwrite` operation might exclude manifests for partitions being overwritten
///
/// 3. **Delete Entry Processing**: The `delete_entries()` method is intended for future delete
///    operations to specify which manifest entries should be marked as deleted.
pub(crate) trait SnapshotProduceOperation: Send + Sync {
    /// Returns the operation type that will be recorded in the snapshot summary.
    ///
    /// This determines what kind of operation is being performed (e.g., `Append`, `Overwrite`),
    /// which is stored in the snapshot metadata for tracking and auditing purposes.
    fn operation(&self) -> Operation;

    /// Whether the `total-*` snapshot-summary properties should be reset to
    /// this commit's file set (a full-table replacement) instead of
    /// accumulated from the parent snapshot.
    ///
    /// Defaults to `true` for `Overwrite`/`Replace` operations. Row-level
    /// deltas override this to `false`: they use the `overwrite` operation
    /// per the spec but replace rows, not the table, so totals must
    /// accumulate (Java `newRowDelta()` parity). ARGON fork.
    fn truncate_full_table(&self) -> bool {
        matches!(self.operation(), Operation::Overwrite | Operation::Replace)
    }

    /// Returns manifest entries that should be marked as deleted in the new snapshot.
    #[allow(unused)]
    fn delete_entries(
        &self,
        snapshot_produce: &SnapshotProducer,
    ) -> impl Future<Output = Result<Vec<ManifestEntry>>> + Send;

    /// Returns existing manifest files that should be included in the new snapshot.
    ///
    /// This method determines which manifest files from the current snapshot should be
    /// carried forward to the new snapshot. The selection depends on the operation type:
    ///
    /// - **Append operations**: Typically include all existing manifests
    /// - **Overwrite operations**: May exclude manifests for partitions being overwritten
    /// - **Delete operations**: May exclude manifests for partitions being deleted
    fn existing_manifest(
        &self,
        snapshot_produce: &SnapshotProducer<'_>,
    ) -> impl Future<Output = Result<Vec<ManifestFile>>> + Send;
}

pub(crate) struct DefaultManifestProcess;

impl ManifestProcess for DefaultManifestProcess {
    fn process_manifests(
        &self,
        _snapshot_produce: &SnapshotProducer<'_>,
        manifests: Vec<ManifestFile>,
    ) -> Vec<ManifestFile> {
        manifests
    }
}

pub(crate) trait ManifestProcess: Send + Sync {
    fn process_manifests(
        &self,
        snapshot_produce: &SnapshotProducer<'_>,
        manifests: Vec<ManifestFile>,
    ) -> Vec<ManifestFile>;
}

pub(crate) struct SnapshotProducer<'a> {
    pub(crate) table: &'a Table,
    snapshot_id: i64,
    commit_uuid: Uuid,
    snapshot_properties: HashMap<String, String>,
    added_data_files: Vec<DataFile>,
    // ARGON fork (row-delta): delete files (equality/position) committed in
    // the same snapshot; they receive the snapshot's sequence number, so
    // they apply to strictly-older data — upsert semantics.
    added_delete_files: Vec<DataFile>,
    // A counter used to generate unique manifest file names.
    // It starts from 0 and increments for each new manifest file.
    // Note: This counter is limited to the range of (0..u64::MAX).
    manifest_counter: RangeFrom<u64>,
    // ARGON fork (named-file replace): the data-file paths this snapshot
    // REMOVES. Empty for every action but `RewriteFilesAction` with
    // `delete_data_files`; when non-empty, every manifest of the current
    // snapshot that holds none of them carries forward verbatim and each one
    // that holds one is rewritten once, the named entries `Deleted` and every
    // other live entry `Existing` with its snapshot id and sequence numbers.
    removed_data_paths: std::collections::HashSet<String>,
    // The removed files, read off their manifests (the summary's `deleted-*`).
    removed_data_files: Vec<DataFile>,
    // The manifest list's carried and rewritten entries, computed before the
    // summary so the summary can count what was removed.
    prepared_existing: Option<Vec<ManifestFile>>,
}

impl<'a> SnapshotProducer<'a> {
    pub(crate) fn new(
        table: &'a Table,
        commit_uuid: Uuid,
        snapshot_properties: HashMap<String, String>,
        added_data_files: Vec<DataFile>,
        added_delete_files: Vec<DataFile>,
    ) -> Self {
        Self {
            table,
            snapshot_id: Self::generate_unique_snapshot_id(table),
            commit_uuid,
            snapshot_properties,
            added_data_files,
            added_delete_files,
            manifest_counter: (0..),
            removed_data_paths: std::collections::HashSet::new(),
            removed_data_files: Vec::new(),
            prepared_existing: None,
        }
    }

    /// ARGON fork (named-file replace): the data files, by path, this snapshot
    /// removes from the table's live set; every other live file is kept.
    pub(crate) fn with_removed_data_files(
        mut self,
        paths: impl IntoIterator<Item = String>,
    ) -> Self {
        self.removed_data_paths.extend(paths);
        self
    }

    /// ARGON fork (named-file replace): carry every manifest of the current
    /// snapshot that holds none of the removed paths forward verbatim, and
    /// rewrite each one that does: its named entries `Deleted` (their data and
    /// file sequence numbers kept), its other live entries `Existing` (snapshot
    /// id and sequence numbers kept), its already-deleted entries dropped. A
    /// removed path that is not a live data file of the current snapshot is
    /// refused: the caller's view of the table is stale.
    async fn prepare_removal(&mut self) -> Result<()> {
        let mut out: Vec<ManifestFile> = Vec::new();
        let mut found: std::collections::HashSet<String> = std::collections::HashSet::new();
        if let Some(snapshot) = self.table.metadata().current_snapshot() {
            let list = self.table.manifest_list_reader(snapshot).load().await?;
            for mf in list.entries() {
                if mf.content != ManifestContentType::Data {
                    out.push(mf.clone());
                    continue;
                }
                let manifest = mf.load_manifest(self.table.file_io()).await?;
                let touches = manifest.entries().iter().any(|e| {
                    e.is_alive() && self.removed_data_paths.contains(e.data_file().file_path())
                });
                if !touches {
                    out.push(mf.clone());
                    continue;
                }
                let spec = self
                    .table
                    .metadata()
                    .partition_spec_by_id(mf.partition_spec_id)
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::DataInvalid,
                            format!(
                                "manifest {} names partition spec {} the table does not carry",
                                mf.manifest_path, mf.partition_spec_id
                            ),
                        )
                    })?
                    .as_ref()
                    .clone();
                let mut writer =
                    self.new_manifest_writer_for_spec(ManifestContentType::Data, spec)?;
                for entry in manifest.entries() {
                    if !entry.is_alive() {
                        continue;
                    }
                    let df = entry.data_file().clone();
                    let seq = entry.sequence_number().ok_or_else(|| {
                        Error::new(
                            ErrorKind::DataInvalid,
                            format!("live entry {} carries no sequence number", df.file_path()),
                        )
                    })?;
                    if self.removed_data_paths.contains(df.file_path()) {
                        found.insert(df.file_path().to_string());
                        self.removed_data_files.push(df.clone());
                        writer.add_delete_file(df, seq, entry.file_sequence_number)?;
                    } else {
                        let sid = entry.snapshot_id().ok_or_else(|| {
                            Error::new(
                                ErrorKind::DataInvalid,
                                format!("live entry {} carries no snapshot id", df.file_path()),
                            )
                        })?;
                        writer.add_existing_file(df, sid, seq, entry.file_sequence_number)?;
                    }
                }
                out.push(writer.write_manifest_file().await?);
            }
        }
        if found.len() != self.removed_data_paths.len() {
            let mut missing: Vec<&String> = self
                .removed_data_paths
                .iter()
                .filter(|p| !found.contains(*p))
                .collect();
            missing.sort();
            return Err(Error::new(
                ErrorKind::DataInvalid,
                format!(
                    "{} data file(s) named for removal are not live in the current snapshot (first: {})",
                    missing.len(),
                    missing[0]
                ),
            ));
        }
        self.prepared_existing = Some(out);
        Ok(())
    }

    /// ARGON fork: validate delete files for a row-delta commit.
    pub(crate) fn validate_added_delete_files(&self) -> Result<()> {
        for f in &self.added_delete_files {
            if f.content_type() == crate::spec::DataContentType::Data {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    "Delete-file list contains data content; use added data files",
                ));
            }
            if self.table.metadata().default_partition_spec_id() != f.partition_spec_id {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    "Delete file partition spec id does not match table default partition spec id",
                ));
            }
            Self::validate_partition_value(
                f.partition(),
                self.table.metadata().default_partition_type(),
            )?;
        }
        Ok(())
    }

    pub(crate) fn validate_added_data_files(&self) -> Result<()> {
        for data_file in &self.added_data_files {
            if data_file.content_type() != crate::spec::DataContentType::Data {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    "Only data content type is allowed for fast append",
                ));
            }
            // ARGON fork: a data file may be written under ANY partition spec
            // the table carries (a file staged before the table's default spec
            // changed keeps the spec it was written under); its partition value
            // is checked against THAT spec's type, and it is written into a
            // manifest of that spec (iceberg-java's MergingSnapshotProducer).
            let md = self.table.metadata();
            let Some(spec) = md.partition_spec_by_id(data_file.partition_spec_id) else {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    format!(
                        "Data file partition spec id {} is not a partition spec of the table",
                        data_file.partition_spec_id
                    ),
                ));
            };
            if data_file.partition_spec_id == md.default_partition_spec_id() {
                Self::validate_partition_value(data_file.partition(), md.default_partition_type())?;
            } else {
                let partition_type = spec.partition_type(md.current_schema())?;
                Self::validate_partition_value(data_file.partition(), &partition_type)?;
            }
        }

        Ok(())
    }

    pub(crate) async fn validate_duplicate_files(&self) -> Result<()> {
        let Some(current_snapshot) = self.table.metadata().current_snapshot() else {
            return Ok(());
        };

        let new_files: HashSet<&str> = self
            .added_data_files
            .iter()
            .map(|df| df.file_path.as_str())
            .collect();

        let runtime = self.table.runtime();
        let file_io = self.table.file_io();
        let manifest_list = self
            .table
            .manifest_list_reader(current_snapshot)
            .load()
            .await?;

        let new_files_ref = &new_files;
        let referenced_files: Vec<String> = manifest_list
            .consume_entries()
            .into_iter()
            .map(|entry| {
                let file_io = file_io.clone();
                runtime
                    .io()
                    .spawn(async move { entry.load_manifest(&file_io).await })
            })
            .collect::<FuturesUnordered<_>>()
            .try_fold(Vec::new(), |mut acc, manifest| async move {
                acc.extend(
                    manifest?
                        .entries()
                        .iter()
                        .filter(|e| new_files_ref.contains(e.file_path()) && e.is_alive())
                        .map(|e| e.file_path().to_string()),
                );
                Ok(acc)
            })
            .await?;

        if !referenced_files.is_empty() {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                format!(
                    "Cannot add files that are already referenced by table, files: {}",
                    referenced_files.join(", ")
                ),
            ));
        }

        Ok(())
    }

    fn generate_unique_snapshot_id(table: &Table) -> i64 {
        let generate_random_id = || -> i64 {
            let (lhs, rhs) = Uuid::new_v4().as_u64_pair();
            let snapshot_id = (lhs ^ rhs) as i64;
            if snapshot_id < 0 {
                -snapshot_id
            } else {
                snapshot_id
            }
        };
        let mut snapshot_id = generate_random_id();

        while table
            .metadata()
            .snapshots()
            .any(|s| s.snapshot_id() == snapshot_id)
        {
            snapshot_id = generate_random_id();
        }
        snapshot_id
    }

    fn new_manifest_writer(&mut self, content: ManifestContentType) -> Result<ManifestWriter> {
        let spec = self.table.metadata().default_partition_spec().as_ref().clone();
        self.new_manifest_writer_for_spec(content, spec)
    }

    /// ARGON fork: a manifest writer for one partition spec of the table.
    fn new_manifest_writer_for_spec(
        &mut self,
        content: ManifestContentType,
        spec: crate::spec::PartitionSpec,
    ) -> Result<ManifestWriter> {
        let new_manifest_path = format!(
            "{}/{}/{}-m{}.{}",
            self.table.metadata().location(),
            META_ROOT_PATH,
            self.commit_uuid,
            self.manifest_counter.next().unwrap(),
            DataFileFormat::Avro
        );
        let output_file = self.table.file_io().new_output(new_manifest_path)?;
        let builder = ManifestWriterBuilder::new(
            output_file,
            Some(self.snapshot_id),
            self.table.metadata().current_schema().clone(),
            spec,
        );
        match self.table.metadata().format_version() {
            FormatVersion::V1 => Ok(builder.build_v1()),
            FormatVersion::V2 => match content {
                ManifestContentType::Data => Ok(builder.build_v2_data()),
                ManifestContentType::Deletes => Ok(builder.build_v2_deletes()),
            },
            FormatVersion::V3 => match content {
                ManifestContentType::Data => Ok(builder.build_v3_data()),
                ManifestContentType::Deletes => Ok(builder.build_v3_deletes()),
            },
        }
    }

    // Check if the partition value is compatible with the partition type.
    fn validate_partition_value(
        partition_value: &Struct,
        partition_type: &StructType,
    ) -> Result<()> {
        if partition_value.fields().len() != partition_type.fields().len() {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                "Partition value is not compatible with partition type",
            ));
        }

        for (value, field) in partition_value.fields().iter().zip(partition_type.fields()) {
            let field = field.field_type.as_primitive_type().ok_or_else(|| {
                Error::new(
                    ErrorKind::Unexpected,
                    "Partition field should only be primitive type.",
                )
            })?;
            if let Some(value) = value
                && !field.compatible(&value.as_primitive_literal().unwrap())
            {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    "Partition value is not compatible partition type",
                ));
            }
        }
        Ok(())
    }

    // Write manifest files for added data files, ONE PER PARTITION SPEC the files
    // were written under (ARGON fork), and return them for the ManifestList.
    async fn write_added_manifest(&mut self) -> Result<Vec<ManifestFile>> {
        let added_data_files = std::mem::take(&mut self.added_data_files);
        if added_data_files.is_empty() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "No added data files found when write an added manifest file",
            ));
        }

        let snapshot_id = self.snapshot_id;
        let format_version = self.table.metadata().format_version();
        let mut by_spec: std::collections::BTreeMap<i32, Vec<DataFile>> =
            std::collections::BTreeMap::new();
        for data_file in added_data_files {
            by_spec
                .entry(data_file.partition_spec_id)
                .or_default()
                .push(data_file);
        }
        let mut out = Vec::with_capacity(by_spec.len());
        for (spec_id, files) in by_spec {
            let spec = self
                .table
                .metadata()
                .partition_spec_by_id(spec_id)
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::DataInvalid,
                        format!("Data file partition spec id {spec_id} is not a partition spec of the table"),
                    )
                })?
                .as_ref()
                .clone();
            let mut writer = self.new_manifest_writer_for_spec(ManifestContentType::Data, spec)?;
            for data_file in files {
                let builder = ManifestEntry::builder()
                    .status(crate::spec::ManifestStatus::Added)
                    .data_file(data_file);
                let entry = if format_version == FormatVersion::V1 {
                    builder.snapshot_id(snapshot_id).build()
                } else {
                    // For format version > 1, we set the snapshot id at the inherited time to avoid rewrite the manifest file when
                    // commit failed.
                    builder.build()
                };
                writer.add_entry(entry)?;
            }
            out.push(writer.write_manifest_file().await?);
        }
        Ok(out)
    }

    // ARGON fork: manifest for added delete files (row-delta commits).
    async fn write_added_delete_manifest(&mut self) -> Result<ManifestFile> {
        let added_delete_files = std::mem::take(&mut self.added_delete_files);
        let snapshot_id = self.snapshot_id;
        let format_version = self.table.metadata().format_version();
        let manifest_entries = added_delete_files.into_iter().map(|delete_file| {
            let builder = ManifestEntry::builder()
                .status(crate::spec::ManifestStatus::Added)
                .data_file(delete_file);
            if format_version == FormatVersion::V1 {
                builder.snapshot_id(snapshot_id).build()
            } else {
                builder.build()
            }
        });
        let mut writer = self.new_manifest_writer(ManifestContentType::Deletes)?;
        for entry in manifest_entries {
            writer.add_entry(entry)?;
        }
        writer.write_manifest_file().await
    }

    async fn manifest_file<OP: SnapshotProduceOperation, MP: ManifestProcess>(
        &mut self,
        snapshot_produce_operation: &OP,
        manifest_process: &MP,
    ) -> Result<Vec<ManifestFile>> {
        // Assert current snapshot producer contains new content to add to new snapshot.
        //
        // TODO: Allowing snapshot property setup with no added data files is a workaround.
        // We should clean it up after all necessary actions are supported.
        // For details, please refer to https://github.com/apache/iceberg-rust/issues/1548
        if self.added_data_files.is_empty()
            && self.added_delete_files.is_empty()
            && self.snapshot_properties.is_empty()
        {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "No added data files or added snapshot properties found when write a manifest file",
            ));
        }

        let existing_manifests = match self.prepared_existing.take() {
            // ARGON fork (named-file replace): computed by `prepare_removal`.
            Some(prepared) => prepared,
            None => snapshot_produce_operation.existing_manifest(self).await?,
        };
        let mut manifest_files = existing_manifests;

        // Process added entries.
        if !self.added_data_files.is_empty() {
            let added_manifests = self.write_added_manifest().await?;
            manifest_files.extend(added_manifests);
        }

        // ARGON fork: delete manifests for row-delta commits.
        if !self.added_delete_files.is_empty() {
            let delete_manifest = self.write_added_delete_manifest().await?;
            manifest_files.push(delete_manifest);
        }

        let manifest_files = manifest_process.process_manifests(self, manifest_files);
        Ok(manifest_files)
    }

    // Returns a `Summary` of the current snapshot
    fn summary<OP: SnapshotProduceOperation>(
        &self,
        snapshot_produce_operation: &OP,
    ) -> Result<Summary> {
        let mut summary_collector = SnapshotSummaryCollector::default();
        let table_metadata = self.table.metadata_ref();

        let partition_summary_limit = if let Some(limit) = table_metadata
            .properties()
            .get(TableProperties::PROPERTY_WRITE_PARTITION_SUMMARY_LIMIT)
        {
            if let Ok(limit) = limit.parse::<u64>() {
                limit
            } else {
                TableProperties::PROPERTY_WRITE_PARTITION_SUMMARY_LIMIT_DEFAULT
            }
        } else {
            TableProperties::PROPERTY_WRITE_PARTITION_SUMMARY_LIMIT_DEFAULT
        };

        summary_collector.set_partition_summary_limit(partition_summary_limit);

        for data_file in &self.added_data_files {
            // ARGON fork: the file's own spec (a file may be written under a
            // spec other than the default; validate_added_data_files checked it).
            let spec = table_metadata
                .partition_spec_by_id(data_file.partition_spec_id)
                .cloned()
                .unwrap_or_else(|| table_metadata.default_partition_spec().clone());
            summary_collector.add_file(data_file, table_metadata.current_schema().clone(), spec);
        }
        // ARGON fork: delete files count toward the summary too
        // (added-delete-files / added-equality-deletes / added-files-size).
        // The collector already handles all three content types.
        for delete_file in &self.added_delete_files {
            summary_collector.add_file(
                delete_file,
                table_metadata.current_schema().clone(),
                table_metadata.default_partition_spec().clone(),
            );
        }

        // ARGON fork (named-file replace): the removed data files count toward
        // the summary's deleted-* (and so the totals, which accumulate).
        for data_file in &self.removed_data_files {
            let spec = table_metadata
                .partition_spec_by_id(data_file.partition_spec_id)
                .cloned()
                .unwrap_or_else(|| table_metadata.default_partition_spec().clone());
            summary_collector.remove_file(data_file, table_metadata.current_schema().clone(), spec);
        }

        let previous_snapshot = table_metadata.current_snapshot();

        // User-supplied snapshot properties are applied first, then the computed
        // metrics overwrite any colliding keys. This matches iceberg-java
        // (`SnapshotProducer.summary`), where computed `added-*`/`total-*` values
        // are written after user properties so a user cannot shadow them with a
        // bad (or merely wrong) value that would corrupt the snapshot summary.
        let mut additional_properties = self.snapshot_properties.clone();
        additional_properties.extend(summary_collector.build());

        let summary = Summary {
            operation: snapshot_produce_operation.operation(),
            additional_properties,
        };

        update_snapshot_summaries(
            summary,
            previous_snapshot.map(|s| s.summary()),
            snapshot_produce_operation.truncate_full_table(),
        )
    }

    fn generate_manifest_list_file_path(&self, attempt: i64) -> String {
        format!(
            "{}/{}/snap-{}-{}-{}.{}",
            self.table.metadata().location(),
            META_ROOT_PATH,
            self.snapshot_id,
            attempt,
            self.commit_uuid,
            DataFileFormat::Avro
        )
    }

    /// Finished building the action and return the [`ActionCommit`] to the transaction.
    pub(crate) async fn commit<OP: SnapshotProduceOperation, MP: ManifestProcess>(
        mut self,
        snapshot_produce_operation: OP,
        process: MP,
    ) -> Result<ActionCommit> {
        let manifest_list_path = self.generate_manifest_list_file_path(0);
        let next_seq_num = self.table.metadata().next_sequence_number();
        let first_row_id = self.table.metadata().next_row_id();
        let writer = self
            .table
            .file_io()
            .new_output(manifest_list_path.clone())?
            .writer()
            .await?;
        let mut manifest_list_writer = match self.table.metadata().format_version() {
            FormatVersion::V1 => ManifestListWriter::v1(
                writer,
                self.snapshot_id,
                self.table.metadata().current_snapshot_id(),
            ),
            FormatVersion::V2 => ManifestListWriter::v2(
                writer,
                self.snapshot_id,
                self.table.metadata().current_snapshot_id(),
                next_seq_num,
            ),
            FormatVersion::V3 => ManifestListWriter::v3(
                writer,
                self.snapshot_id,
                self.table.metadata().current_snapshot_id(),
                next_seq_num,
                Some(first_row_id),
            ),
        };

        // ARGON fork (named-file replace): rewrite the manifests that hold a
        // removed file BEFORE the summary, which counts what was removed.
        if !self.removed_data_paths.is_empty() {
            self.prepare_removal().await?;
        }

        // Calling self.summary() before self.manifest_file() is important because self.added_data_files
        // will be set to an empty vec after self.manifest_file() returns, resulting in an empty summary
        // being generated.
        let summary = self.summary(&snapshot_produce_operation).map_err(|err| {
            Error::new(ErrorKind::Unexpected, "Failed to create snapshot summary.").with_source(err)
        })?;

        let new_manifests = self
            .manifest_file(&snapshot_produce_operation, &process)
            .await?;

        manifest_list_writer.add_manifests(new_manifests.into_iter())?;
        let writer_next_row_id = manifest_list_writer.next_row_id();
        manifest_list_writer.close().await?;

        let commit_ts = chrono::Utc::now().timestamp_millis();
        let new_snapshot = Snapshot::builder()
            .with_manifest_list(manifest_list_path)
            .with_snapshot_id(self.snapshot_id)
            .with_parent_snapshot_id(self.table.metadata().current_snapshot_id())
            .with_sequence_number(next_seq_num)
            .with_summary(summary)
            .with_schema_id(self.table.metadata().current_schema_id())
            .with_timestamp_ms(commit_ts);

        let new_snapshot = if let Some(writer_next_row_id) = writer_next_row_id {
            let assigned_rows = writer_next_row_id - self.table.metadata().next_row_id();
            new_snapshot
                .with_row_range(first_row_id, assigned_rows)
                .build()
        } else {
            new_snapshot.build()
        };

        let updates = vec![
            TableUpdate::AddSnapshot {
                snapshot: new_snapshot,
            },
            TableUpdate::SetSnapshotRef {
                ref_name: MAIN_BRANCH.to_string(),
                reference: SnapshotReference::new(
                    self.snapshot_id,
                    SnapshotRetention::branch(None, None, None),
                ),
            },
        ];

        let requirements = vec![
            TableRequirement::UuidMatch {
                uuid: self.table.metadata().uuid(),
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: self.table.metadata().current_snapshot_id(),
            },
        ];

        Ok(ActionCommit::new(updates, requirements))
    }
}
