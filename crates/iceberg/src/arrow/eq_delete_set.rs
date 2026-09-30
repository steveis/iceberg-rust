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

//! ARGON: an equality-delete file applied as a HASH SET of its key rows.
//!
//! Upstream turns every row of an equality-delete file into a predicate term
//! `NOT (c1 = v1 AND c2 = v2 ...)` and ANDs them. That predicate is cloned and
//! bound once per data-file scan task and then evaluated as one Arrow kernel
//! per term per batch, so a read costs O(rows x delete rows) CPU and holds the
//! whole term tree in memory per task. Measured on an ArgonDB box
//! (2026-09-30, ms-01): a 920k-row table carrying ~3M equality-delete rows ran
//! a single full scan for more than 20 minutes at ~10 GB RSS and never
//! finished. Here each delete file is read ONCE into a set of its key rows
//! (Arrow row format, so every primitive type and any column count is one
//! code path), shared by `Arc` across every task that applies it, and a data
//! batch is filtered by one membership probe per row: O(rows + delete rows).
//!
//! Semantics follow the Iceberg spec for equality deletes: a data row is
//! deleted when every equality column equals the delete row's value, and a
//! NULL equals a NULL (the row format encodes NULL as its own value). A data
//! file that lacks an equality column (schema evolution) reads it as NULL.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, RecordBatch, new_null_array};
use arrow_cast::cast;
use arrow_row::{RowConverter, SortField};
use arrow_schema::{ArrowError, DataType};
use parquet::arrow::arrow_reader::{ArrowPredicate, ArrowPredicateFn};
use parquet::arrow::{PARQUET_FIELD_ID_META_KEY, ProjectionMask};
use parquet::schema::types::SchemaDescriptor;

use crate::{Error, ErrorKind, Result};

/// The key rows of ONE equality-delete file.
pub(crate) struct EqDeleteSet {
    /// The equality field ids, in the column order of `types` and `keys`.
    field_ids: Vec<i32>,
    /// The Arrow type each key column is compared at (the table schema's).
    types: Vec<DataType>,
    /// Encoded key rows (`arrow_row` bytes, one per delete row, deduplicated).
    keys: HashSet<Box<[u8]>>,
}

impl std::fmt::Debug for EqDeleteSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EqDeleteSet")
            .field("field_ids", &self.field_ids)
            .field("types", &self.types)
            .field("keys", &self.keys.len())
            .finish()
    }
}

fn converter(types: &[DataType]) -> std::result::Result<RowConverter, ArrowError> {
    RowConverter::new(types.iter().cloned().map(SortField::new).collect())
}

impl EqDeleteSet {
    /// An empty set over `field_ids` at `types` — deletes nothing.
    pub(crate) fn new(field_ids: Vec<i32>, types: Vec<DataType>) -> Self {
        Self {
            field_ids,
            types,
            keys: HashSet::new(),
        }
    }

    /// The set a delete file's batches build. `equality_ids` is the delete
    /// file's own list, which is also the column order the loader's schema
    /// evolution emits; a column's field-id metadata, where it carries one,
    /// must agree with it.
    #[cfg(test)]
    pub(crate) fn from_batches(batches: &[RecordBatch], equality_ids: &[i32]) -> Result<Self> {
        let mut set: Option<Self> = None;
        for batch in batches {
            set.get_or_insert(Self::for_batch(batch, equality_ids)?)
                .insert_batch(batch)?;
        }
        Ok(set.unwrap_or_else(|| Self::new(equality_ids.to_vec(), Vec::new())))
    }

    /// An empty set shaped by the first batch of a delete file.
    pub(crate) fn for_batch(batch: &RecordBatch, equality_ids: &[i32]) -> Result<Self> {
        let schema = batch.schema();
        if schema.fields().len() != equality_ids.len() {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                format!(
                    "equality delete batch has {} column(s) for {} equality id(s)",
                    schema.fields().len(),
                    equality_ids.len()
                ),
            ));
        }
        for (field, id) in schema.fields().iter().zip(equality_ids) {
            if let Some(meta) = field
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .and_then(|v| v.parse::<i32>().ok())
            {
                if meta != *id {
                    return Err(Error::new(
                        ErrorKind::DataInvalid,
                        format!(
                            "equality delete column '{}' is field {meta}, expected {id}",
                            field.name()
                        ),
                    ));
                }
            }
        }
        Ok(Self::new(
            equality_ids.to_vec(),
            schema
                .fields()
                .iter()
                .map(|f| f.data_type().clone())
                .collect(),
        ))
    }

    /// Adds every row of `batch` (its columns in this set's order).
    pub(crate) fn insert_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let converter = converter(&self.types)?;
        let columns: Vec<ArrayRef> = batch
            .columns()
            .iter()
            .zip(&self.types)
            .map(|(c, t)| cast(c, t))
            .collect::<std::result::Result<_, _>>()?;
        let rows = converter.convert_columns(&columns)?;
        self.keys.reserve(rows.num_rows());
        for row in rows.iter() {
            self.keys.insert(row.as_ref().into());
        }
        Ok(())
    }

    /// How many distinct key rows this set deletes.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    /// The equality field ids, in key-column order.
    #[cfg(test)]
    pub(crate) fn field_ids(&self) -> &[i32] {
        &self.field_ids
    }

    /// The keep-mask for `columns` — one array per equality column, in this
    /// set's order, `None` for a column the data file does not carry (read as
    /// NULL). `true` = the row survives.
    pub(crate) fn keep_mask(
        &self,
        columns: &[Option<ArrayRef>],
        num_rows: usize,
    ) -> std::result::Result<BooleanArray, ArrowError> {
        if self.keys.is_empty() || num_rows == 0 {
            return Ok(BooleanArray::from(vec![true; num_rows]));
        }
        let converter = converter(&self.types)?;
        let arrays: Vec<ArrayRef> = columns
            .iter()
            .zip(&self.types)
            .map(|(c, t)| match c {
                Some(c) => cast(c, t),
                None => Ok(new_null_array(t, num_rows)),
            })
            .collect::<std::result::Result<_, _>>()?;
        let rows = converter.convert_columns(&arrays)?;
        Ok(rows
            .iter()
            .map(|r| Some(!self.keys.contains(r.as_ref())))
            .collect())
    }

    /// This set as a Parquet row-filter predicate over one data file: it
    /// projects only the equality columns the file carries (resolved through
    /// `field_id_map`, field id -> leaf column index) and keeps a row unless
    /// its key is in the set.
    pub(crate) fn arrow_predicate(
        self: &Arc<Self>,
        parquet_schema: &SchemaDescriptor,
        field_id_map: &HashMap<i32, usize>,
    ) -> Box<dyn ArrowPredicate> {
        let present: Vec<(usize, usize)> = self
            .field_ids
            .iter()
            .enumerate()
            .filter_map(|(pos, id)| field_id_map.get(id).map(|leaf| (pos, *leaf)))
            .collect();
        let mut leaves: Vec<usize> = present.iter().map(|(_, leaf)| *leaf).collect();
        leaves.sort_unstable();
        leaves.dedup();
        // Where each present key column lands in the projected batch, whose
        // columns arrive in ascending leaf order.
        let slot: Vec<Option<usize>> = (0..self.field_ids.len())
            .map(|pos| {
                present
                    .iter()
                    .find(|(p, _)| *p == pos)
                    .map(|(_, leaf)| leaves.binary_search(leaf).unwrap())
            })
            .collect();
        let set = Arc::clone(self);
        let mask = ProjectionMask::leaves(parquet_schema, leaves);
        Box::new(ArrowPredicateFn::new(mask, move |batch: RecordBatch| {
            let columns: Vec<Option<ArrayRef>> = slot
                .iter()
                .map(|s| s.map(|i| Arc::clone(batch.column(i))))
                .collect();
            set.keep_mask(&columns, batch.num_rows())
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_array::{Int32Array, Int64Array, StringArray};
    use arrow_schema::{Field, Schema as ArrowSchema};

    use super::*;

    fn field(name: &str, t: DataType, id: i32) -> Field {
        Field::new(name, t, true).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            id.to_string(),
        )]))
    }

    fn del_batch(ids: Vec<Option<i64>>) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![field("id", DataType::Int64, 1)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(ids))]).unwrap()
    }

    /// BOTH POLARITIES: a key the delete file names is dropped, a key it does
    /// not name survives — and the mask is per row, not per batch.
    #[test]
    fn a_deleted_key_is_dropped_and_an_undeleted_key_survives() {
        let set = EqDeleteSet::from_batches(&[del_batch(vec![Some(2), Some(4)])], &[1]).unwrap();
        assert_eq!(set.len(), 2);
        assert_eq!(set.field_ids(), &[1]);
        let data: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5]));
        let mask = set.keep_mask(&[Some(data)], 5).unwrap();
        assert_eq!(
            mask,
            BooleanArray::from(vec![true, false, true, false, true])
        );
    }

    /// An empty delete file deletes nothing (the control for the above).
    #[test]
    fn an_empty_delete_set_keeps_every_row() {
        let set = EqDeleteSet::from_batches(&[del_batch(vec![])], &[1]).unwrap();
        let data: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let mask = set.keep_mask(&[Some(data)], 3).unwrap();
        assert_eq!(mask, BooleanArray::from(vec![true, true, true]));
    }

    /// The Iceberg spec: an equality delete of NULL deletes NULL rows, and a
    /// delete of a value never deletes a NULL row.
    #[test]
    fn a_null_key_matches_only_a_null_delete() {
        let data: ArrayRef = Arc::new(Int64Array::from(vec![None, Some(7)]));
        let only_seven = EqDeleteSet::from_batches(&[del_batch(vec![Some(7)])], &[1]).unwrap();
        assert_eq!(
            only_seven.keep_mask(&[Some(Arc::clone(&data))], 2).unwrap(),
            BooleanArray::from(vec![true, false])
        );
        let null_too = EqDeleteSet::from_batches(&[del_batch(vec![None])], &[1]).unwrap();
        assert_eq!(
            null_too.keep_mask(&[Some(data)], 2).unwrap(),
            BooleanArray::from(vec![false, true])
        );
    }

    /// A data file written before the equality column existed reads it as
    /// NULL: only a NULL delete removes its rows.
    #[test]
    fn a_column_the_data_file_lacks_reads_as_null() {
        let value_only = EqDeleteSet::from_batches(&[del_batch(vec![Some(1)])], &[1]).unwrap();
        assert_eq!(
            value_only.keep_mask(&[None], 2).unwrap(),
            BooleanArray::from(vec![true, true])
        );
        let null_delete = EqDeleteSet::from_batches(&[del_batch(vec![None])], &[1]).unwrap();
        assert_eq!(
            null_delete.keep_mask(&[None], 2).unwrap(),
            BooleanArray::from(vec![false, false])
        );
    }

    /// A data file whose column was PROMOTED (int -> long) compares at the
    /// table type, and a two-column key matches only on BOTH columns.
    #[test]
    fn a_promoted_column_and_a_two_column_key_compare_whole_keys() {
        let schema = Arc::new(ArrowSchema::new(vec![
            field("id", DataType::Int64, 1),
            field("region", DataType::Utf8, 2),
        ]));
        let del = RecordBatch::try_new(schema, vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["a", "b"])),
        ])
        .unwrap();
        let set = EqDeleteSet::from_batches(&[del], &[1, 2]).unwrap();
        let ids: ArrayRef = Arc::new(Int32Array::from(vec![1, 1, 2, 2]));
        let regions: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "b", "a"]));
        assert_eq!(
            set.keep_mask(&[Some(ids), Some(regions)], 4).unwrap(),
            BooleanArray::from(vec![false, true, false, true])
        );
    }

    /// THE SCALE THIS EXISTS FOR, as a bound rather than a benchmark: a
    /// million-key delete set filters a million-row batch in one pass. The
    /// term-per-row predicate this replaces would evaluate 10^12 comparisons
    /// here; this finishes in well under the generous bound on any box.
    #[test]
    fn a_million_key_delete_set_filters_a_million_rows_in_one_pass() {
        let n: i64 = 1_000_000;
        let set =
            EqDeleteSet::from_batches(&[del_batch((0..n).map(|i| Some(i * 2)).collect())], &[1])
                .unwrap();
        let data: ArrayRef = Arc::new(Int64Array::from((0..n).collect::<Vec<_>>()));
        let t = std::time::Instant::now();
        let mask = set.keep_mask(&[Some(data)], n as usize).unwrap();
        let secs = t.elapsed().as_secs_f64();
        assert_eq!(mask.true_count(), (n / 2) as usize);
        assert!(secs < 30.0, "keep_mask over 1M x 1M took {secs:.1}s");
    }
}
