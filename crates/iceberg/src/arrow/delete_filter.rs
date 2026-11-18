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

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;
use tokio::sync::oneshot::Receiver;

use crate::arrow::eq_delete_set::EqDeleteSet;
use crate::delete_vector::DeleteVector;
use crate::expr::Predicate::AlwaysTrue;
use crate::expr::{Bind, BoundPredicate, Predicate, and_all};
use crate::runtime::Runtime;
use crate::scan::{FileScanTask, FileScanTaskDeleteFile};
use crate::spec::DataContentType;
use crate::{Error, ErrorKind, Result};

/// ARGON: what one loaded equality-delete file is applied as. A file whose
/// equality columns are all top-level primitives is a hash [`EqDeleteSet`]
/// (one membership probe per data row); any other shape keeps upstream's
/// per-row predicate. See `eq_delete_set.rs` for why the set exists.
#[derive(Clone, Debug)]
pub(crate) enum EqDelete {
    Predicate(Predicate),
    Set(Arc<EqDeleteSet>),
}

impl From<Predicate> for EqDelete {
    fn from(p: Predicate) -> Self {
        EqDelete::Predicate(p)
    }
}

#[derive(Debug)]
enum EqDelState {
    Loading(Arc<Notify>),
    Loaded(EqDelete),
}

/// State tracking for positional delete files.
/// Unlike equality deletes, positional deletes must be fully loaded before
/// the ArrowReader proceeds because retrieval is synchronous and non-blocking.
#[derive(Debug)]
enum PosDelState {
    /// The file is currently being loaded by a task.
    /// The notifier allows other tasks to wait for completion.
    Loading(Arc<Notify>),
    /// The file has been fully loaded and merged into the delete vector map.
    Loaded,
}

#[derive(Debug, Default)]
struct DeleteFileFilterState {
    delete_vectors: HashMap<String, Arc<Mutex<DeleteVector>>>,
    equality_deletes: HashMap<String, EqDelState>,
    positional_deletes: HashMap<String, PosDelState>,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteFilter {
    state: Arc<RwLock<DeleteFileFilterState>>,
    runtime: Runtime,
}

/// Action to take when trying to start loading a positional delete file
pub(crate) enum PosDelLoadAction {
    /// The file is not loaded, the caller should load it.
    Load,
    /// The file is already loaded, nothing to do.
    AlreadyLoaded,
    /// The file is currently being loaded by another task.
    /// The caller *must* wait for this notifier to ensure data availability
    /// before returning, as subsequent access (get_delete_vector) is synchronous.
    ///
    /// The `Notified` is created while the state lock is held, so it exists
    /// before the loader can call `notify_waiters()`: `notify_waiters()`
    /// stores no permit, and a `Notified` created after it would wait forever
    /// (upstream apache/iceberg-rust #2859).
    WaitFor(OwnedNotified),
}

impl DeleteFilter {
    /// Create a new DeleteFilter with the given runtime.
    pub(crate) fn new(runtime: Runtime) -> Self {
        Self {
            state: Arc::new(RwLock::new(DeleteFileFilterState::default())),
            runtime,
        }
    }

    /// Retrieve a delete vector for the data file associated with a given file scan task
    pub(crate) fn get_delete_vector(
        &self,
        file_scan_task: &FileScanTask,
    ) -> Option<Arc<Mutex<DeleteVector>>> {
        self.get_delete_vector_for_path(file_scan_task.data_file_path())
    }

    /// Retrieve a delete vector for a data file
    pub(crate) fn get_delete_vector_for_path(
        &self,
        data_file_path: &str,
    ) -> Option<Arc<Mutex<DeleteVector>>> {
        self.state
            .read()
            .ok()
            .and_then(|st| st.delete_vectors.get(data_file_path).cloned())
    }

    pub(crate) fn try_start_eq_del_load(&self, file_path: &str) -> Option<Arc<Notify>> {
        let mut state = self.state.write().unwrap();

        // Skip if already loaded/loading - another task owns it
        if state.equality_deletes.contains_key(file_path) {
            return None;
        }

        // Mark as loading to prevent duplicate work
        let notifier = Arc::new(Notify::new());
        state
            .equality_deletes
            .insert(file_path.to_string(), EqDelState::Loading(notifier.clone()));

        Some(notifier)
    }

    /// Attempts to mark a positional delete file as "loading".
    ///
    /// Returns an action dictating whether the caller should load the file,
    /// wait for another task to load it, or do nothing.
    pub(crate) fn try_start_pos_del_load(&self, file_path: &str) -> PosDelLoadAction {
        let mut state = self.state.write().unwrap();

        if let Some(state) = state.positional_deletes.get(file_path) {
            match state {
                PosDelState::Loaded => return PosDelLoadAction::AlreadyLoaded,
                PosDelState::Loading(notify) => {
                    return PosDelLoadAction::WaitFor(notify.clone().notified_owned());
                }
            }
        }

        let notifier = Arc::new(Notify::new());
        state
            .positional_deletes
            .insert(file_path.to_string(), PosDelState::Loading(notifier));

        PosDelLoadAction::Load
    }

    /// Marks a positional delete file as successfully loaded and notifies any waiting tasks.
    pub(crate) fn finish_pos_del_load(&self, file_path: &str) {
        let notify = {
            let mut state = self.state.write().unwrap();
            if let Some(PosDelState::Loading(notify)) = state
                .positional_deletes
                .insert(file_path.to_string(), PosDelState::Loaded)
            {
                Some(notify)
            } else {
                None
            }
        };

        if let Some(notify) = notify {
            notify.notify_waiters();
        }
    }

    /// Retrieve the equality delete predicate for a given eq delete file path
    pub(crate) async fn get_equality_delete_predicate_for_delete_file_path(
        &self,
        file_path: &str,
    ) -> Option<EqDelete> {
        // Build the `Notified` while holding the read lock. `notified_owned()` records tokio's
        // `notify_waiters_calls` counter at construction and completes on first poll if that
        // counter has since advanced. Reading the counter under the lock guarantees it is taken
        // before `insert_equality_delete` can advance it via `notify_waiters()`, so the
        // notification is never missed even though we `.await` after releasing the lock
        // (upstream apache/iceberg-rust #3268; the 2026-11-17 stalled view refresh).
        let notified = {
            match self.state.read().unwrap().equality_deletes.get(file_path) {
                None => return None,
                Some(EqDelState::Loading(notifier)) => notifier.clone().notified_owned(),
                Some(EqDelState::Loaded(predicate)) => {
                    return Some(predicate.clone());
                }
            }
        };

        notified.await;

        match self.state.read().unwrap().equality_deletes.get(file_path) {
            Some(EqDelState::Loaded(predicate)) => Some(predicate.clone()),
            _ => unreachable!("Cannot be any other state than loaded"),
        }
    }

    /// ARGON: the hash-set equality deletes that apply to the provided task —
    /// the half [`Self::build_equality_delete_predicate`] leaves out. Each is
    /// applied as its own Parquet row-filter predicate.
    pub(crate) async fn equality_delete_sets(
        &self,
        file_scan_task: &FileScanTask,
    ) -> Result<Vec<Arc<EqDeleteSet>>> {
        let mut sets = Vec::new();
        for delete in &file_scan_task.deletes {
            if !is_equality_delete(delete) {
                continue;
            }
            match self
                .get_equality_delete_predicate_for_delete_file_path(&delete.file_path)
                .await
            {
                Some(EqDelete::Set(set)) => sets.push(set),
                Some(EqDelete::Predicate(_)) => {}
                None => {
                    return Err(Error::new(
                        ErrorKind::Unexpected,
                        format!(
                            "Missing predicate for equality delete file '{}'",
                            delete.file_path
                        ),
                    ));
                }
            }
        }
        Ok(sets)
    }

    /// Builds eq delete predicate for the provided task (the files loaded as
    /// a predicate; the hash-set files are [`Self::equality_delete_sets`]).
    pub(crate) async fn build_equality_delete_predicate(
        &self,
        file_scan_task: &FileScanTask,
    ) -> Result<Option<BoundPredicate>> {
        // * Filter the task's deletes into just the Equality deletes
        // * Retrieve the unbound predicate for each from self.state.equality_deletes
        // * Logical-AND them all together to get a single combined `Predicate`
        // * Bind the predicate to the task's schema to get a `BoundPredicate`

        // ARGON: collected into a Vec and combined by `and_all` as a BALANCED
        // tree. The left-deep fold this replaces made the predicate's depth
        // equal to the number of equality-delete files on the data file, and
        // the `bind` below recurses once per level — the 2026-08-28 demo-tail
        // stack overflow was ~1,383 levels of `Predicate::bind` on a 2 MiB
        // tokio worker stack. The sibling per-ROW combine in
        // `caching_delete_file_loader` had already been balanced for exactly
        // this reason; this per-FILE half had been left linear.
        let mut predicates = Vec::with_capacity(file_scan_task.deletes.len());
        for delete in &file_scan_task.deletes {
            if !is_equality_delete(delete) {
                continue;
            }

            let predicate = match self
                .get_equality_delete_predicate_for_delete_file_path(&delete.file_path)
                .await
            {
                Some(EqDelete::Predicate(predicate)) => Some(predicate),
                Some(EqDelete::Set(_)) => continue,
                None => None,
            };
            let Some(predicate) = predicate else {
                return Err(Error::new(
                    ErrorKind::Unexpected,
                    format!(
                        "Missing predicate for equality delete file '{}'",
                        delete.file_path
                    ),
                ));
            };

            predicates.push(predicate);
        }

        let combined_predicate = and_all(predicates);

        if combined_predicate == AlwaysTrue {
            return Ok(None);
        }

        let bound_predicate = combined_predicate
            .bind(file_scan_task.schema.clone(), file_scan_task.case_sensitive)?;
        Ok(Some(bound_predicate))
    }

    pub(crate) fn upsert_delete_vector(
        &mut self,
        data_file_path: String,
        delete_vector: DeleteVector,
    ) {
        let mut state = self.state.write().unwrap();

        let Some(entry) = state.delete_vectors.get_mut(&data_file_path) else {
            state
                .delete_vectors
                .insert(data_file_path, Arc::new(Mutex::new(delete_vector)));
            return;
        };

        *entry.lock().unwrap() |= delete_vector;
    }

    /// Stores the equality delete that `eq_del` delivers, and wakes the tasks
    /// waiting on `notify` — the notifier [`Self::try_start_eq_del_load`]
    /// stored. Until upstream apache/iceberg-rust #3697 this function made a
    /// NEW notifier and replaced the stored one, so a task that had read the
    /// first was never woken.
    pub(crate) fn insert_equality_delete(
        &self,
        delete_file_path: &str,
        notify: Arc<Notify>,
        eq_del: Receiver<impl Into<EqDelete> + Send + 'static>,
    ) {
        debug_assert!(matches!(
            self.state.read().unwrap().equality_deletes.get(delete_file_path),
            Some(EqDelState::Loading(stored)) if Arc::ptr_eq(stored, &notify)
        ));

        let state = self.state.clone();
        let delete_file_path = delete_file_path.to_string();
        self.runtime.cpu().spawn(async move {
            let eq_del: EqDelete = eq_del.await.unwrap().into();
            {
                let mut state = state.write().unwrap();
                state
                    .equality_deletes
                    .insert(delete_file_path, EqDelState::Loaded(eq_del));
            }
            notify.notify_waiters();
        });
    }
}

pub(crate) fn is_equality_delete(f: &FileScanTaskDeleteFile) -> bool {
    matches!(f.file_type, DataContentType::EqualityDeletes)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::fs::File;
    use std::path::Path;
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::Schema as ArrowSchema;
    use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;
    use tempfile::TempDir;

    use super::*;
    use crate::arrow::caching_delete_file_loader::CachingDeleteFileLoader;
    use crate::expr::Reference;
    use crate::io::FileIO;
    use crate::spec::{DataFileFormat, Datum, NestedField, PrimitiveType, Schema, Type};

    type ArrowSchemaRef = Arc<ArrowSchema>;

    const FIELD_ID_POSITIONAL_DELETE_FILE_PATH: u64 = 2147483546;
    const FIELD_ID_POSITIONAL_DELETE_POS: u64 = 2147483545;

    #[tokio::test]
    async fn test_delete_file_filter_load_deletes() {
        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path();
        let file_io = FileIO::new_with_fs();

        let delete_file_loader =
            CachingDeleteFileLoader::new(file_io.clone(), 10, Runtime::current());

        let file_scan_tasks = setup(table_location);

        let delete_filter = delete_file_loader
            .load_deletes(&file_scan_tasks[0].deletes, file_scan_tasks[0].schema_ref())
            .await
            .unwrap()
            .unwrap();

        let result = delete_filter
            .get_delete_vector(&file_scan_tasks[0])
            .unwrap();
        assert_eq!(result.lock().unwrap().len(), 12); // pos dels from pos del file 1 and 2

        let delete_filter = delete_file_loader
            .load_deletes(&file_scan_tasks[1].deletes, file_scan_tasks[1].schema_ref())
            .await
            .unwrap()
            .unwrap();

        let result = delete_filter
            .get_delete_vector(&file_scan_tasks[1])
            .unwrap();
        assert_eq!(result.lock().unwrap().len(), 8); // no pos dels for file 3
    }

    pub(crate) fn setup(table_location: &Path) -> Vec<FileScanTask> {
        let data_file_schema = Arc::new(Schema::builder().build().unwrap());
        let positional_delete_schema = create_pos_del_schema();

        let file_path_values = [
            vec![format!("{}/1.parquet", table_location.to_str().unwrap()); 8],
            vec![format!("{}/1.parquet", table_location.to_str().unwrap()); 8],
            vec![format!("{}/2.parquet", table_location.to_str().unwrap()); 8],
        ];
        let pos_values = [
            vec![0i64, 1, 3, 5, 6, 8, 1022, 1023],
            vec![0i64, 1, 3, 5, 20, 21, 22, 23],
            vec![0i64, 1, 3, 5, 6, 8, 1022, 1023],
        ];

        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();

        for n in 1..=3 {
            let file_path_vals = file_path_values.get(n - 1).unwrap();
            let file_path_col = Arc::new(StringArray::from_iter_values(file_path_vals));

            let pos_vals = pos_values.get(n - 1).unwrap();
            let pos_col = Arc::new(Int64Array::from_iter_values(pos_vals.clone()));

            let positional_deletes_to_write =
                RecordBatch::try_new(positional_delete_schema.clone(), vec![
                    file_path_col.clone(),
                    pos_col.clone(),
                ])
                .unwrap();

            let file = File::create(format!(
                "{}/pos-del-{}.parquet",
                table_location.to_str().unwrap(),
                n
            ))
            .unwrap();
            let mut writer = ArrowWriter::try_new(
                file,
                positional_deletes_to_write.schema(),
                Some(props.clone()),
            )
            .unwrap();

            writer
                .write(&positional_deletes_to_write)
                .expect("Writing batch");

            // writer must be closed to write footer
            writer.close().unwrap();
        }

        let pos_del_1 = FileScanTaskDeleteFile::builder()
            .with_file_path(format!(
                "{}/pos-del-1.parquet",
                table_location.to_str().unwrap()
            ))
            .with_file_size_in_bytes(
                std::fs::metadata(format!(
                    "{}/pos-del-1.parquet",
                    table_location.to_str().unwrap()
                ))
                .unwrap()
                .len(),
            )
            .with_file_type(DataContentType::PositionDeletes)
            .with_partition_spec_id(0)
            .build();

        let pos_del_2 = FileScanTaskDeleteFile::builder()
            .with_file_path(format!(
                "{}/pos-del-2.parquet",
                table_location.to_str().unwrap()
            ))
            .with_file_size_in_bytes(
                std::fs::metadata(format!(
                    "{}/pos-del-2.parquet",
                    table_location.to_str().unwrap()
                ))
                .unwrap()
                .len(),
            )
            .with_file_type(DataContentType::PositionDeletes)
            .with_partition_spec_id(0)
            .build();

        let pos_del_3 = FileScanTaskDeleteFile::builder()
            .with_file_path(format!(
                "{}/pos-del-3.parquet",
                table_location.to_str().unwrap()
            ))
            .with_file_size_in_bytes(
                std::fs::metadata(format!(
                    "{}/pos-del-3.parquet",
                    table_location.to_str().unwrap()
                ))
                .unwrap()
                .len(),
            )
            .with_file_type(DataContentType::PositionDeletes)
            .with_partition_spec_id(0)
            .build();

        let file_scan_tasks = vec![
            FileScanTask::builder()
                .with_file_size_in_bytes(0)
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{}/1.parquet", table_location.to_str().unwrap()))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(data_file_schema.clone())
                .with_project_field_ids(vec![])
                .with_deletes(vec![pos_del_1, pos_del_2.clone()])
                .with_case_sensitive(false)
                .build(),
            FileScanTask::builder()
                .with_file_size_in_bytes(0)
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{}/2.parquet", table_location.to_str().unwrap()))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(data_file_schema.clone())
                .with_project_field_ids(vec![])
                .with_deletes(vec![pos_del_3])
                .with_case_sensitive(false)
                .build(),
        ];

        file_scan_tasks
    }

    pub(crate) fn create_pos_del_schema() -> ArrowSchemaRef {
        let fields = vec![
            arrow_schema::Field::new("file_path", arrow_schema::DataType::Utf8, false)
                .with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    FIELD_ID_POSITIONAL_DELETE_FILE_PATH.to_string(),
                )])),
            arrow_schema::Field::new("pos", arrow_schema::DataType::Int64, false).with_metadata(
                HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    FIELD_ID_POSITIONAL_DELETE_POS.to_string(),
                )]),
            ),
        ];
        Arc::new(arrow_schema::Schema::new(fields))
    }

    #[tokio::test]
    async fn test_build_equality_delete_predicate_case_sensitive() {
        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "Id", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );

        // ---------- fake FileScanTask ----------
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(0)
            .with_start(0)
            .with_length(0)
            .with_data_file_path("data.parquet".to_string())
            .with_data_file_format(crate::spec::DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![])
            .with_deletes(vec![
                FileScanTaskDeleteFile::builder()
                    .with_file_path("eq-del.parquet".to_string())
                    .with_file_size_in_bytes(1) // never read; this test fails before opening the file
                    .with_file_type(DataContentType::EqualityDeletes)
                    .with_partition_spec_id(0)
                    .build(),
            ])
            .with_case_sensitive(true)
            .build();

        let filter = DeleteFilter::new(Runtime::current());

        // ---------- insert equality delete predicate ----------
        let pred = Reference::new("id").equal_to(Datum::long(10));

        let (tx, rx) = tokio::sync::oneshot::channel();
        let notify = filter.try_start_eq_del_load("eq-del.parquet").unwrap();
        filter.insert_equality_delete("eq-del.parquet", notify, rx);

        tx.send(pred).unwrap();

        // ---------- should FAIL ----------
        let result = filter.build_equality_delete_predicate(&task).await;

        assert!(
            result.is_err(),
            "case_sensitive=true should fail when column case mismatches"
        );
    }
    /// ARGON incident profile (2026-08-28 demo-tail crash). The tail aborted
    /// with `fatal runtime error: stack overflow` binding the predicate THIS
    /// function builds: ~1,383 equality-delete files on a single data file,
    /// combined left-deep, and `Predicate::bind` recurses once per level
    /// (~1.5 KiB of frame) against a 2 MiB tokio worker stack.
    ///
    /// Against the linear fold this test does not "fail" — it ABORTS THE TEST
    /// PROCESS, which is precisely why the defect reached production as a
    /// crash rather than an error. With the balanced combine it returns.
    #[tokio::test]
    async fn test_build_equality_delete_predicate_at_incident_scale() {
        const N: usize = 1500;

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );

        let deletes: Vec<FileScanTaskDeleteFile> = (0..N)
            .map(|i| {
                FileScanTaskDeleteFile::builder()
                    .with_file_path(format!("eq-del-{i}.parquet"))
                    .with_file_size_in_bytes(1)
                    .with_file_type(DataContentType::EqualityDeletes)
                    .with_partition_spec_id(0)
                    .build()
            })
            .collect();

        let task = FileScanTask::builder()
            .with_file_size_in_bytes(0)
            .with_start(0)
            .with_length(0)
            .with_data_file_path("data.parquet".to_string())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![])
            .with_deletes(deletes)
            .with_case_sensitive(false)
            .build();

        let filter = DeleteFilter::new(Runtime::current());
        for i in 0..N {
            let (tx, rx) = tokio::sync::oneshot::channel();
            let path = format!("eq-del-{i}.parquet");
            let notify = filter.try_start_eq_del_load(&path).unwrap();
            filter.insert_equality_delete(&path, notify, rx);
            tx.send(Reference::new("id").equal_to(Datum::long(i as i64)))
                .unwrap();
        }

        let bound = filter
            .build_equality_delete_predicate(&task)
            .await
            .expect("bind must not overflow the stack at incident scale");

        assert!(
            bound.is_some(),
            "{N} equality-delete files must produce a bound predicate"
        );
    }

    /// Upstream apache/iceberg-rust #2859's shape: the loader finishes BEFORE
    /// the waiter awaits. The `Notified` was created under the lock, so the
    /// wait completes; on the previous shape it never did.
    #[tokio::test]
    async fn test_wait_for_completes_when_load_finishes_before_await() {
        let filter = DeleteFilter::new(Runtime::current());
        assert!(matches!(
            filter.try_start_pos_del_load("pos-del.parquet"),
            PosDelLoadAction::Load
        ));
        let PosDelLoadAction::WaitFor(notified) = filter.try_start_pos_del_load("pos-del.parquet")
        else {
            panic!("a second starter must be told to wait");
        };
        filter.finish_pos_del_load("pos-del.parquet");
        tokio::time::timeout(std::time::Duration::from_secs(5), notified)
            .await
            .expect("a waiter whose load finished before it awaited is still woken");
    }

    /// Upstream apache/iceberg-rust #3697's shape: a waiter that read the
    /// notifier `try_start_eq_del_load` stored is woken by the predicate's
    /// arrival. On the previous shape `insert_equality_delete` replaced that
    /// notifier and the waiter parked forever.
    #[tokio::test]
    async fn test_eq_del_waiter_registered_before_insert_is_woken() {
        let filter = DeleteFilter::new(Runtime::current());
        let notify = filter.try_start_eq_del_load("eq-del.parquet").unwrap();
        let waiter = {
            let f = filter.clone();
            tokio::spawn(async move {
                f.get_equality_delete_predicate_for_delete_file_path("eq-del.parquet")
                    .await
            })
        };
        tokio::task::yield_now().await;
        let (tx, rx) = tokio::sync::oneshot::channel();
        filter.insert_equality_delete("eq-del.parquet", notify, rx);
        tx.send(Reference::new("id").equal_to(Datum::long(1))).unwrap();
        let got = tokio::time::timeout(std::time::Duration::from_secs(5), waiter)
            .await
            .expect("the waiter registered before insert_equality_delete is woken")
            .unwrap();
        assert!(matches!(got, Some(EqDelete::Predicate(_))));
    }

    /// ARGON (the 2026-11-17 stalled view refresh): many consumers rush the
    /// equality-delete gate at random offsets around the loader's start and
    /// its transition to Loaded. No consumer may park forever. On the previous
    /// shape 5.6% of the consumers that checked in the swap's window did.
    #[test]
    fn argon_eq_del_waiters_are_never_lost() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::{Duration, Instant};
        let iters: usize = std::env::var("ARGON_STRESS_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3000);
        let consumers = 8usize;
        let spread_ns = 30_000u64;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(16)
            .enable_all()
            .build()
            .unwrap();
        let runtime = Runtime::new(&rt);
        let seed = AtomicUsize::new(0x9e37_79b9);
        let lost = rt.block_on(async move {
            let mut lost = 0usize;
            for i in 0..iters {
                let filter = DeleteFilter::new(runtime.clone());
                let path = "eq-del.parquet";
                let go = Arc::new(AtomicBool::new(false));
                let (tx, rx) = tokio::sync::oneshot::channel();
                let mut handles = Vec::with_capacity(consumers);
                for c in 0..consumers {
                    let f = filter.clone();
                    let go = go.clone();
                    let mut x = seed.fetch_add(0x6a09_e667, Ordering::Relaxed) ^ (i * 31 + c);
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let off = Duration::from_nanos((x as u64) % spread_ns);
                    handles.push(tokio::spawn(async move {
                        while !go.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                        let t = Instant::now();
                        while t.elapsed() < off {
                            std::hint::spin_loop();
                        }
                        f.get_equality_delete_predicate_for_delete_file_path(path).await
                    }));
                }
                let producer = {
                    let f = filter.clone();
                    let go = go.clone();
                    tokio::spawn(async move {
                        while !go.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                        let notify = f.try_start_eq_del_load(path).unwrap();
                        f.insert_equality_delete(path, notify, rx);
                        tx.send(Reference::new("id").equal_to(Datum::long(i as i64)))
                            .unwrap();
                    })
                };
                tokio::task::yield_now().await;
                go.store(true, Ordering::Release);
                producer.await.unwrap();
                for h in handles {
                    match tokio::time::timeout(Duration::from_millis(50), h).await {
                        // `None`: the consumer checked before the load was started.
                        Ok(Ok(Some(_) | None)) => {}
                        Ok(Err(e)) => panic!("consumer task failed at iter {i}: {e}"),
                        Err(_) => lost += 1,
                    }
                }
            }
            lost
        });
        assert_eq!(
            lost, 0,
            "{lost} consumer(s) parked forever on an equality-delete notifier"
        );
    }
}
