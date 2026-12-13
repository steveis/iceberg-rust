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

//! ARGON fork (named-file replace, 2026-12-13): `RewriteFilesAction` with
//! `delete_data_files` removes exactly the named data files and keeps every
//! other live file — the commit ArgonDB's period rewrite of one partition
//! makes. Asserted on the committed snapshot's manifests and summary.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::memory::tests::new_memory_catalog;
use crate::spec::{
    DataContentType, DataFile, DataFileBuilder, DataFileFormat, FormatVersion, ManifestStatus,
    NestedField, Operation, PrimitiveType, Schema, Struct, Type,
};
use crate::table::Table;
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::{Catalog, ErrorKind, TableCreation, TableIdent};

async fn make_table(catalog: &impl Catalog) -> Table {
    let ident = TableIdent::from_strs([
        format!("ns-{}", uuid::Uuid::new_v4()),
        "argon_partial".to_string(),
    ])
    .unwrap();
    catalog
        .create_namespace(ident.namespace(), HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    let creation = TableCreation::builder()
        .name(ident.name().to_string())
        .schema(schema)
        .format_version(FormatVersion::V2)
        .build();
    catalog
        .create_table(ident.namespace(), creation)
        .await
        .unwrap()
}

fn data_file(tag: &str, rows: u64) -> DataFile {
    DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path(format!("test/{tag}-{}.parquet", uuid::Uuid::new_v4()))
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(100)
        .record_count(rows)
        .partition(Struct::empty())
        .partition_spec_id(0)
        .build()
        .unwrap()
}

async fn append(catalog: &impl Catalog, table: &Table, files: Vec<DataFile>) -> Table {
    let tx = Transaction::new(table);
    let tx = tx.fast_append().add_data_files(files).apply(tx).unwrap();
    tx.commit(catalog).await.unwrap()
}

/// path -> (status, snapshot id, data sequence number) of every ALIVE data
/// entry of the current snapshot, plus the manifest paths listed.
async fn live(table: &Table) -> (BTreeMap<String, (i64, i64)>, BTreeSet<String>) {
    let snap = table.metadata().current_snapshot().unwrap();
    let list = table.manifest_list_reader(snap).load().await.unwrap();
    let mut out = BTreeMap::new();
    let mut manifests = BTreeSet::new();
    for mf in list.entries() {
        manifests.insert(mf.manifest_path.clone());
        let m = mf.load_manifest(table.file_io()).await.unwrap();
        for e in m.entries() {
            if e.is_alive() {
                let prev = out.insert(
                    e.data_file().file_path().to_string(),
                    (e.snapshot_id().unwrap(), e.sequence_number().unwrap()),
                );
                assert!(prev.is_none(), "a file is live twice");
            }
        }
    }
    (out, manifests)
}

fn summary(table: &Table, key: &str) -> String {
    table
        .metadata()
        .current_snapshot()
        .unwrap()
        .summary()
        .additional_properties
        .get(key)
        .cloned()
        .unwrap_or_default()
}

#[tokio::test]
async fn named_replace_removes_exactly_the_named_files_and_keeps_the_rest() {
    let catalog = new_memory_catalog().await;
    let table = make_table(&catalog).await;
    let a = data_file("a", 10);
    let b = data_file("b", 20);
    let c = data_file("c", 30);
    let d = data_file("d", 40);
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let table = append(&catalog, &table, vec![b.clone(), c.clone()]).await;
    let table = append(&catalog, &table, vec![d.clone()]).await;
    let (before, manifests_before) = live(&table).await;
    assert_eq!(before.len(), 4);

    // B shares a manifest with C; D is alone in its manifest; A is untouched.
    let e = data_file("e", 60);
    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .add_data_files(vec![e.clone()])
        .delete_data_files(vec![b.file_path().to_string(), d.file_path().to_string()])
        .apply(tx)
        .unwrap();
    let table = tx.commit(&catalog).await.unwrap();

    let (after, manifests_after) = live(&table).await;
    let want: BTreeSet<&str> = [a.file_path(), c.file_path(), e.file_path()].into();
    assert_eq!(
        after.keys().map(String::as_str).collect::<BTreeSet<_>>(),
        want
    );
    // The kept files keep the snapshot that added them and their sequence number.
    assert_eq!(after[a.file_path()], before[a.file_path()]);
    assert_eq!(after[c.file_path()], before[c.file_path()]);
    // A's manifest is carried verbatim (same path); B+C's and D's are not.
    let a_manifest_kept = manifests_before
        .iter()
        .filter(|m| manifests_after.contains(*m))
        .count();
    assert_eq!(
        a_manifest_kept, 1,
        "exactly the untouched manifest is carried by path"
    );
    // The snapshot: a replace whose totals accumulate.
    let snap = table.metadata().current_snapshot().unwrap();
    assert_eq!(snap.summary().operation, Operation::Replace);
    assert_eq!(summary(&table, "total-data-files"), "3");
    assert_eq!(summary(&table, "total-records"), "100");
    assert_eq!(summary(&table, "deleted-data-files"), "2");
    assert_eq!(summary(&table, "added-data-files"), "1");
    assert_eq!(summary(&table, "deleted-records"), "60");

    // The removed entries are recorded Deleted in this snapshot.
    let list = table.manifest_list_reader(snap).load().await.unwrap();
    let mut deleted = BTreeSet::new();
    for mf in list.entries() {
        let m = mf.load_manifest(table.file_io()).await.unwrap();
        for en in m.entries() {
            if en.status() == ManifestStatus::Deleted {
                assert_eq!(en.snapshot_id(), Some(snap.snapshot_id()));
                deleted.insert(en.data_file().file_path().to_string());
            }
        }
    }
    let want_deleted: BTreeSet<String> =
        [b.file_path().to_string(), d.file_path().to_string()].into();
    assert_eq!(deleted, want_deleted);
}

#[tokio::test]
async fn a_named_file_that_is_not_live_is_refused_and_nothing_lands() {
    let catalog = new_memory_catalog().await;
    let table = make_table(&catalog).await;
    let a = data_file("a", 10);
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let before = table.metadata().current_snapshot_id();
    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .add_data_files(vec![data_file("e", 10)])
        .delete_data_files(vec!["test/never-written.parquet".to_string()])
        .apply(tx)
        .unwrap();
    let err = tx.commit(&catalog).await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    let reloaded = catalog.load_table(table.identifier()).await.unwrap();
    assert_eq!(reloaded.metadata().current_snapshot_id(), before);
}

#[tokio::test]
async fn without_named_files_the_rewrite_still_replaces_the_whole_live_set() {
    let catalog = new_memory_catalog().await;
    let table = make_table(&catalog).await;
    let table = append(&catalog, &table, vec![data_file("a", 10)]).await;
    let table = append(&catalog, &table, vec![data_file("b", 20)]).await;
    let e = data_file("e", 30);
    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .add_data_files(vec![e.clone()])
        .apply(tx)
        .unwrap();
    let table = tx.commit(&catalog).await.unwrap();
    let (after, _) = live(&table).await;
    assert_eq!(after.keys().cloned().collect::<Vec<_>>(), vec![
        e.file_path().to_string()
    ]);
    assert_eq!(summary(&table, "total-data-files"), "1");
    assert_eq!(summary(&table, "total-records"), "30");
}
