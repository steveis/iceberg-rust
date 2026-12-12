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

//! ARGON fork: add a partition spec to an EXISTING table and make it the
//! default (the `AddSpec` + `SetDefaultSpec` metadata updates). Files written
//! before keep the spec they were written under; the table's earlier specs
//! stay in `partition-specs`, so those files stay readable.

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::Result;
use crate::spec::{SchemaRef, Transform, UnboundPartitionField, UnboundPartitionSpec};
use crate::table::Table;
use crate::transaction::{ActionCommit, TransactionAction};
use crate::{Error, ErrorKind, TableRequirement, TableUpdate};

/// A partition field whose source column is resolved at commit time, against
/// the schema the commit is made on.
#[derive(Debug, PartialEq, Eq, Clone)]
struct PendingPartitionField {
    source: String,
    name: String,
    transform: Transform,
}

impl PendingPartitionField {
    fn to_unbound(&self, schema: &SchemaRef) -> Result<UnboundPartitionField> {
        let source_id = schema.field_id_by_name(&self.source).ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                format!("Cannot find field {} in table schema", self.source),
            )
        })?;
        Ok(UnboundPartitionField::builder()
            .source_id(source_id)
            .name(self.name.clone())
            .transform(self.transform)
            .build())
    }
}

/// Transaction action that adds a partition spec to a table and sets it as
/// the table's default spec.
pub struct AddDefaultPartitionSpecAction {
    pending_fields: Vec<PendingPartitionField>,
}

impl AddDefaultPartitionSpecAction {
    /// Creates an action that adds no field until [`Self::add_field`] is called.
    pub fn new() -> Self {
        AddDefaultPartitionSpecAction {
            pending_fields: vec![],
        }
    }

    /// Adds a partition field: `transform` of the column `source`, named `name`.
    pub fn add_field(mut self, source: &str, name: &str, transform: Transform) -> Self {
        self.pending_fields.push(PendingPartitionField {
            source: source.to_string(),
            name: name.to_string(),
            transform,
        });
        self
    }
}

impl Default for AddDefaultPartitionSpecAction {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl TransactionAction for AddDefaultPartitionSpecAction {
    async fn commit(self: Arc<Self>, table: &Table) -> Result<ActionCommit> {
        let metadata = table.metadata();
        let current_schema = metadata.current_schema();
        let fields = self
            .pending_fields
            .iter()
            .map(|p| p.to_unbound(current_schema))
            .collect::<Result<Vec<_>>>()?;
        let spec = UnboundPartitionSpec::builder()
            .add_partition_fields(fields)?
            .build();
        // Bind once here so an invalid spec (a transform the column's type does
        // not admit) is refused before anything is sent to a catalog.
        spec.clone().bind(current_schema.clone())?;

        let updates = vec![
            TableUpdate::AddSpec { spec },
            TableUpdate::SetDefaultSpec { spec_id: -1 },
        ];
        let requirements = vec![
            TableRequirement::CurrentSchemaIdMatch {
                current_schema_id: current_schema.schema_id(),
            },
            TableRequirement::DefaultSpecIdMatch {
                default_spec_id: metadata.default_partition_spec_id(),
            },
            TableRequirement::LastAssignedPartitionIdMatch {
                last_assigned_partition_id: metadata.last_partition_id(),
            },
        ];
        Ok(ActionCommit::new(updates, requirements))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use as_any::Downcast;

    use crate::memory::tests::new_memory_catalog;
    use crate::spec::{
        DataContentType, DataFileBuilder, DataFileFormat, Literal, ManifestContentType,
        NestedField, PrimitiveType, Schema, Struct, Transform, Type, UnboundPartitionSpec,
    };
    use crate::transaction::tests::make_v2_table;
    use crate::transaction::update_partition_spec::{
        AddDefaultPartitionSpecAction, PendingPartitionField,
    };
    use crate::transaction::{ApplyTransactionAction, Transaction, TransactionAction};
    use crate::{Catalog, NamespaceIdent, TableCreation, TableIdent, TableRequirement, TableUpdate};

    #[test]
    fn test_add_default_partition_spec_records_its_fields() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);
        let tx = tx
            .add_default_partition_spec()
            .add_field("x", "x_bucket", Transform::Bucket(4))
            .apply(tx)
            .unwrap();
        let action = (*tx.actions[0])
            .downcast_ref::<AddDefaultPartitionSpecAction>()
            .unwrap();
        assert_eq!(action.pending_fields, vec![PendingPartitionField {
            source: "x".to_string(),
            name: "x_bucket".to_string(),
            transform: Transform::Bucket(4),
        }]);
    }

    #[tokio::test]
    async fn test_add_default_partition_spec_updates_and_requirements() {
        let table = make_v2_table();
        let md = table.metadata();
        let action = Arc::new(
            AddDefaultPartitionSpecAction::new().add_field("x", "x_bucket", Transform::Bucket(4)),
        );
        let mut commit = action.commit(&table).await.unwrap();
        let updates = commit.take_updates();
        assert_eq!(updates.len(), 2);
        match &updates[0] {
            TableUpdate::AddSpec { spec } => {
                assert_eq!(spec.fields().len(), 1);
                assert_eq!(spec.fields()[0].name, "x_bucket");
                assert_eq!(spec.fields()[0].transform, Transform::Bucket(4));
                assert_eq!(
                    spec.fields()[0].source_id,
                    md.current_schema().field_id_by_name("x").unwrap()
                );
            }
            other => panic!("expected AddSpec, got {other:?}"),
        }
        assert_eq!(updates[1], TableUpdate::SetDefaultSpec { spec_id: -1 });
        let requirements = commit.take_requirements();
        assert!(requirements.contains(&TableRequirement::DefaultSpecIdMatch {
            default_spec_id: md.default_partition_spec_id()
        }));
        assert!(
            requirements.contains(&TableRequirement::LastAssignedPartitionIdMatch {
                last_assigned_partition_id: md.last_partition_id()
            })
        );
    }

    #[tokio::test]
    async fn test_add_default_partition_spec_refuses_an_unknown_column() {
        let table = make_v2_table();
        let action = Arc::new(
            AddDefaultPartitionSpecAction::new().add_field("nope", "nope_day", Transform::Day),
        );
        assert!(action.commit(&table).await.is_err());
    }

    fn unpartitioned_creation(name: &str) -> TableCreation {
        TableCreation::builder()
            .name(name.to_string())
            .schema(
                Schema::builder()
                    .with_fields(vec![
                        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long))
                            .into(),
                        NestedField::optional(2, "day", Type::Primitive(PrimitiveType::Date))
                            .into(),
                    ])
                    .build()
                    .unwrap(),
            )
            .partition_spec(UnboundPartitionSpec::builder().build())
            .build()
    }

    /// Committed through a catalog: the new spec is the default, the
    /// unpartitioned spec the table was created with stays in its specs, and a
    /// second apply made from the same stale table fails its requirement.
    #[tokio::test]
    async fn test_add_default_partition_spec_commits_and_keeps_the_old_spec() {
        let catalog = new_memory_catalog().await;
        let ns = NamespaceIdent::new("ns".to_string());
        catalog
            .create_namespace(&ns, Default::default())
            .await
            .unwrap();
        let table = catalog
            .create_table(&ns, unpartitioned_creation("t"))
            .await
            .unwrap();
        let old_default = table.metadata().default_partition_spec_id();
        assert!(table.metadata().default_partition_spec().is_unpartitioned());

        let tx = Transaction::new(&table);
        let tx = tx
            .add_default_partition_spec()
            .add_field("day", "day_month", Transform::Month)
            .apply(tx)
            .unwrap();
        let committed = tx.commit(&catalog).await.unwrap();
        let md = committed.metadata();
        assert_ne!(md.default_partition_spec_id(), old_default);
        let spec = md.default_partition_spec();
        assert_eq!(spec.fields().len(), 1);
        assert_eq!(spec.fields()[0].name, "day_month");
        assert_eq!(spec.fields()[0].transform, Transform::Month);
        assert!(md.partition_spec_by_id(old_default).is_some());

        let reloaded = catalog
            .load_table(&TableIdent::new(ns.clone(), "t".to_string()))
            .await
            .unwrap();
        assert_eq!(
            reloaded.metadata().default_partition_spec_id(),
            md.default_partition_spec_id()
        );

        // A second apply made from the table as it was before the first: its
        // DefaultSpecIdMatch requirement no longer holds.
        let stale = Arc::new(
            AddDefaultPartitionSpecAction::new().add_field("day", "day_day", Transform::Day),
        );
        let mut c = stale.commit(&table).await.unwrap();
        let reqs = c.take_requirements();
        assert!(reqs.iter().any(|r| r.check(Some(md)).is_err()));
    }

    fn data_file(path: &str, spec_id: i32, partition: Struct) -> crate::spec::DataFile {
        DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(path.to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(spec_id)
            .partition(partition)
            .build()
            .unwrap()
    }

    /// A file written under the table's EARLIER spec (staged before the default
    /// changed) and a file under the new default spec land in ONE append, each
    /// in a manifest of its own spec; a file naming a spec the table does not
    /// carry is refused.
    #[tokio::test]
    async fn test_append_after_a_spec_change_writes_one_manifest_per_spec() {
        let catalog = new_memory_catalog().await;
        let ns = NamespaceIdent::new("ns".to_string());
        catalog
            .create_namespace(&ns, Default::default())
            .await
            .unwrap();
        let table = catalog
            .create_table(&ns, unpartitioned_creation("t2"))
            .await
            .unwrap();
        let old_spec = table.metadata().default_partition_spec_id();
        let tx = Transaction::new(&table);
        let tx = tx
            .add_default_partition_spec()
            .add_field("day", "day_month", Transform::Month)
            .apply(tx)
            .unwrap();
        let table = tx.commit(&catalog).await.unwrap();
        let new_spec = table.metadata().default_partition_spec_id();
        assert_ne!(old_spec, new_spec);

        let before = data_file("mem://before.parquet", old_spec, Struct::empty());
        let after = data_file(
            "mem://day_month=2026-02/after.parquet",
            new_spec,
            Struct::from_iter([Some(Literal::int(673))]),
        );
        let tx = Transaction::new(&table);
        let tx = tx
            .fast_append()
            .add_data_files(vec![before, after])
            .apply(tx)
            .unwrap();
        let table = tx.commit(&catalog).await.unwrap();
        let snapshot = table.metadata().current_snapshot().unwrap().clone();
        let list = table.manifest_list_reader(&snapshot).load().await.unwrap();
        let mut specs: Vec<i32> = list
            .entries()
            .iter()
            .filter(|m| m.content == ManifestContentType::Data)
            .map(|m| m.partition_spec_id)
            .collect();
        specs.sort();
        let mut want = vec![old_spec, new_spec];
        want.sort();
        assert_eq!(specs, want);
        assert_eq!(
            snapshot
                .summary()
                .additional_properties
                .get("added-data-files")
                .map(String::as_str),
            Some("2")
        );

        // A spec id the table does not carry is refused before any commit.
        let tx = Transaction::new(&table);
        let tx = tx
            .fast_append()
            .add_data_files(vec![data_file("mem://x.parquet", 99, Struct::empty())])
            .apply(tx)
            .unwrap();
        assert!(tx.commit(&catalog).await.is_err());
    }
}
