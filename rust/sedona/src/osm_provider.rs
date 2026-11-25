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

//! `sd_osm_nodes('file.osm.pbf')`: the nodes of an OpenStreetMap PBF file as a table.
//!
//! A first step: one partition, reading the file blob by blob and emitting one
//! batch per blob that holds nodes, so `LIMIT 10` stops after the first one.
use std::{fmt::Debug, sync::Arc};

use arrow_array::{Float64Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::streaming::StreamingTable;
use datafusion::catalog::{TableFunctionImpl, TableProvider};
use datafusion::common::Result;
use datafusion::execution::context::TaskContext;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::prelude::Expr;
use datafusion_common::{plan_err, DataFusionError, ScalarValue};
use osmpbf::{BlobDecode, BlobReader, Element};

#[derive(Debug, Default)]
pub struct OsmNodesFunction {}

impl TableFunctionImpl for OsmNodesFunction {
    fn call(&self, exprs: &[Expr]) -> Result<Arc<dyn TableProvider>> {
        let path = match exprs {
            [Expr::Literal(scalar, _)] => match scalar.cast_to(&DataType::Utf8)? {
                ScalarValue::Utf8(Some(path)) => path,
                _ => return plan_err!("sd_osm_nodes() expected a file path"),
            },
            _ => return plan_err!("sd_osm_nodes() expected 1 literal argument, a file path"),
        };
        let nodes = Arc::new(OsmNodes {
            path,
            schema: nodes_schema(),
        });
        Ok(Arc::new(StreamingTable::try_new(
            nodes_schema(),
            vec![nodes],
        )?))
    }
}

fn nodes_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("lat", DataType::Float64, false),
        Field::new("lon", DataType::Float64, false),
    ]))
}

#[derive(Debug)]
struct OsmNodes {
    path: String,
    schema: SchemaRef,
}

impl PartitionStream for OsmNodes {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let schema = self.schema.clone();
        let batches: Box<dyn Iterator<Item = Result<RecordBatch>> + Send> =
            match BlobReader::from_path(&self.path) {
                Ok(reader) => {
                    let schema = schema.clone();
                    Box::new(reader.filter_map(move |blob| node_batch(blob, &schema).transpose()))
                }
                Err(e) => Box::new(std::iter::once(Err(external(e)))),
            };
        // Decoding blocks the task; fine for one partition and a first look.
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches),
        ))
    }
}

/// The nodes in one blob, or `None` for a header blob or a blob of ways or relations.
fn node_batch(
    blob: osmpbf::Result<osmpbf::Blob>,
    schema: &SchemaRef,
) -> Result<Option<RecordBatch>> {
    let BlobDecode::OsmData(block) = blob.map_err(external)?.decode().map_err(external)? else {
        return Ok(None);
    };
    let (mut ids, mut lats, mut lons) = (Vec::new(), Vec::new(), Vec::new());
    block.for_each_element(|element| match element {
        Element::DenseNode(node) => {
            ids.push(node.id());
            lats.push(node.lat());
            lons.push(node.lon());
        }
        Element::Node(node) => {
            ids.push(node.id());
            lats.push(node.lat());
            lons.push(node.lon());
        }
        _ => {}
    });
    if ids.is_empty() {
        return Ok(None);
    }
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Float64Array::from(lats)),
            Arc::new(Float64Array::from(lons)),
        ],
    )?;
    Ok(Some(batch))
}

fn external(e: osmpbf::Error) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}
