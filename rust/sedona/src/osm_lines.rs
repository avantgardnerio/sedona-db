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

//! `WayLinesExec`: OSM ways as line geometry, from their points.
//!
//! The input is one row per way node, `(way, pos, lon, lat)`, sorted by
//! `(way, pos)` within each partition, so each way's points are consecutive and
//! in order. The output is one row per way, `(way, geometry)`, the geometry a
//! WKB LineString written straight from the coordinates: no aggregate, no
//! per-way object, no text. A way's points may span input batches; they are
//! carried over until the way ends.
use std::fmt::{self, Formatter};
use std::sync::Arc;

use arrow_array::builder::BinaryBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalSortExpr};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PhysicalExpr,
    PlanProperties, SendableRecordBatchStream,
};
use futures::StreamExt;
use sedona_schema::datatypes::WKB_GEOMETRY;

/// Input columns, in order.
const WAY: usize = 0;
const LON: usize = 2;
const LAT: usize = 3;

/// WKB: little-endian byte order marker, then the LineString type code.
const WKB_LITTLE_ENDIAN: u8 = 1;
const WKB_LINESTRING: u32 = 2;

#[derive(Debug)]
pub struct WayLinesExec {
    input: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl WayLinesExec {
    /// `input` must be `(way, pos, lon, lat)`, sorted by `(way, pos)` in each
    /// partition.
    pub fn try_new(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let fields = input.schema().fields().clone();
        let types: Vec<_> = fields.iter().map(|f| f.data_type().clone()).collect();
        if types
            != [
                DataType::Int64,
                DataType::Int64,
                DataType::Float64,
                DataType::Float64,
            ]
        {
            return internal_err!(
                "WayLinesExec expects (way Int64, pos Int64, lon Float64, lat Float64), got {types:?}"
            );
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("way", DataType::Int64, false),
            WKB_GEOMETRY.to_storage_field("geometry", false)?,
        ]));
        let mut equivalence = EquivalenceProperties::new(schema.clone());
        equivalence.add_ordering([PhysicalSortExpr::new_default(Arc::new(Column::new(
            "way", 0,
        )))]);
        let properties = PlanProperties::new(
            equivalence,
            input.output_partitioning().clone(),
            input.pipeline_behavior(),
            input.boundedness(),
        );
        Ok(Self {
            input,
            schema,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for WayLinesExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "WayLinesExec")
    }
}

impl ExecutionPlan for WayLinesExec {
    fn name(&self) -> &str {
        "WayLinesExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("WayLinesExec expects exactly one child");
        };
        Ok(Arc::new(WayLinesExec::try_new(input.clone())?))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, ctx)?;
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let lines = Lines::new(self.schema.clone());
        // Each input batch yields the ways it completed; the last way is only
        // complete at the end of the input.
        let stream = input
            .map(Some)
            .chain(futures::stream::once(async { None }))
            .scan(lines, move |lines, batch| {
                let timer = metrics.elapsed_compute().timer();
                let out = match batch {
                    Some(Ok(batch)) => lines.push(&batch),
                    Some(Err(e)) => Err(e),
                    None => lines.finish(),
                };
                timer.done();
                if let Ok(out) = &out {
                    metrics.record_output(out.num_rows());
                }
                futures::future::ready(Some(out))
            })
            .filter(|out| futures::future::ready(!matches!(out, Ok(b) if b.num_rows() == 0)));
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

/// The way being built, and the ways finished in the current input batch.
struct Lines {
    schema: SchemaRef,
    /// The way whose points `coords` holds, if any.
    way: Option<i64>,
    /// That way's coordinates so far, x then y.
    coords: Vec<f64>,
    ways: Vec<i64>,
    geometries: BinaryBuilder,
}

impl Lines {
    fn new(schema: SchemaRef) -> Self {
        Self {
            schema,
            way: None,
            coords: Vec::new(),
            ways: Vec::new(),
            geometries: BinaryBuilder::new(),
        }
    }

    /// Adds a batch's points, returning the ways it completed.
    fn push(&mut self, batch: &RecordBatch) -> Result<RecordBatch> {
        let ways = batch.column(WAY).as_primitive::<Int64Type>().values();
        let lons = batch.column(LON).as_primitive::<Float64Type>().values();
        let lats = batch.column(LAT).as_primitive::<Float64Type>().values();
        for ((&way, &lon), &lat) in ways.iter().zip(lons.iter()).zip(lats.iter()) {
            if self.way != Some(way) {
                self.end_way();
                self.way = Some(way);
            }
            self.coords.push(lon);
            self.coords.push(lat);
        }
        self.take()
    }

    /// Completes the last way.
    fn finish(&mut self) -> Result<RecordBatch> {
        self.end_way();
        self.take()
    }

    fn end_way(&mut self) {
        let Some(way) = self.way.take() else {
            return;
        };
        let points = (self.coords.len() / 2) as u32;
        let mut wkb = Vec::with_capacity(9 + self.coords.len() * 8);
        wkb.push(WKB_LITTLE_ENDIAN);
        wkb.extend_from_slice(&WKB_LINESTRING.to_le_bytes());
        wkb.extend_from_slice(&points.to_le_bytes());
        for value in &self.coords {
            wkb.extend_from_slice(&value.to_le_bytes());
        }
        self.ways.push(way);
        self.geometries.append_value(&wkb);
        self.coords.clear();
    }

    fn take(&mut self) -> Result<RecordBatch> {
        let ways = Int64Array::from(std::mem::take(&mut self.ways));
        Ok(RecordBatch::try_new(
            self.schema.clone(),
            vec![Arc::new(ways), Arc::new(self.geometries.finish())],
        )?)
    }
}
