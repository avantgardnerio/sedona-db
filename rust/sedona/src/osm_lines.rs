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
//!
//! [`WayLinesExec::nodes`] builds the same ways as raw OSM instead: the input
//! keeps the node ids, `(way, pos, node, lon, lat)`, and each way comes out as
//! `(way, refs, lons, lats)`, lists in node order, for consumers that need the
//! node ids (a road graph finds intersections by shared nodes).
use std::fmt::{self, Formatter};
use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, Float64Builder, Int64Builder, ListBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch};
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

/// The way id is the first input column in both modes.
const WAY: usize = 0;

/// WKB: little-endian byte order marker, then the LineString type code.
const WKB_LITTLE_ENDIAN: u8 = 1;
const WKB_LINESTRING: u32 = 2;

/// What each way comes out as.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Output {
    /// `(way, geometry)`, a WKB LineString; input `(way, pos, lon, lat)`.
    Line,
    /// `(way, refs, lons, lats)`; input `(way, pos, node, lon, lat)`.
    Nodes,
}

impl Output {
    /// The input's lon and lat columns.
    fn lon_lat(self) -> (usize, usize) {
        match self {
            Output::Line => (2, 3),
            Output::Nodes => (3, 4),
        }
    }
}

#[derive(Debug)]
pub struct WayLinesExec {
    input: Arc<dyn ExecutionPlan>,
    output: Output,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl WayLinesExec {
    /// `input` must be `(way, pos, lon, lat)`, sorted by `(way, pos)` in each
    /// partition.
    pub fn try_new(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        Self::with_output(input, Output::Line)
    }

    /// `input` must be `(way, pos, node, lon, lat)`, sorted by `(way, pos)` in
    /// each partition.
    pub fn nodes(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        Self::with_output(input, Output::Nodes)
    }

    fn with_output(input: Arc<dyn ExecutionPlan>, output: Output) -> Result<Self> {
        let fields = input.schema().fields().clone();
        let types: Vec<_> = fields.iter().map(|f| f.data_type().clone()).collect();
        let (int, float) = (DataType::Int64, DataType::Float64);
        let expected = match output {
            Output::Line => vec![int.clone(), int, float.clone(), float],
            Output::Nodes => vec![int.clone(), int.clone(), int, float.clone(), float],
        };
        if types != expected {
            return internal_err!("WayLinesExec ({output:?}) expects {expected:?}, got {types:?}");
        }
        let list = |item| DataType::List(Arc::new(Field::new_list_field(item, true)));
        let schema = Arc::new(Schema::new(match output {
            Output::Line => vec![
                Field::new("way", DataType::Int64, false),
                WKB_GEOMETRY.to_storage_field("geometry", false)?,
            ],
            Output::Nodes => vec![
                Field::new("way", DataType::Int64, false),
                Field::new("refs", list(DataType::Int64), false),
                Field::new("lons", list(DataType::Float64), false),
                Field::new("lats", list(DataType::Float64), false),
            ],
        }));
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
            output,
            schema,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for WayLinesExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "WayLinesExec: {:?}", self.output)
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
        Ok(Arc::new(WayLinesExec::with_output(
            input.clone(),
            self.output,
        )?))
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
        let lines = Lines::new(self.schema.clone(), self.output);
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
    output: Output,
    /// The way whose points `coords` holds, if any.
    way: Option<i64>,
    /// That way's coordinates so far, x then y.
    coords: Vec<f64>,
    /// That way's node ids so far (`Output::Nodes` only).
    nodes: Vec<i64>,
    ways: Vec<i64>,
    geometries: BinaryBuilder,
    refs: ListBuilder<Int64Builder>,
    lons: ListBuilder<Float64Builder>,
    lats: ListBuilder<Float64Builder>,
}

impl Lines {
    fn new(schema: SchemaRef, output: Output) -> Self {
        Self {
            schema,
            output,
            way: None,
            coords: Vec::new(),
            nodes: Vec::new(),
            ways: Vec::new(),
            geometries: BinaryBuilder::new(),
            refs: ListBuilder::new(Int64Builder::new()),
            lons: ListBuilder::new(Float64Builder::new()),
            lats: ListBuilder::new(Float64Builder::new()),
        }
    }

    /// Adds a batch's points, returning the ways it completed.
    fn push(&mut self, batch: &RecordBatch) -> Result<RecordBatch> {
        let (lon, lat) = self.output.lon_lat();
        let ways = batch.column(WAY).as_primitive::<Int64Type>().values();
        let lons = batch.column(lon).as_primitive::<Float64Type>().values();
        let lats = batch.column(lat).as_primitive::<Float64Type>().values();
        let nodes = (self.output == Output::Nodes)
            .then(|| batch.column(2).as_primitive::<Int64Type>().values());
        for (row, ((&way, &lon), &lat)) in ways.iter().zip(lons.iter()).zip(lats.iter()).enumerate()
        {
            if self.way != Some(way) {
                self.end_way();
                self.way = Some(way);
            }
            self.coords.push(lon);
            self.coords.push(lat);
            if let Some(nodes) = nodes {
                self.nodes.push(nodes[row]);
            }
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
        self.ways.push(way);
        match self.output {
            Output::Line => {
                let points = (self.coords.len() / 2) as u32;
                let mut wkb = Vec::with_capacity(9 + self.coords.len() * 8);
                wkb.push(WKB_LITTLE_ENDIAN);
                wkb.extend_from_slice(&WKB_LINESTRING.to_le_bytes());
                wkb.extend_from_slice(&points.to_le_bytes());
                for value in &self.coords {
                    wkb.extend_from_slice(&value.to_le_bytes());
                }
                self.geometries.append_value(&wkb);
            }
            Output::Nodes => {
                self.refs.values().append_slice(&self.nodes);
                self.refs.append(true);
                for xy in self.coords.as_chunks::<2>().0 {
                    self.lons.values().append_value(xy[0]);
                    self.lats.values().append_value(xy[1]);
                }
                self.lons.append(true);
                self.lats.append(true);
                self.nodes.clear();
            }
        }
        self.coords.clear();
    }

    fn take(&mut self) -> Result<RecordBatch> {
        let ways = Arc::new(Int64Array::from(std::mem::take(&mut self.ways)));
        let columns: Vec<ArrayRef> = match self.output {
            Output::Line => vec![ways, Arc::new(self.geometries.finish())],
            Output::Nodes => vec![
                ways,
                Arc::new(self.refs.finish()),
                Arc::new(self.lons.finish()),
                Arc::new(self.lats.finish()),
            ],
        };
        Ok(RecordBatch::try_new(self.schema.clone(), columns)?)
    }
}
