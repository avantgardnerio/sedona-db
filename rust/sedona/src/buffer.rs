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

//! `BufferExec` in dam mode, ported from Ballista's `BufferExec`
//! (`BufferMode::Dam`): holds its input's batches while its reservation can
//! grow against the session's memory pool, and when the pool refuses (pressure
//! from anywhere in the query) breaks: the held batches drain in order and the
//! rest of the input passes through. It never spills to disk.
//!
//! Between a sketch tap ([`crate::range_sketch::KeySketchExec`]) and a router
//! that takes its cuts from the sketch
//! ([`crate::unordered_range_repartition::UnorderedRangeRepartitionExec`]), it
//! makes the sketch see as much of the input as memory holds before the first
//! row is routed, so the pool, not a byte count in code, decides how big a
//! sample is enough.
use std::collections::VecDeque;
use std::fmt::{self, Formatter};
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, DataFusionError, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PhysicalExpr, PlanProperties,
    SendableRecordBatchStream,
};
use futures::{Stream, StreamExt, TryStreamExt};

#[derive(Debug)]
pub struct BufferExec {
    input: Arc<dyn ExecutionPlan>,
}

impl BufferExec {
    pub fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        Self { input }
    }
}

impl DisplayAs for BufferExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "BufferExec: mode=Dam")
    }
}

impl ExecutionPlan for BufferExec {
    fn name(&self) -> &str {
        "BufferExec"
    }

    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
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

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("BufferExec expects exactly one child");
        };
        Ok(Arc::new(BufferExec::new(input.clone())))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, ctx.clone())?;
        // Spillable to the pool: its way of giving memory back is to break and
        // drain. In a fair pool, that holds it to a fair share beside the sorts
        // it feeds, instead of taking all the pool and starving them.
        let reservation = MemoryConsumer::new(format!("BufferExec::Dam[{partition}]"))
            .with_can_spill(true)
            .register(&ctx.runtime_env().memory_pool);
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            dam(input, reservation),
        )))
    }
}

fn dam(
    mut input: SendableRecordBatchStream,
    reservation: MemoryReservation,
) -> impl Stream<Item = Result<RecordBatch>> + Send {
    futures::stream::once(async move {
        let mut held: VecDeque<(usize, RecordBatch)> = VecDeque::new();
        let mut broken = false;
        while let Some(batch) = input.next().await {
            let batch = batch?;
            let size = batch.get_array_memory_size();
            if reservation.try_grow(size).is_ok() {
                held.push_back((size, batch));
            } else {
                held.push_back((0, batch));
                broken = true;
                break;
            }
        }
        let drained = futures::stream::unfold((held, reservation), |(mut held, r)| async move {
            let (size, batch) = held.pop_front()?;
            r.shrink(size);
            Some((Ok::<_, DataFusionError>(batch), (held, r)))
        });
        let out: futures::stream::BoxStream<'static, Result<RecordBatch>> = if broken {
            drained.chain(input).boxed()
        } else {
            drained.boxed()
        };
        Ok::<_, DataFusionError>(out)
    })
    .try_flatten()
}
