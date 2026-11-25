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

//! Range-repartitions a PBF's way refs by node id, with the node scan's own
//! partition cuts, and checks every output partition is sorted and inside its
//! range. Needs a real file, so it's ignored by default:
//!
//!   SEDONA_OSM_PBF=colorado-latest.osm.pbf cargo test -p sedona --test osm_range_repartition -- --ignored --nocapture
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{cast::AsArray, types::Int64Type};
use datafusion::common::ScalarValue;
use datafusion::physical_expr::expressions::col;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{execute_stream_partitioned, ExecutionPlan};
use futures::StreamExt;
use sedona::context::SedonaContext;
use sedona::osm_provider::node_partition_cuts;
use sedona::range_repartition::OrderedRangeRepartitionExec;

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs SEDONA_OSM_PBF pointing at a .osm.pbf file"]
async fn refs_range_partitioned_by_node() {
    let path = std::env::var("SEDONA_OSM_PBF").expect("SEDONA_OSM_PBF");
    let start = Instant::now();
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let refs = ctx
        .ctx
        .sql(&format!(
            "SELECT id AS way, unnest(range(array_length(refs))) AS pos, unnest(refs) AS node \
             FROM sd_osm_ways('{path}')"
        ))
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let schema = refs.schema();
    let by_node = vec![PhysicalSortExpr::new_default(col("node", &schema).unwrap())];
    let sorted: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(LexOrdering::new(by_node.clone()).unwrap(), refs)
            .with_preserve_partitioning(true),
    );
    let cuts = node_partition_cuts(&path).unwrap();
    let ranged = Arc::new(
        OrderedRangeRepartitionExec::try_new(
            sorted,
            by_node,
            cuts.iter()
                .map(|&id| ScalarValue::Int64(Some(id)))
                .collect(),
        )
        .unwrap(),
    );

    let streams = execute_stream_partitioned(ranged, ctx.ctx.task_ctx()).unwrap();
    let checks = streams
        .into_iter()
        .enumerate()
        .map(|(partition, mut stream)| {
            let lo = partition
                .checked_sub(1)
                .map(|p| cuts[p])
                .unwrap_or(i64::MIN);
            let hi = cuts.get(partition).copied().unwrap_or(i64::MAX);
            tokio::spawn(async move {
                let (mut rows, mut last) = (0usize, i64::MIN);
                while let Some(batch) = stream.next().await {
                    let batch = batch.unwrap();
                    let nodes = batch.column(2).as_primitive::<Int64Type>();
                    for node in nodes.values().iter().copied() {
                        assert!(
                            node >= last,
                            "partition {partition} not sorted: {node} after {last}"
                        );
                        assert!(
                            (lo..hi).contains(&node),
                            "partition {partition}: node {node} outside [{lo}, {hi})"
                        );
                        last = node;
                    }
                    rows += batch.num_rows();
                }
                (partition, lo, hi, rows)
            })
        });
    let mut total = 0;
    for check in futures::future::join_all(checks).await {
        let (partition, lo, hi, rows) = check.unwrap();
        println!("partition {partition:2}: [{lo}, {hi}) {rows} refs, sorted, in range");
        total += rows;
    }
    println!(
        "{total} refs in {} partitions, {:.1} s",
        cuts.len() + 1,
        start.elapsed().as_secs_f64()
    );
}
