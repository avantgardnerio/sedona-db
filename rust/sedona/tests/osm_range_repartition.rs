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
use arrow_schema::SortOptions;
use datafusion::common::{JoinType, NullEquality, ScalarValue};
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_expr::expressions::col;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::joins::SortMergeJoinExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{
    displayable, execute_stream_partitioned, ExecutionPlan, ExecutionPlanProperties,
};
use futures::StreamExt;
use sedona::context::SedonaContext;
use sedona::osm_cells::{
    raw_node_cells_plan, raw_way_cells_plan, raw_way_cells_plan_dense, way_cells_plan, write_cells,
    written,
};
use sedona::osm_lines::WayLinesExec;
use sedona::osm_provider::{node_partition_cuts, scan_progress, way_partition_cuts};
use sedona::range_repartition::OrderedRangeRepartitionExec;

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs SEDONA_OSM_PBF pointing at a .osm.pbf file"]
async fn refs_range_partitioned_by_node() {
    let path = std::env::var("SEDONA_OSM_PBF").expect("SEDONA_OSM_PBF");
    let start = Instant::now();
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let (ranged, cuts) = refs_by_node(&ctx, &path).await;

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

/// Joins partition `i` of the routed refs to partition `i` of the node scan,
/// which holds the same node id range, both sorted by node id: a streaming
/// merge join per partition, no hash table. Every ref has to find its node.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs SEDONA_OSM_PBF pointing at a .osm.pbf file"]
async fn refs_merge_joined_to_nodes() {
    let path = std::env::var("SEDONA_OSM_PBF").expect("SEDONA_OSM_PBF");
    let start = Instant::now();
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let joined = refs_joined_to_nodes(&ctx, &path).await;

    let streams = execute_stream_partitioned(joined, ctx.ctx.task_ctx()).unwrap();
    let counts = streams.into_iter().map(|mut stream| {
        tokio::spawn(async move {
            let mut rows = 0;
            while let Some(batch) = stream.next().await {
                rows += batch.unwrap().num_rows();
            }
            rows
        })
    });
    let mut total = 0;
    for count in futures::future::join_all(counts).await {
        total += count.unwrap();
    }
    println!(
        "{total} refs joined to their nodes, {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// The whole pipeline: refs joined to their nodes, re-sorted by (way, pos),
/// routed into the way scan's id ranges, and built into one line per way. Every
/// way has to come out once, with all its points, in way order.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs SEDONA_OSM_PBF pointing at a .osm.pbf file"]
async fn ways_built_into_lines() {
    let path = std::env::var("SEDONA_OSM_PBF").expect("SEDONA_OSM_PBF");
    let start = Instant::now();
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let joined = refs_joined_to_nodes(&ctx, &path).await;

    // (way, pos, node, id, lon, lat) → (way, pos, lon, lat)
    let schema = joined.schema();
    let points: Arc<dyn ExecutionPlan> = Arc::new(
        ProjectionExec::try_new(
            ["way", "pos", "lon", "lat"]
                .map(|name| (col(name, &schema).unwrap(), name.to_string())),
            joined,
        )
        .unwrap(),
    );
    let schema = points.schema();
    let by_way = vec![
        PhysicalSortExpr::new_default(col("way", &schema).unwrap()),
        PhysicalSortExpr::new_default(col("pos", &schema).unwrap()),
    ];
    let sorted: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(LexOrdering::new(by_way.clone()).unwrap(), points)
            .with_preserve_partitioning(true),
    );
    let cuts = way_partition_cuts(&path).unwrap();
    let ranged = Arc::new(
        OrderedRangeRepartitionExec::try_new(
            sorted,
            by_way,
            cuts.iter()
                .map(|&id| ScalarValue::Int64(Some(id)))
                .collect(),
        )
        .unwrap(),
    );
    let lines = Arc::new(WayLinesExec::try_new(ranged).unwrap());

    let streams = execute_stream_partitioned(lines, ctx.ctx.task_ctx()).unwrap();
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
                let (mut ways, mut points, mut last) = (0usize, 0u64, i64::MIN);
                while let Some(batch) = stream.next().await {
                    let batch = batch.unwrap();
                    let ids = batch.column(0).as_primitive::<Int64Type>();
                    for id in ids.values().iter().copied() {
                        assert!(id > last, "partition {partition}: way {id} after {last}");
                        assert!((lo..hi).contains(&id), "partition {partition}: way {id}");
                        last = id;
                    }
                    for wkb in batch.column(1).as_binary::<i32>().iter().flatten() {
                        points += u32::from_le_bytes(wkb[5..9].try_into().unwrap()) as u64;
                    }
                    ways += batch.num_rows();
                }
                (ways, points)
            })
        });
    let (mut ways, mut points) = (0, 0);
    for check in futures::future::join_all(checks).await {
        let (w, p) = check.unwrap();
        ways += w;
        points += p;
    }
    println!(
        "{ways} ways built into lines with {points} points, {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// Partition `i` of the routed refs joined to partition `i` of the node scan:
/// (way, pos, node, id, lon, lat), sorted by node in each partition.
async fn refs_joined_to_nodes(ctx: &SedonaContext, path: &str) -> Arc<dyn ExecutionPlan> {
    let (refs, _cuts) = refs_by_node(ctx, path).await;
    let nodes = ctx
        .ctx
        .sql(&format!("SELECT id, lon, lat FROM sd_osm_nodes('{path}')"))
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(
        refs.output_partitioning().partition_count(),
        nodes.output_partitioning().partition_count(),
        "refs and nodes must have the same node id ranges"
    );
    let on = vec![(
        col("node", &refs.schema()).unwrap(),
        col("id", &nodes.schema()).unwrap(),
    )];
    // Built by hand: the optimizer only knows hash co-partitioning and would
    // shuffle both sides. These are range co-partitioned, which is just as good.
    Arc::new(
        SortMergeJoinExec::try_new(
            refs,
            nodes,
            on,
            None,
            JoinType::Inner,
            vec![SortOptions::default()],
            NullEquality::NullEqualsNothing,
        )
        .unwrap(),
    )
}

/// Every way ref as (way, pos, node), sorted by node within each partition and
/// routed into the node scan's id ranges.
async fn refs_by_node(ctx: &SedonaContext, path: &str) -> (Arc<dyn ExecutionPlan>, Vec<i64>) {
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
    let cuts = node_partition_cuts(path).unwrap();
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
    (ranged, cuts)
}

/// End to end: the file's ways as shapes in level-6 S2 cell files under
/// `SEDONA_OSM_OUT` (one `coarse=<token>/data_0.parquet` per cell).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs SEDONA_OSM_PBF pointing at a .osm.pbf file, and SEDONA_OSM_OUT"]
async fn ways_written_to_cell_files() {
    let path = std::env::var("SEDONA_OSM_PBF").expect("SEDONA_OSM_PBF");
    let out = std::env::var("SEDONA_OSM_OUT").expect("SEDONA_OSM_OUT");
    let start = Instant::now();
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let plan = way_cells_plan(&ctx.ctx, &path).await.unwrap();
    let (files, rows) = write_cells(plan, &ctx.ctx, &out, "data_0.parquet")
        .await
        .unwrap();
    println!(
        "{rows} rows in {files} cell files under {out}, {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// End to end, raw: every way with its node ids and coordinates, and every
/// tagged node, in level-6 S2 cell files under `SEDONA_OSM_OUT`
/// (`coarse=<token>/ways.parquet` and `nodes.parquet`), for consumers that
/// build from OSM elements. Bounded by `SEDONA_MEMORY_LIMIT_GB`, spilling to
/// `SEDONA_SPILL_DIR`, if set (see [`spilling_context`]).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs SEDONA_OSM_PBF pointing at a .osm.pbf file, and SEDONA_OSM_OUT"]
async fn raw_osm_written_to_cell_files() {
    // RUST_LOG=info shows the node array's size and the sketched cuts.
    let _ = env_logger::try_init();
    let path = std::env::var("SEDONA_OSM_PBF").expect("SEDONA_OSM_PBF");
    let out = std::env::var("SEDONA_OSM_OUT").expect("SEDONA_OSM_OUT");
    let start = Instant::now();
    let ctx = spilling_context().await;
    let _reporter = report_progress(start);
    // SEDONA_WAY_NODES=dense looks way nodes up in an array instead of sorting.
    let plan = match std::env::var("SEDONA_WAY_NODES").as_deref() {
        Ok("dense") => raw_way_cells_plan_dense(&ctx.ctx, &path).await,
        _ => raw_way_cells_plan(&ctx.ctx, &path).await,
    }
    .unwrap();
    let (files, rows) = write_cells(plan, &ctx.ctx, &out, "ways.parquet")
        .await
        .unwrap();
    println!(
        "{rows} way rows in {files} ways files, {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let plan = raw_node_cells_plan(&ctx.ctx, &path).await.unwrap();
    let (files, rows) = write_cells(plan, &ctx.ctx, &out, "nodes.parquet")
        .await
        .unwrap();
    println!(
        "{rows} tagged nodes in {files} nodes files under {out}, {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// Prints a progress line every `SEDONA_PROGRESS_SECS` (30 by default) until
/// dropped: elapsed time, each scan's share of its blobs decoded, memory, the
/// spill directory's size, and the files and rows written so far. Scans show
/// the first phase; while sorts run, spill and memory move; then rows written.
fn report_progress(start: Instant) -> tokio::task::JoinHandle<()> {
    let secs = std::env::var("SEDONA_PROGRESS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let spill = std::env::var("SEDONA_SPILL_DIR").ok();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(secs));
        tick.tick().await;
        loop {
            tick.tick().await;
            let scans: Vec<_> = scan_progress()
                .into_iter()
                .map(|(name, done, total)| {
                    format!("{name} {:.0}%", 100.0 * done as f64 / total.max(1) as f64)
                })
                .collect();
            let (files, rows) = written();
            let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            println!(
                "[{:6.0} s] rss {:.1} GB, spill {:.1} GB, written {files} files {rows} rows; {}",
                start.elapsed().as_secs_f64(),
                gb(rss_bytes()),
                gb(spill.as_deref().map(dir_size).unwrap_or(0)),
                scans.join(", ")
            );
        }
    })
}

fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|line| line.starts_with("VmRSS:"))
                .and_then(|line| line.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

fn dir_size(dir: &str) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.metadata() {
            Ok(meta) if meta.is_dir() => dir_size(&entry.path().to_string_lossy()),
            Ok(meta) => meta.len(),
            Err(_) => 0,
        })
        .sum()
}

/// A context whose sorts spill instead of holding everything in memory: with
/// `SEDONA_MEMORY_LIMIT_GB` set, a fair spill pool of that size, spilling under
/// `SEDONA_SPILL_DIR`, which a limit requires: the system temp dir, the
/// default, may be a tmpfs, where spilling only moves the memory. Spills may use
/// up to `SEDONA_SPILL_MAX_GB` of disk (1500 by default; DataFusion's own
/// default, 100 GB, stopped the planet a third into its first sort). Without
/// the limit the pool is unbounded and nothing ever spills.
async fn spilling_context() -> SedonaContext {
    let mut runtime = RuntimeEnvBuilder::new();
    if let Ok(gb) = std::env::var("SEDONA_MEMORY_LIMIT_GB") {
        let bytes = gb.parse::<usize>().expect("SEDONA_MEMORY_LIMIT_GB") << 30;
        let dir = std::env::var("SEDONA_SPILL_DIR")
            .expect("SEDONA_MEMORY_LIMIT_GB needs SEDONA_SPILL_DIR, a directory on disk");
        let spill_gb: u64 = std::env::var("SEDONA_SPILL_MAX_GB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1500);
        std::fs::create_dir_all(&dir).unwrap();
        runtime = runtime
            .with_memory_pool(Arc::new(FairSpillPool::new(bytes)))
            .with_temp_file_path(dir)
            .with_max_temp_directory_size(spill_gb << 30);
    }
    let ctx = SedonaContext::new_local_interactive_with_runtime_env(runtime.build_arc().unwrap())
        .await
        .unwrap();
    // SEDONA_SPILL_COMPRESSION: uncompressed (the default), lz4_frame or zstd.
    if let Ok(codec) = std::env::var("SEDONA_SPILL_COMPRESSION") {
        ctx.ctx
            .sql(&format!(
                "SET datafusion.execution.spill_compression = '{codec}'"
            ))
            .await
            .unwrap();
    }
    ctx
}

/// Prints the physical plans of the raw pipeline (ways, then tagged nodes)
/// without running them.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs SEDONA_OSM_PBF pointing at a .osm.pbf file"]
async fn print_raw_plans() {
    let path = std::env::var("SEDONA_OSM_PBF").expect("SEDONA_OSM_PBF");
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    for (name, plan) in [
        ("ways", raw_way_cells_plan(&ctx.ctx, &path).await.unwrap()),
        (
            "tagged nodes",
            raw_node_cells_plan(&ctx.ctx, &path).await.unwrap(),
        ),
    ] {
        println!("== {name}\n{}", displayable(plan.as_ref()).indent(true));
    }
}
