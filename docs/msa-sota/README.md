# MiniMax Sparse Attention benchmarks on TPU v6e

With MiniMax-M3's head geometry, vLLM Ragged Paged Attention v3 adapted to
consume Flywheel's selected pages was **1.41–2.18× faster for decode** and
**6.10–6.74× faster for 128-token prefill**. Device traces attributed
**97–98% of the prefill forward latency gap** to the attention operation.
The measured comparison uses a single TPU v6e.

See the [TPU v6e roofline analysis](roofline.md) for the modeled KV bandwidth,
useful compute rates, and the shared indexer breakdown.

## Setup

- Flywheel revision [`7f48051`](https://github.com/Kairiszqy/flywheel-tpu/commit/7f480511d2f9c9aaaefcc5bd7217250f8f96daa7),
  JAX 0.11.2, and libtpu 0.0.50. RPA v3 was the repository's pinned vLLM
  TPU source at revision `4420cae3615711b3b8f66bac1c802ae3f9fa3439`.
- One request, synthetic BF16 inputs, seed 0, head dimension 128, 128-token
  pages, prepopulated caches, and shuffled physical page IDs. Each query
  chunk sat at the end of its context. The M3 cases matched its 64 query
  heads, 4 KV heads, index dimension 128, and 16 selected pages.
  [MiniMax-M3 configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json)
- Both sparse baselines used Flywheel's MSA indexer. The adapter mapped each
  query and KV head group to a one-token paged-attention request, with the
  local page at the end so it could mask the unseen tail by length. The RPA
  cache was packed before timing, and cache writes were disabled. Dense
  RPA used full causal GQA over the same context and served as a speed
  reference for the dense operation.
- Times are five-round medians of queued, warmed calls. Sparse forward
  includes scoring, top-k, and attention. Compilation, input preparation,
  and cache writes are outside the forward measurements.
- The sparse baseline outputs match Flywheel within 0.002 maximum absolute
  error across all measured output rows. The repo benchmark also checked
  outputs against independent NumPy references. All seven MSA tests passed
  on TPU.

## Forward latency

### MiniMax-M3 geometry

| Workload | Context | Flywheel MSA (µs) | RPA v3 with MSA routes (µs) | Dense RPA v3 (µs) | Sparse RPA speedup |
|---|---:|---:|---:|---:|---:|
| Decode | 32K | 132.93 | 61.00 | 62.30 | 2.18× |
| Decode | 128K | 250.06 | 177.61 | 246.69 | 1.41× |
| 128-token prefill | 32K | 6,228.61 | 1,021.52 | 616.77 | 6.10× |
| 128-token prefill | 128K | 11,860.72 | 1,759.29 | 2,392.79 | 6.74× |

[MiniMax-M3 geometry samples](data/m3-comparison.jsonl)

### Repository default geometry

These cases have 16 query heads, 4 KV heads, index dimension 32, and
8 selected pages. The JAX baseline swept 2, 4, and 8 pages per compute
block. The table uses the best measured sparse baseline per case.
[JAX Pallas paged attention](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/paged_attention/paged_attention_kernel.py)

| Workload | Context | Flywheel MSA (µs) | Fastest sparse baseline (µs) | Dense RPA v3 (µs) | Sparse baseline speedup |
|---|---:|---:|---:|---:|---:|
| Decode | 8K | 59.70 | 30.77 (RPA v3) | 37.88 | 1.94× |
| Decode | 32K | 83.34 | 47.74 (JAX Pallas) | 62.23 | 1.75× |
| 128-token prefill | 8K | 2,926.18 | 560.04 (RPA v3) | 56.56 | 5.22× |
| 128-token prefill | 32K | 3,340.02 | 802.92 (RPA v3) | 177.69 | 4.16× |

[Default geometry samples](data/default-comparison.jsonl) ·
[Original benchmark with indexer and cache writes](data/repo-defaults.jsonl)

## Where the time goes

These are per-operation timings from the original compiled forward calls,
using medians of eight TPU trace events. The standalone 32K Flywheel prefill
kernel took about 10.47 ms with a precomputed schedule and 5.61 ms inside
the normal forward call. Use the trace totals for attribution within that
forward call.

| Workload | Context | Flywheel attention (µs) | RPA attention (µs) | Flywheel forward (µs) | RPA forward (µs) |
|---|---:|---:|---:|---:|---:|
| 128-token prefill | 32K | 5,609.0 | 553.4 | 6,223.1 | 1,022.3 |
| 128-token prefill | 128K | 10,508.2 | 553.6 | 11,898.3 | 1,770.2 |
| Decode | 128K | 82.8 | 6.0 | 251.2 | 178.7 |

The page scorer took 178 vs. 174 µs at 32K prefill and 704 vs. 690 µs at
128K prefill. Top-k lowering also differed slightly between the compiled
paths. At 128K decode the shared scorer took about 157 µs on either path
and limited the full-call gain. [Trace summary](data/trace-summary.jsonl)

### How RPA v3 feeds the TPU

RPA takes a physical page table and the query and KV lengths for each
request. It queues DMAs for several noncontiguous pages into a contiguous
block in on-chip VMEM. BF16 K and V are packed together, requiring one
copy per page. Two buffers let RPA prefetch the next KV block while
computing on the current block. The kernel also pipelines query input and
output transfers. Compute tiles can be smaller than DMA blocks. Each
compute tile runs a score matmul, updates the online softmax, and runs a
value matmul. [RPA v3 paper and pipeline](https://arxiv.org/html/2604.15464v1#S3.SS3)

For this benchmark, the adapted RPA uses one 2,048-token compute tile
for the 16 selected pages. Flywheel's prefill grid runs one program per
query and KV group, starts separate K and V copies for one page, and runs
both matmuls and the online-softmax update before issuing the next page's
copies. Decode uses the same page loop and merges partial softmax states
from four-page splits.
[Flywheel page loop](../../flywheel_tpu/sparse_attention/msa/kernels/attention.py#L48) ·
[Decode split and merge](../../flywheel_tpu/sparse_attention/msa/kernels/decode.py#L59)

### Tile-size and prefetch experiments

RPA prefill at 32K, with precomputed routes and a fixed 128-token cache page
size. The first three rows hold DMA tile size fixed and change how many
pages each softmax update processes.

| Pages per DMA tile | Pages per compute tile | Attention (ms) |
|---:|---:|---:|
| 16 | 16 | 0.564 |
| 16 | 4 | 0.903 |
| 16 | 1 | 3.125 |
| 4 | 4 | 1.366 |
| 1 | 1 | 4.312 |

[Stage and RPA tiling samples](data/investigation.jsonl)

The standalone Flywheel prototype kept separate BF16 K and V arrays, the
query/group grid, selected pages, causal mask, and FP32 softmax state. It
assumed all selected pages existed. One-page prefetch alone saved about
46%. Grouping all 16 pages per tile combines bulk DMA synchronization and
larger compute tiles. All prototype rows matched the standalone native
output within 0.001 maximum absolute error.

| Variant | Next-tile prefetch | Attention (ms) |
|---|---|---:|
| Production kernel in standalone JIT | Off | 10.478 |
| Prototype, 1 page per tile | Off | 10.421 |
| Prototype, 1 page per tile | On | 5.673 |
| Prototype, 4 pages per tile | Off | 3.171 |
| Prototype, 4 pages per tile | On | 2.002 |
| Prototype, 16 pages per tile | Off | 1.382 |

[Flywheel prototype samples](data/prefill-ablation.jsonl)

## Official MiniMax CUDA baseline

MiniMax's own MSA release is the external implementation to compare
against. Its official benchmark uses full-sequence prefill, eight-query
sparse decode, and shared early-page routes. A matched run would feed the
release the same BF16 Q/K/V, page table, and selected pages from the four
M3 workloads above, with logical page IDs sorted for its API. Measure
from the selected pages through attention, including prefill schedule
construction, and compare against the route-free TPU timings. The
CUDA run is pending an NVIDIA SM100 host, so the tables report TPU
measurements.
[MiniMax release](https://github.com/MiniMax-AI/MSA/tree/3418b9cf6811c501b75efb6a399c42713d65a8f8) ·
[Official benchmark source](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/benchmarks/bench_sparse_attention_ops.py)
