# Fused scoring and top-k on TPU v6e

The opt-in `global-overlap` variant keeps one full slab of FP32 page scores in VMEM per query tile. It scores all earlier key tiles normally, including asynchronous key prefetch. On the final key tile, each step scores the next 128 query rows and selects the completed stripe. Every query sees one exact global top-16 selection. The `global-serial` control uses the same query stripes and arithmetic, with separate scoring and selection loops for the final tile.

Mosaic exposes zero explicit MXU accumulators on the tested TPU v6e. Its compiler also rejects combining low-level FIFO instructions and high-level matrix multiplications in one Pallas program. This experiment uses ordinary matrix multiplies and exposes independent selector work to the compiler in the final-tile loop.

A separate all-FIFO prototype issued MXU work, ran top-k on the finished stripe, and then popped the new scores. Its ordered page IDs matched the reference. At 512 queries it took 92.6 µs at 32K and 353.7 µs at 128K. Doubling the key rows per issue made it slightly slower, and the compiler rejected the 512-row fragment because it filled the result FIFO. The benchmark mode uses the compiler-scheduled path.

| Query tokens | Context | Separate µs | Fused serial µs | Fused interleaved µs | Interleaved TFLOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32,768 | 13.20 | 13.08 | 13.11 | 81.9 |
| 32 | 131,072 | 34.94 | 34.97 | 35.12 | 122.3 |
| 128 | 32,768 | 22.05 | 23.15 | 21.27 | 201.5 |
| 128 | 131,072 | 71.28 | 74.06 | 72.71 | 236.2 |
| 512 | 32,768 | 60.79 | 65.40 | 55.99 | 304.4 |
| 512 | 131,072 | 219.53 | 230.96 | 224.98 | 304.9 |
| 1,024 | 32,768 | 114.82 | 123.94 | 104.89 | 322.5 |
| 1,024 | 131,072 | 433.93 | 455.56 | 443.77 | 308.5 |

The control is the current separate scorer and unrolled selector. Times are medians over 20 interleaved warm device runs. The timed shapes use batch 1, four query groups, BF16 projections, top-16, and shuffled physical page tables. The scores stay in VMEM. At 512 queries and 32K context the fused call has 12.64 MiB scoped VMEM, which includes the 2 MiB score slab. At 128K it has 19.39 MiB scoped VMEM, including the 8 MiB score slab. The earlier separate prefill path allocates that slab in VMEM between the two calls.

XProf attributed VPU instruction spans to the top-k reduction by LLO source location. The modeled instruction timelines showed zero overlap between those spans and MXU instructions for both high-level fused schedules and the all-FIFO prototype at 512 queries and 32K. The interleaved 128K profile also showed zero overlap. Instrumentation changes latency, so the table uses separate uninstrumented measurements. The shorter 32K latency establishes a scheduling benefit but leaves the source of that benefit unresolved. [XProf custom-call profiling](https://openxla.org/xprof/custom_call_profiling)

At 512 queries and 32K, static MXU and VPU instruction-slot occupancy was 73.1% and 33.5% for the interleaved call, compared with 72.7% and 31.3% for the fused serial control. The compiled bodies contain 4,297 and 2,767 scheduled vector spill bundles, respectively. These counts describe the compiler schedule, including separate loop and branch bodies.

The full ordered page IDs matched the separate kernels on both the ordinary inputs and a second set with invalid physical pages, holes and padded positions for every timed shape. Sampled queries matched the independent NumPy reference. The benchmark retains the production selector as its default.

```bash
JAX_PLATFORMS=tpu .venv/bin/python \
  -m benchmarks.sparse_attention.bench_msa_indexer \
  --shared-host-locks --implementation global-overlap \
  --query-tokens 128 512 1024 --context-tokens 32768 131072
```

Use `global-serial` as the fused scheduling control. Add `--trace-dir` with a directory and set `LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true` to capture Kernel Viewer data. For a separate short instruction trace, add `--xla_xprof_enable_custom_call_tracing=true` to the flags and set `--trace-iters 1`.
