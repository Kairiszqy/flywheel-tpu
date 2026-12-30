# MiniMax MSA main attention on TPU v6e

The control is commit 7c1b22a. Measurements use one TPU v6e, 64 query heads in four KV groups, BF16 head width 128, 128-token pages, top-16, a shuffled page table and queries at the end of the visible context. Latencies are warm device medians from 20 interleaved runs per variant. Input generation, compilation and warm-up occur outside the trace. The standalone main-attention call receives a page schedule generated once by the indexer. End-to-end time includes indexing, translating the selections and attention.

Useful throughput counts both QK and PV at two FLOPs per multiply-add for each visible query–key pair. Effective KV bandwidth divides the full-page K/V payload implied by the unshared schedule by elapsed kernel time. For the shared experiments this is a workload-normalized measure. Issued payload estimates and hardware traffic are separate quantities.

## Device timings

| Queries | Context | Standalone main before → after µs | Full MSA before → after µs | After KV GB/s | After TFLOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 6.82 → 5.84 | 14.97 → 14.11 | 717.8 | 11.49 |
| 1 | 32,768 | 6.96 → 5.91 | 20.56 → 19.52 | 709.6 | 11.35 |
| 1 | 131,072 | 7.09 → 6.07 | 40.47 → 39.46 | 690.9 | 11.05 |
| 32 | 4,096 | 163.53 → 33.95 | 304.92 → 57.57 | 3,952.8 | 62.77 |
| 32 | 32,768 | 164.13 → 154.54 | 330.18 → 169.63 | 868.5 | 13.79 |
| 32 | 131,072 | 163.43 → 154.42 | 209.91 → 192.01 | 869.2 | 13.80 |
| 128 | 4,096 | 861.24 → 115.28 | 1,190.44 → 174.04 | 4,656.9 | 72.20 |
| 128 | 32,768 | 651.48 → 612.60 | 1,172.20 → 639.92 | 876.4 | 13.59 |
| 128 | 131,072 | 648.39 → 612.21 | 775.24 → 689.27 | 876.9 | 13.60 |
| 256 | 4,096 | 1,719.73 → 230.54 | 2,371.17 → 337.18 | 4,657.5 | 72.21 |
| 256 | 32,768 | 1,300.74 → 1,223.14 | 2,333.47 → 1,268.90 | 877.9 | 13.61 |
| 256 | 131,072 | 1,295.58 → 1,222.85 | 1,527.20 → 1,355.20 | 878.1 | 13.61 |
| 512 | 4,096 | 4,374.85 → 459.24 | 4,734.22 → 659.74 | 4,676.1 | 72.50 |
| 512 | 32,768 | 2,601.72 → 2,444.88 | 2,882.75 → 2,527.00 | 878.4 | 13.62 |
| 512 | 131,072 | 2,592.61 → 2,443.91 | 3,033.47 → 2,686.19 | 878.7 | 13.62 |

Effective KV GB/s in the 4K prefill rows uses the unshared workload's payload as the numerator. The resident kernel reads a smaller payload, quantified below.

At 512 queries and 128K context the original standalone page translation cost 206 µs, including a 201 µs gather. The vector lookup divides the table into 128-entry segments and uses an XLU gather for each segment. Its standalone cost was about 10 µs, and the vector lookup custom call took about 3 µs inside the forward. IDs and causal lengths match the previous translation exactly. The vector pass consumes the indexer's original selections. An HBM constraint keeps XLA from staging a whole KV cache in VMEM. At 512 queries and 32K, removing that copy brought integrated attention from 3.44 ms in the routing-only variant to 2.44 ms in the combined implementation.

## DMA and tile size experiments

The v6e MiniMax configuration uses up to 64 work items per program and four K/V buffer pairs. At the start of each step up to three future tiles can be in flight. The prologue handles short programs, and each pair of semaphores is drained before its slot is reused. For decode the four work items correspond to the four KV groups.

The sweep below gives main-attention latency in µs at 512 queries and 128K, with the original one-tile lookahead.

| Pages per tile | 4 work | 8 work | 16 work | 32 work | 64 work |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 9,681 | 9,518 | 9,441 | 9,402 | 9,385 |
| 4 | 5,732 | 5,542 | 5,450 | 5,403 | 5,377 |
| 8 | 3,933 | 3,697 | 3,582 | 3,524 | 3,498 |
| 16 | 2,959 | 2,697 | 2,573 | 2,507 | 2,478 |

The two-, four- and eight-page tiles split each query's attention into more online-softmax updates and added DMA wait boundaries. The separate single-tile softmax experiment removed alpha and output rescaling while keeping the original waits. It shaved less than 0.2% in the primary prefill comparison, so the shared online-softmax implementation remains in use.

| Independent experiment | Main attention at 1 query µs | Main attention at 512 queries µs |
| --- | ---: | ---: |
| Original 16-page, 16-work geometry | 6.8 | 2,571 |
| Delay the V wait until before PV | 8.2 | 3,370 |
| Issue all K DMAs before V and wait for V at PV | 8.5 | 3,614 |
| Standalone single-tile softmax, with original waits | 6.8 | 2,570 |
| 64 work items, one tile ahead | 6.9 | 2,478 |
| 64 work items, two tiles ahead | 6.2 | 2,509 |
| 64 work items, three tiles ahead | 6.0 | 2,442 |
| 64 work items, four tiles ahead | 5.9 | 2,492 |
| Packed K/V, one transfer per slot | 6.6 | 2,397 |
| Packed K/V, group-major work order | 6.5 | 2,393 |

The packed-cache test supplies an already packed cache, outside the timed call. It saves one copy issue per selected page but changes the persistent cache format. Reordering alone added little to the packed result. In the previous 128-query geometry fixtures, consecutive physical IDs occurred in 0.09% of neighboring slots at 128K and 0.27% at 32K. Sorting within each query would raise these to 1.72% and 6.34%. The low coverage did not warrant a sorting pass and coalescing branch on this workload.

## XProf

The primary capture registers LLO debug info with instruction instrumentation disabled. Occupancies describe static instruction slots. The spills and fills count compiled vector bundles. The prefetch prologue is part of these counts, so the percentage of slots changes even when the per-tile arithmetic is identical.

| 512 queries, 128K context | Scoped VMEM MiB | MXU / VPU / XLU slots | Spill / fill bundles | DMA instructions |
| --- | ---: | ---: | ---: | ---: |
| Original | 2.61 | 2.0% / 23.1% / 17.4% | 279 / 290 | 70 |
| Wait for V at PV | 2.72 | 1.7% / 18.8% / 14.3% | 236 / 236 | 70 |
| Issue K first and wait for V at PV | 2.72 | 1.5% / 17.1% / 12.9% | 236 / 236 | 70 |
| 64 work items, one tile ahead | 2.98 | 2.0% / 23.1% / 17.4% | 279 / 290 | 70 |
| 64 work items, three tiles ahead | 4.98 | 1.3% / 15.1% / 11.3% | 279 / 290 | 134 |
| Packed K/V | 2.60 | 2.7% / 31.4% / 23.6% | 277 / 289 | 37 |

In the decode LLO, both baseline KV waits occur before the first QK matmul instructions. The delayed-V schedule puts the second wait after the QK instructions and before PV. This establishes that the compiler moved the wait, while the measured decode and prefill latencies show that the new schedule lengthened the critical path. The three-tile variant emits all four groups' KV transfers before the first compute wait in the decode program. The instruction timeline interpolates timestamps, so overlap and per-engine stall durations could not be measured from it. [XProf custom-call profiling](https://openxla.org/xprof/custom_call_profiling)

Scoped VMEM for single-query attention grew from 2.51 to 4.51 MiB. The compiled attention body still has 279 spill and 290 fill bundles. The page translation kernel has 8.8% XLU slots, 7.0% VPU slots and no scheduled spills or fills in the primary capture.

## Resident KV for 4K prefill

For the 32-page MiniMax cache, each program reads one group's K/V once and reuses it across up to four tiles of 16 queries. It builds per-query length masks by physical page and uses 256 query rows per matrix multiply. FP32 softmax statistics remain per head and query. It zeros values outside every query's visible prefix before PV, including unwritten cache slots. The dispatch uses the paged path when a query selects the same physical page more than once. This preserves the multiplicity of aliased logical pages.

At 512 queries the resident kernel takes 459 µs, or 5.32× faster than the tuned unshared kernel at 2.44 ms. It issues about 64 MiB of K/V instead of 2 GiB, corresponding to about 146 issued-payload GB/s and 4,676 effective GB/s relative to the original workload. Each query block computes over the 32-page pool and masks absent pages. It trades extra arithmetic for fewer HBM reads, larger matrix tiles and fewer DMA starts.

| 512 queries, 4K context | Scoped VMEM MiB | MXU / VPU / XLU slots | Spill / fill bundles | Static DMA instructions |
| --- | ---: | ---: | ---: | ---: |
| Resident KV | 10.25 | 38.3% / 68.2% / 43.3% | 4,723 / 6,006 | 4 |

## Reuse across adjacent queries

Reuse is total selected page references divided by unique physical pages counted separately per query block and KV group. These fixtures contain synthetic projected inputs at MiniMax geometry and actual indexer selections. No production model trace was available.

| Query block | 32K fixture | 128K fixture | Fresh 128K indexer | Synthetic 8 common pages | Synthetic 12 common pages | Synthetic 15 common pages |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.06 | 1.04 | 1.04 | 1.39 | 1.68 | 2.00 |
| 4 | 1.14 | 1.07 | 1.07 | 1.74 | 2.56 | 4.00 |
| 8 | 1.29 | 1.11 | 1.11 | 2.01 | 3.48 | 8.00 |
| 16 | 1.62 | 1.18 | 1.19 | 2.22 | 4.27 | 16.00 |
| 32 | 2.36 | 1.33 | 1.33 | 2.45 | 4.90 | 32.00 |

The shared experiment constructs a union of physical pages with occurrence numbers for duplicate physical IDs. Each query supplies its own per-occurrence causal length. An absent page has length zero. Q is stacked into a wider tile while the per-query softmax state stays separate. Results match the unshared implementation within BF16 attention tolerance.

| 128 queries, 128K | Query block | Reuse | Shared kernel µs | Effective KV GB/s | Useful TFLOP/s | Scoped VMEM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unshared control | 1 | 1.00 | 621.2 | 864 | 13.40 | 2.98 |
| Fresh indexer | 2 | 1.04 | 664.2 | 808 | 12.53 | 6.02 |
| Synthetic 8 common | 8 | 2.01 | 648.2 | 828 | 12.84 | 4.85 |
| Synthetic 12 common | 4 | 2.56 | 371.6 | 1,445 | 22.40 | 6.95 |
| Synthetic 15 common | 8 | 8.00 | 135.0 | 3,976 | 61.64 | 4.41 |

The table uses precomputed unions sized to the workload. At 8.00× reuse, the implied issued KV payload was 64 MiB, corresponding to about 497 GB/s at 135 µs. The generic on-device planner plus shared kernel took 459.9 µs versus 625.0 µs for the same 15-common-page workload, with space for the full possible union. With 12 common pages the generic planner and kernel lost to the control. On the 512-query, 4K indexer schedule, the eight-query shared prototype including the planner took 1.97 ms. The resident 32-page implementation reached 0.48 ms at the same shape including its dispatch and mask setup. General unions remain experimental at larger contexts. Mask construction, spill traffic and the choice of block size are useful profiling targets on highly correlated routes.

## Remaining bottlenecks

At 512 queries and 128K the unshared kernel requests 2 GiB of K/V data and delivers about 879 effective GB/s. The modeled arithmetic intensity is about 16 FLOP per KV byte. At 1,638 GB/s this gives a modeled HBM roof of about 26 TFLOP/s, compared with 13.62 useful TFLOP/s measured. Small query blocks in the 128K selections showed limited sharing. Measurements with model-generated routes would show whether the shared kernel's short-context speedup extends to longer prefixes. [TPU v6e specifications](https://docs.cloud.google.com/tpu/docs/v6e)

## Reproduce

Run the standalone attention benchmark with explicit capture directories.

```bash
LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true JAX_PLATFORMS=tpu \
  .venv/bin/python -m benchmarks.sparse_attention.bench_msa_attention \
  --shared-host-locks --query-tokens 1 512 --context-tokens 131072 \
  --trace-dir results/benchmark/msa-main
```

For instruction timelines, also set `--xla_xprof_enable_custom_call_tracing=true` in `LIBTPU_INIT_ARGS` and use `--samples 1`. Use an ordinary capture for latency comparisons. [XProf custom-call profiling](https://openxla.org/xprof/custom_call_profiling)
