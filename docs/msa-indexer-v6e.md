# MiniMax-M3 indexer tuning on TPU v6e

The original tuning baseline is commit `8b90ab1`. Benchmarks use one TPU v6e, batch size 1, 4 index query groups, 128-dimensional BF16 projections, 128 tokens per page, and ordered top-16 selection. Keys use a shuffled physical page table. Times are medians over 20 warm device samples. Useful TFLOP/s counts two FLOPs per multiply-accumulate for each causal query–key pair. The routing denominator includes scoring, selection, and the indexer's data movement.

The v6e prefill path uses up to 2,048 query rows, FP32 `K @ Q.T`, and two VMEM key buffers. Each scoring output slab contains 128 consecutive logical pages.

## Unrolling page-major top-16

The selector now unrolls the 16 exact rank extractions for v6e prefill with up to 1,024 padded pages. The score order, lowest-page tie break, masking and local-page reservation are unchanged. Longer contexts, other top-k budgets and decode keep their previous loops or implementations.

The control is commit `13441ad`. Each row compares medians from 20 warm interleaved device samples per variant on the same inputs. The full ordered IDs were checked against the control on both ordinary and invalid-page inputs. Sampled queries on the latter were also checked against the NumPy reference.

| Queries | Context | Top-k µs before → after | Indexer µs before → after | New useful TFLOP/s | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32,768 | 1.03 → 0.95 | 13.23 → 13.16 | 81.6 | 1.005× |
| 32 | 131,072 | 4.08 → 3.06 | 36.11 → 35.06 | 122.5 | 1.030× |
| 128 | 32,768 | 3.80 → 2.87 | 22.89 → 22.03 | 194.6 | 1.039× |
| 128 | 131,072 | 16.35 → 10.57 | 77.00 → 71.38 | 240.6 | 1.079× |
| 512 | 32,768 | 15.18 → 11.37 | 64.53 → 60.71 | 280.8 | 1.063× |
| 512 | 131,072 | 66.13 → 42.02 | 243.33 → 219.54 | 312.4 | 1.108× |
| 1,024 | 32,768 | 30.58 → 22.91 | 122.59 → 114.90 | 294.4 | 1.067× |
| 1,024 | 131,072 | 132.77 → 84.50 | 481.85 → 433.92 | 315.5 | 1.110× |

At 512 queries and 128K context, unrolling 2, 4, 8 and 16 rounds per loop iteration took 56.8, 52.5, 49.9 and 42.0 µs for selection. Pre-sorting groups of two or four pages required extra score and ID updates and took 68.8–76.3 µs. Unrolling the streaming union selector gave 232.2 µs end to end at its best tested row size. With separate kernels, 512 rows per selector tile saved another 1.2 µs at the primary shape but nearly doubled scoped VMEM from 4.37 to 8.39 MiB. The default keeps 256 rows.

XProf Kernel Viewer reported 43.8% → 91.1% static VPU instruction-slot occupancy and 5.17 → 4.37 MiB scoped VMEM for the selector. The compiled body grew from 1,774 to 9,251 bundles. Static spill/fill bundles grew from 1,643/1,988 to 5,050/12,372, with all 16 ranks now in the body. These counts cannot be compared as runtime memory transfers. The larger program is why the optimization has a width limit.

### Interpreting the compute roof

[Google's TPU v6e specifications](https://docs.cloud.google.com/tpu/docs/v6e) list two 256 × 256 MXUs, 918 BF16 TFLOP/s and 1,638 GB/s HBM bandwidth. For the 512-query, 128K case, the useful causal dot count is 68.59 GFLOP. Reading the 32 MiB key payload once gives about 2,044 FLOP per key byte, above the chip's 560 FLOP/byte ridge. This simple model omits matrix shape, page reductions and selection.

A separate dense Pallas probe used eight contiguous key tiles of 16,384 tokens, 2,048 query rows, BF16 inputs, FP32 dot outputs and a maximum over each 128-token page. It omitted the indirect gather, masking and selection. With independent random inputs of width 128 it took 158.14 µs (434.5 dense TFLOP/s). Width 256 took 163.10 µs (842.7 dense TFLOP/s) for twice the arithmetic. The nearly equal times are consistent with underfilling a 256-wide MXU along the contraction dimension. Padding the real inputs to 256 with zero query columns took 172.47 µs versus 172.14 µs and added no useful work. Changing the reduction tree also left latency near 172 µs.

The production scorer reaches about 398 useful TFLOP/s, or 92% of the width-128 dense probe. This ratio compares two kernels and uses a slightly smaller causal FLOP count for production. It does not measure MXU utilization. The indexer also spends about 42 µs selecting pages and 5 µs in other operations. The same useful dot count divided by the complete latency measures routing efficiency.

## Previous page-major scoring and selection

For the wide v6e prefill path with a top-k budget of at most 16, the scorer reduces each page's token scores and writes the maxima as `[batch, pages, query_rows]`. The selector reduces down the page axis in tiles of up to 256 query rows and returns the selected logical page IDs in query order. The compiled HLO passes the scorer's output directly into the selector.

| Query tokens | Context tokens | Query-major indexer µs | Page-major indexer µs | Page-major scorer µs | Page-major top-k µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 32,768 | 31.2 | 22.9 | 14.9 | 3.8 |
| 128 | 131,072 | 89.4 | 76.9 | 56.4 | 16.3 |
| 512 | 32,768 | 86.3 | 64.4 | 44.2 | 15.2 |
| 512 | 131,072 | 283.5 | 243.3 | 172.1 | 66.1 |

Adding a transpose between the query-major scorer and page-major selector took 257.7 µs end to end at 512 query tokens and 128K context. The direct page-major route reached 281.9 useful TFLOP/s on that workload.

## 128-page key tiles

The 128-page key tile covers an entire output slab. It tracks validity in four 32-bit masks and waits for all the pages in the buffer on one semaphore. In the query-major scorer and selector, it cut latency from 311.9 to 283.4 µs at 512 query tokens and 128K context. At 32K context, the same workload went from 95.1 to 86.3 µs.

Capture a single indexer run and open it in XProf on the TPU host.

```bash
logdir=$(mktemp -d "$HOME/msa-p128-xprof.XXXXXX")
LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true JAX_PLATFORMS=tpu \
  .venv/bin/python -m benchmarks.sparse_attention.bench_msa_indexer \
  --shared-host-locks --query-tokens 512 --context-tokens 131072 \
  --trace-dir "$logdir"

profile=$(find "$logdir" -mindepth 1 -maxdepth 1 -type d -name 'q512-kv131072-*' -print -quit)
"$HOME/xprof-nightly-env/bin/xprof" server --logdir="$profile" --port=8793 --grpc_port=50053
```

In Kernel Viewer, select `jit_select_msa_blocks`, then look for `msa_indexer_scores` and `msa_indexer_top_k`.

## Original 32-page production benchmark

| Query tokens | Context tokens | Baseline total µs | Optimized total µs | Optimized scorer µs | Optimized scorer TFLOP/s | Optimized top-k µs | Optimized indexer TFLOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32,768 | 13.0 | 13.0 | — | — | — | 2.58 |
| 1 | 131,072 | 32.7 | 32.9 | — | — | — | 4.08 |
| 128 | 32,768 | 89.2 | 35.6 | 18.8 | 227.50 | 11.1 | 120.53 |
| 128 | 131,072 | 214.3 | 99.9 | 70.1 | 244.83 | 24.2 | 171.89 |
| 512 | 32,768 | 296.0 | 94.8 | 53.5 | 318.77 | 35.2 | 179.79 |
| 512 | 131,072 | 664.2 | 311.8 | 207.9 | 329.86 | 97.7 | 219.97 |

The 32-page implementation was 2.13× faster than the starting baseline at 512 query tokens and 128K context. With normally distributed BF16 inputs, the full MiniMax-M3 forward pass at that shape fell from 3.47 ms to 3.11 ms. Its main attention custom call took 2.58 ms in both measurements. The decode rows use the XLA contiguous scorer and selector, so the benchmark's Pallas phase columns are empty.

## Scoring geometry

All geometry measurements use the original QK slice/max/concatenate reducer with a 64-row selector tile, 512 query tokens, and a 131,072-token context. XProf reports instruction-slot occupancy from the static compiler schedule. Spills and fills count scheduled vector bundles. These metrics describe the compiled body, including loop bodies, so the raw counts do not multiply by the number of grid or loop iterations. XLA temporary memory is the compiled executable's temporary buffer estimate, separate from scoped VMEM and register spill allocations. [XProf custom-call profiling](https://openxla.org/xprof/custom_call_profiling)

| Variant | Scorer µs | Scorer TFLOP/s | Top-k µs | Total µs | Speedup | MXU / XLU slots % | Spill / fill bundles | XLA temp MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 rows × 8 pages | 1,128.2 | 60.8 | 215.9 | 1,442.1 | 0.46 | 24.0 / 54.1 | 430 / 421 | 128.00 |
| 512 rows × 16 pages | 698.9 | 98.1 | 215.9 | 949.9 | 0.70 | 30.6 / 65.0 | 1,051 / 1,041 | 0.03 |
| 512 rows × 24 pages | 603.4 | 113.7 | 215.9 | 846.9 | 0.79 | 33.3 / 69.3 | 1,663 / 1,651 | 0.00 |
| 512 rows × 32 pages | 547.1 | 125.4 | 215.9 | 784.3 | 0.85 | 34.9 / 71.9 | 2,262 / 2,254 | 0.03 |
| 1,024 rows × 8 pages | 851.4 | 80.6 | 215.9 | 1,165.8 | 0.57 | 26.9 / 60.5 | 1,824 / 1,683 | 128.03 |
| 1,024 rows × 16 pages | 542.8 | 126.4 | 215.9 | 794.2 | 0.84 | 33.9 / 72.0 | 3,452 / 3,312 | 0.06 |
| 1,024 rows × 24 pages | 482.5 | 142.1 | 215.9 | 726.8 | 0.92 | 36.9 / 76.8 | 5,083 / 4,942 | 0.06 |
| 1,024 rows × 32 pages | 446.5 | 153.6 | 215.9 | 684.2 | 0.97 | 38.6 / 79.6 | 6,713 / 6,572 | 0.06 |
| 2,048 rows × 8 pages | 682.6 | 100.5 | 215.9 | 999.4 | 0.67 | 29.1 / 65.6 | 4,439 / 4,043 | 128.03 |
| 2,048 rows × 16 pages | 461.8 | 148.5 | 215.9 | 715.0 | 0.93 | 36.1 / 76.8 | 7,984 / 7,587 | 0.06 |
| 2,048 rows × 24 pages (baseline) | 419.6 | 163.4 | 215.9 | 665.4 | 1.00 | 39.2 / 81.7 | 11,522 / 11,125 | 0.03 |
| 2,048 rows × 32 pages | 393.4 | 174.3 | 215.9 | 633.0 | 1.05 | 40.9 / 84.5 | 15,063 / 14,667 | 0.06 |

Larger query tiles increased reuse of each gathered key tile. At 2,048 query rows, increasing the page tile from 24 to 32 reduced grid iterations from 43 to 32 and saved about 26 µs of scoring time despite higher static spill counts. The 8-page variants also incurred additional layout copies and much larger compiler-reported temporary buffers.

## Score reduction, row chunks, and DMA

The chunked variants below gather each key tile once and immediately reduce scores after each 256- or 512-row dot product. The geometry is 2,048 rows by 24 pages and top-k is fixed at 64 rows.

| Variant | Scorer µs | Scorer TFLOP/s | Top-k µs | Total µs | Speedup | MXU / XLU slots % | Spill / fill bundles | XLA temp MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QK slice/max/concatenate | 419.6 | 163.4 | 215.9 | 665.4 | 1.00 | 39.2 / 81.7 | 11,522 / 11,125 | 0.03 |
| QK reshape/max | 529.9 | 129.4 | 215.9 | 775.8 | 0.86 | 30.5 / 63.4 | 16,545 / 16,163 | 0.03 |
| KQ slice/max/concatenate | 250.6 | 273.7 | 215.9 | 496.2 | 1.34 | 69.6 / 6.9 | 2,201 / 1,783 | 0.03 |
| KQ reshape/max | 250.7 | 273.5 | 215.9 | 496.4 | 1.34 | 69.5 / 6.9 | 2,199 / 1,782 | 0.03 |
| QK, 256-row compute chunks | 465.1 | 147.5 | 215.9 | 711.0 | 0.94 | 25.6 / 53.4 | 547 / 547 | 0.03 |
| QK, 512-row compute chunks | 423.6 | 161.9 | 215.9 | 669.4 | 0.99 | 33.1 / 68.9 | 1,597 / 1,597 | 0.03 |
| KQ, 256-row compute chunks | 308.5 | 222.3 | 215.9 | 554.3 | 1.20 | 34.0 / 3.4 | 7 / 7 | 0.03 |
| KQ, 512-row compute chunks | 265.7 | 258.1 | 215.9 | 511.4 | 1.30 | 49.8 / 4.9 | 88 / 88 | 0.03 |
| KQ reshape, 256-row compute chunks | 308.7 | 222.2 | 215.9 | 554.4 | 1.20 | 34.0 / 3.4 | 7 / 7 | 0.03 |
| KQ reshape, 512-row compute chunks | 265.8 | 258.1 | 215.9 | 511.5 | 1.30 | 49.8 / 4.9 | 88 / 88 | 0.03 |
| QK with paged prefetch | 382.9 | 179.1 | 215.9 | 628.7 | 1.06 | 37.4 / 77.9 | 11,521 / 11,125 | 0.03 |
| KQ with paged prefetch | 213.7 | 320.9 | 215.9 | 459.3 | 1.45 | 64.2 / 6.3 | 2,197 / 1,780 | 0.03 |

QK reshape lowering increased scheduled spill and fill bundles. KQ reduced cross-lane operations from 12,802 to 1,970 at the same geometry. Peak modeled VREG liveness was 185 in both unchunked schedules and 61 in the 512-row KQ chunk. The row chunks shrank the logical FP32 tile from 24 MiB to 3 or 6 MiB and reduced static spills, but their extra dot calls, loop work, and repeated use of operands cost more time. The 32-page scorer has a 32 MiB logical logits tile. Its physical storage is scheduled and reused by the compiler.

A gather-only diagnostic with a dummy epilogue took 119.0 µs without overlap and 83.5 µs with a second key buffer. With the full QK math restored, prefetch saved 36.7 µs. With KQ restored, it saved 36.9 µs. These comparisons measure the benefit of overlapping DMA with compute. The implementation uses explicit page-table-driven DMA because each tile requires multiple indirect copies, valid-slot tracking, and a shared completion count. [JAX TPU pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html)

## Exact top-k alternatives

These variants share the baseline scorer. The selection column sums timed selector custom calls or XLA sort operations. The end-to-end column also captures candidate gathers, score and candidate layout changes, dispatch, and selection epilogues.

| Selector | Scorer µs | Scorer TFLOP/s | Selection µs | Total µs | Speedup | Selector MXU / XLU slots % | Selector spill / fill bundles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 rows (baseline) | 419.3 | 163.6 | 215.9 | 665.1 | 1.00 | 0.0 / 7.6 | 239 / 254 |
| 32 rows | 419.7 | 163.4 | 372.1 | 821.7 | 0.81 | 0.0 / 4.6 | 12 / 12 |
| 128 rows | 419.4 | 163.5 | 135.2 | 584.4 | 1.14 | 0.0 / 11.2 | 694 / 803 |
| 256 rows | 419.9 | 163.3 | 109.1 | 558.8 | 1.19 | 0.0 / 13.1 | 1,640 / 1,874 |
| 512 rows | 420.0 | 163.3 | 98.2 | 548.1 | 1.21 | 0.0 / 13.9 | 3,597 / 4,089 |
| 1,024 rows | 419.2 | 163.6 | 98.1 | 547.2 | 1.22 | 0.0 / 13.8 | 7,290 / 8,429 |
| XLA lax.top_k | 420.1 | 163.3 | 1,614.1 | 2,067.4 | 0.32 | — / — | — / — |
| XLA hierarchical, 128-page chunks | 420.0 | 163.3 | 1,280.5 | 1,773.9 | 0.37 | — / — | — / — |
| XLA hierarchical, 256-page chunks | 420.1 | 163.3 | 492.3 | 1,021.5 | 0.65 | — / — | — / — |
| Pallas hierarchical, 128-page chunks | 419.3 | 163.6 | 350.1 | 894.2 | 0.74 | 0.0 / 41.3 (merge) | 754 / 846 (merge) |
| Pallas hierarchical, 256-page chunks | 419.9 | 163.3 | 214.9 | 731.4 | 0.91 | 0.0 / 41.3 (merge) | 754 / 846 (merge) |

Wider row tiles substantially cut selection latency. The 1,024-row tile was also useful for 512 queries and 256 pages (35.2 µs in the optimized route). The 512-row tile avoids padding when there are 512 actual rows, such as in the 128-query workloads. XLA's full-width top-k and both exact hierarchical variants were slower at 128K context. In isolation, XLA top-k took 1,607 µs on the baseline score tensor. The hierarchical variants paid for two selections and candidate materialization. Packed tuple reduction did not lower on Mosaic, and its native `argmax` lowering rejected signed int32 sort keys. The retained selector uses two reductions with the existing exact floating-point order, including signed zero, invalid scores, and lower logical page IDs for ties.

## Composed prefill variants and score layout

| Variant | Scorer µs | Scorer TFLOP/s | Top-k µs | Total µs | Speedup | MXU / XLU slots % | Spill / fill bundles | XLA temp MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline QK | 419.8 | 163.4 | 215.9 | 665.6 | 1.00 | 39.2 / 81.7 | 11,522 / 11,125 | 0.03 |
| KQ 16 pages, prefetch, wider top-k | 234.5 | 292.5 | 98.2 | 369.8 | 1.80 | 58.3 / 8.2 | 2,176 / 1,763 | 0.06 |
| KQ 24 pages, wider top-k | 250.7 | 273.5 | 98.2 | 378.6 | 1.76 | 69.5 / 6.9 | 2,199 / 1,782 | 0.03 |
| KQ 24 pages, prefetch, wider top-k | 213.7 | 320.9 | 98.1 | 341.6 | 1.95 | 64.2 / 6.3 | 2,197 / 1,780 | 0.03 |
| KQ 32 pages, wider top-k | 230.4 | 297.7 | 98.1 | 352.0 | 1.89 | 73.8 / 5.8 | 2,200 / 1,786 | 0.06 |
| KQ 32 pages, prefetch, wider top-k | 201.2 | 340.9 | 98.1 | 322.8 | 2.06 | 67.7 / 5.3 | 2,200 / 1,786 | 0.06 |
| Aligned KQ, wider top-k | 235.6 | 291.1 | 97.7 | 339.5 | 1.96 | 71.7 / 9.0 | 8,806 / 7,147 | 0.06 |
| Aligned KQ, prefetch, wider top-k | 208.1 | 329.5 | 97.7 | 312.0 | 2.13 | 65.8 / 8.2 | 8,798 / 7,143 | 0.06 |
| 512 rows, KQ 32 pages, prefetch, wider top-k | 272.3 | 251.9 | 98.1 | 391.5 | 1.70 | 42.6 / 3.3 | 176 / 169 | 0.03 |
| 1,024 rows, KQ 32 pages, prefetch, wider top-k | 225.5 | 304.1 | 98.1 | 345.3 | 1.93 | 56.3 / 4.4 | 966 / 817 | 0.06 |
| KQ 24 pages, prefetch, XLA top-k | 214.0 | 320.5 | 1,614.0 | 1,861.1 | 0.36 | 64.2 / 6.3 | 2,197 / 1,780 | 0.06 |
| KQ 32 pages, prefetch, XLA top-k | 201.3 | 340.6 | 1,614.1 | 1,883.3 | 0.35 | 67.7 / 5.3 | 2,200 / 1,786 | 0.09 |

The initial attempt to place a 24-page block directly in the output row layout failed Mosaic's tile alignment check. Grouping four 32-page subtiles into one 128-page output slab allowed the scorer to write directly to the selector's layout. Baseline `copy.4` and `copy.7`, approximately 18.1 and 5.2 µs respectively, disappeared from the optimized HLO. Summed copy times dropped from 24.3 to 0.9 µs. The original and retained scorer custom calls used 3.57 MiB and 6.55 MiB of scoped VMEM respectively in the prototype. Key double-buffering and the larger output slab use additional VMEM in exchange for less HBM layout work and overlapped transfers.

The 32-page Kernel Viewer capture reports 65.8% MXU slots and 8.2% XLU slots, versus 39.2% and 81.7% for the original scorer. It shows 8,796 spill and 7,139 fill bundles across a statically unrolled four-subtile group. The original scorer had 11,522 and 11,125 in a one-tile body. These percentages describe compiler scheduling only.

## Single-token decode

The v6e paged decode scorer runs a loop bounded by the last visible logical page. It overlaps the next 32-page gather with scoring of the current tile using two VMEM key buffers. The kernel reduces FP32 KQ logits to page maxima, reserves the local page and returns the compact scores to the existing ordered selector.

For matching cache and table sizes of up to 256 pages, this path also handles full caches. For larger matching sizes it switches to the contiguous physical scan when at least three quarters of the pages are visible. A physical page pool larger than the logical table uses the paged scan on the optimized v6e shapes.

These paired measurements use one query token, four groups, BF16 index width 128, top-16 and a shuffled physical page table. Latencies are medians from 20 warm device runs per variant. Throughput counts useful scoring FLOPs for the visible prefix and includes the entire indexer.

| Cache capacity | Visible prefix | Before µs | After µs | After TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 4,096 | 16.87 | 5.54 | 0.76 |
| 32,768 | 32,768 | 13.17 | 12.36 | 2.71 |
| 131,072 | 4,096 | 30.55 | 6.52 | 0.64 |
| 131,072 | 32,768 | 40.88 | 13.45 | 2.49 |
| 131,072 | 65,536 | 33.19 | 21.30 | 3.15 |
| 131,072 | 81,920 | 33.16 | 25.23 | 3.32 |
| 131,072 | 131,072 | 32.74 | 32.20 | 4.17 |

At full 128K context, the contiguous scoring fusion still takes about 24 µs to scan 32 MiB of keys. Explicit tiling of this scan gave no consistent improvement. At 4K visible in the same cache, the old paged kernel spent about 19 µs walking its capacity-sized grid. The new kernel executes one 32-page tile.

With a physical pool twice the size of the logical table and shuffled page IDs across that pool, the 32K full-prefix case improved from 23.34 to 12.09 µs. The 128K full-prefix case improved from 71.28 to 35.96 µs. Both cases use the paged path.

## Earlier decode experiments

| Context | Visible prefix | Variant | Scorer µs | Scorer TFLOP/s | Top-k µs | Total µs | Speedup |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 32,768 | Production dispatch | 7.5 | 4.47 | 1.5 | 13.1 | 1.00 |
| 32,768 | 32,768 | KQ contiguous branch | 8.7 | 3.87 | 1.5 | 14.3 | 0.92 |
| 32,768 | 32,768 | Paged-only | 16.5 | 2.04 | 1.5 | 23.9 | 0.55 |
| 32,768 | 4,096 | Production dispatch | 6.0 | 0.70 | 1.5 | 16.6 | 1.00 |
| 32,768 | 4,096 | KQ contiguous branch | 6.0 | 0.70 | 1.5 | 16.7 | 0.99 |
| 32,768 | 4,096 | Paged-only | 6.1 | 0.69 | 1.5 | 13.5 | 1.23 |
| 131,072 | 131,072 | Production dispatch | 24.2 | 5.55 | 2.2 | 33.2 | 1.00 |
| 131,072 | 131,072 | KQ contiguous branch | 24.6 | 5.46 | 2.2 | 33.6 | 0.99 |
| 131,072 | 131,072 | Paged-only | 62.9 | 2.13 | 2.2 | 71.1 | 0.47 |
| 131,072 | 4,096 | Production dispatch | 18.6 | 0.23 | 2.2 | 29.7 | 1.00 |
| 131,072 | 4,096 | KQ contiguous branch | 18.6 | 0.23 | 2.2 | 29.8 | 1.00 |
| 131,072 | 4,096 | Paged-only | 18.6 | 0.23 | 2.2 | 26.8 | 1.11 |

Decode score and selector values come from the corresponding fused XLA ops or the paged scorer. The KQ contiguous experiment provided no decode speedup. Removing the conditional sped up the short-prefix experiment, but always using the earlier paged scorer was substantially slower for a full cache.

## Correctness and reproduction

Successful variants matched baseline ordered page IDs on the benchmark inputs and the paged edge inputs, with sampled rows independently checked against the NumPy reference. The retained scorer also exactly matched FP32 page scores for normally distributed BF16 inputs at the tested shapes, including short visible prefixes. Native regression tests cover multiple requests, partial query tiles, cross-group pagination, duplicate and invalid physical IDs, all-invalid rows, and exact tie ordering. The MSA suite and selected shared top-k regressions passed on TPU.

Run the production benchmark from the repository root.

```bash
JAX_PLATFORMS=tpu .venv/bin/python \
  -m benchmarks.sparse_attention.bench_msa_indexer \
  --shared-host-locks --query-tokens 1 128 512 \
  --context-tokens 32768 131072
```

To capture Kernel Viewer metadata, set `LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true` and add `--trace-dir <directory>`. Keep the original capture to compare static instruction schedules, and use a separate timing run without runtime instruction tracing.
