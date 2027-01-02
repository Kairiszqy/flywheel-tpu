# MiniMax MSA attention pipeline on TPU v6e

The control is commit `0feb5a3`. Tests use one v6e chip, BF16 inputs, 64
query heads in four KV groups, head dimension 128, page size 128 and top-16
selection. BF16 index projections generate the page selections. All timed
variants use the same projections and page table. Steady-state device times
exclude setup, compilation, and warm-up.

The v6e prefill kernel groups two independent work items in the same loop
body. Each runs its own QK, softmax and PV over its original page selections.
The compiler can see both QK products before either PV. Up to three future
pairs can be in flight. Each VMEM slot holds separate K and V regions with
one completion semaphore. HBM keeps the original two cache arrays and uses
one copy of each plane per selected page. The value mask is built directly
along the token dimension, and the single-tile path computes FP32 softmax
statistics without the online update for a preceding tile.

The decode configuration uses one work item at a time and 32 rows for
internal matrix operations. The public call still consumes and returns
16 query heads per group. The small-cache resident path keeps its KV reuse,
and the general paged path handles other attention shapes and interpreter
execution.

## Device timings

The table gives medians of 20 interleaved device measurements per
configuration. Main attention uses a precomputed schedule. Full MSA
includes the indexer and page translation. KV GB/s uses the issued KV
payload for each kernel. For resident 4K prefill that payload counts each
KV tile once per program.

| Queries | Context | Main attention µs | Full MSA µs | Issued KV GB/s | Optimized TFLOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4K | 5.87 → 5.43 | 14.13 → 13.58 | 715.1 → 772.5 | 12.36 |
| 1 | 32K | 5.90 → 5.52 | 19.67 → 19.20 | 711.0 → 759.6 | 12.15 |
| 1 | 128K | 5.98 → 5.51 | 39.41 → 38.97 | 701.4 → 760.7 | 12.17 |
| 32 | 4K | 33.31 → 33.20 | 55.83 → 55.78 | 251.8 → 252.7 | 64.20 |
| 32 | 32K | 154.46 → 113.02 | 169.67 → 128.08 | 869.0 → 1,187.5 | 18.86 |
| 32 | 128K | 154.46 → 113.02 | 192.00 → 150.52 | 869.0 → 1,187.6 | 18.86 |
| 128 | 4K | 115.10 → 114.93 | 172.66 → 172.70 | 145.8 → 146.0 | 72.42 |
| 128 | 32K | 612.41 → 446.69 | 639.87 → 474.29 | 876.6 → 1,201.9 | 18.63 |
| 128 | 128K | 612.37 → 446.69 | 689.54 → 523.79 | 876.7 → 1,201.9 | 18.63 |
| 512 | 4K | 456.48 → 456.68 | 656.05 → 656.01 | 147.0 → 146.9 | 72.91 |
| 512 | 32K | 2,441.87 → 1,781.09 | 2,523.92 → 1,863.18 | 879.4 → 1,205.7 | 18.69 |
| 512 | 128K | 2,442.22 → 1,781.10 | 2,684.63 → 2,023.34 | 879.3 → 1,205.7 | 18.69 |

For the main-attention call inside the full 128K forward, 512-query
prefill improved from 2.443 to 1.781 ms, with 1,206 GB/s of issued KV
payload or 73.6% of peak. Single-query decode improved from 5.74 to
5.25 µs, with 799 GB/s or 48.8% of peak. These estimates use the
time of that specific call inside the forward.

The optimized outputs matched the control bit for bit across all 12
configurations and the schedule edge inputs used for comparison.
Sampled outputs also matched the independent NumPy reference within
BF16 tolerances. All 48 native MSA tests passed, including two new
v6e checks for partial and aliased pages, completely empty work items,
nonfinite unwritten cache rows, and a query count crossing a program
boundary.

## Diagnosing the baseline

Each K or V DMA transfers a contiguous, aligned 128 × 128 BF16 plane of
32 KiB. A full selection issues 32 such copies per group and query. At
512 queries and 128K, the schedule issues 65,536 KV copies totaling 2 GiB.
At one query it issues 128 copies totaling 4 MiB. At long contexts, both K
and V have to arrive before the original work item's QK starts. Within each
work item PV waits for score masking, the softmax reductions, and BF16
conversion of the weights.

An ablation kept the original sparse DMA starts, waits, and a small output
calculation while omitting attention arithmetic. A second ablation kept the
original QK, masking, softmax, and PV loop and reused the first DMA tile in
each program. These perturbations change the compiler's schedule. Their
timings give separate estimates for the staged KV and arithmetic paths.

| 128K kernel or ablation | 1 query (µs) | 512 queries (µs) |
| --- | ---: | ---: |
| Separate K/V, original attention | 5.89 | 2442.39 |
| Original sparse DMA with minimal arithmetic | 4.63 | 1415.71 |
| Original arithmetic with first KV tile reused | 5.65 | 1608.26 |

The 512-query DMA probe delivers 1,517 GB/s of issued KV payload, or 92.6%
of the chip's peak. The arithmetic probe still takes about 1.61 ms with only
32 MiB of KV reads. The original kernel takes about 2.44 ms. The probes
show that better staging alone leaves substantial on-chip work.

## Roofline

At 128K, the 512-query workload has 33.29 GFLOPs counting visible QK and PV.
The 2 GiB of issued KV reads gives 15.50 useful FLOP per byte. At 1,638 GB/s
HBM peak, the ideal KV read time is 1.311 ms and the useful roof is
25.4 TFLOP/s. The BF16 peak of both MXUs is 918 TFLOP/s.
For a full 16-page selection in decode, 67.11 MFLOPs and 4 MiB of
reads give 16.00 FLOP/byte, a 2.56 µs ideal KV read time, and a
26.2 TFLOP/s useful roof. These HBM ceilings use the issued KV reads and
omit small Q, page-schedule, and output transfers. [TPU v6e specifications](https://docs.cloud.google.com/tpu/docs/v6e)

The prefill kernel multiplies over all 2,048 slots, including the masked
tail of the causal page. The resulting tile-level calculation is
34.36 GFLOPs, about 3.2% more than the useful count. Decode's 32-row tile
is twice its useful head count. In addition, a QK contraction of width
128 covers half the 256-wide v6e MXU dimension. The compiled MXU layout
includes packing and transpose instructions, so the chip's dense peak
alone gives an optimistic compute estimate. Using the measured original
sparse DMA and resident-KV arithmetic probes, perfect overlap would give
about 1.61 ms, or 20.7 useful TFLOP/s at the original tile geometry. This
is an implementation-aware estimate based on the two probes.

## XProf

Timeline attribution uses instrumented instruction spans from the LLO source
map. The instruction timestamps are interpolated. For a DMA wait, the
trace reports the span of the wait instruction. Kernel-scoped HBM byte
and stall counters were unavailable in the v6e capture. The 32-query prefill capture
uses the same 64-work program body as the 512-query benchmark. The full
512-query instruction capture was stopped after its host memory use
grew substantially. [XProf custom-call profiling](https://openxla.org/xprof/custom_call_profiling)

| Instruction timeline at 128K, all times in µs | Call | MXU | VPU | XLU | Scalar ALU | DMA issue | Wait instructions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 query, original | 5.95 | 1.59 | 1.28 | 1.21 | 0.95 | 0.068 | 0.011 |
| 1 query, optimized | 5.54 | 1.13 | 0.82 | 0.45 | 0.68 | 0.044 | 0.004 |
| 32 queries, original | 159.25 | 40.61 | 35.50 | 23.35 | 23.81 | 1.215 | 0.136 |
| 32 queries, optimized | 118.94 | 33.54 | 23.65 | 13.89 | 22.57 | 1.095 | 0.021 |

Each span is the union of that class of instruction intervals. The modeled
MXU span covers 25.5% of the original prefill window and 28.2% of the
optimized prefill window. The 11.86 µs decrease in vector ALU spans and
9.46 µs decrease in transpose-unit spans are consistent with the mask
and scheduling ablation gains. Spans from different units can overlap.

| Kernel Viewer, 128K | Scoped VMEM (MiB) | MXU / VPU / XLU static slots | Scheduled vector spills / fills |
| --- | ---: | ---: | ---: |
| 1 query, original | 4.51 | 1.4% / 15.7% / 11.8% | 279 / 290 |
| 1 query, optimized | 4.91 | 3.0% / 10.7% / 12.8% | 359 / 382 |
| 512 queries, original | 4.98 | 1.3% / 15.1% / 11.3% | 279 / 290 |
| 512 queries, optimized | 9.97 | 1.5% / 9.5% / 12.5% | 835 / 914 |
| 512 queries, four-work-item prototype | 19.32 | 1.5% / 9.5% / 12.4% | 1,681 / 1,858 |

The static counts cover the compiled loop body, including prefetch
prologues. The instruction timeline table describes modeled timings.

## Sparse locality

At 128K the indexer-generated pages have a reuse factor of 1.04× for
two adjacent queries, 1.11× for eight, and 1.33× for 32, measured per
KV group. A prior union experiment at 1.04× reuse already lost to the
unshared kernel because it computed and masked the union of distinct
pages. The resident 4K path has enough reuse to justify that work.

At 128 queries, sorting selected physical IDs increased consecutive
neighbors from 0.21% to 1.56% at 128K and from 0.77% to 6.33% at 32K.
The observed HBM layout remains page-major with four groups, so adjacent
physical pages for a single group still have a stride between their
planes. Supplying synthetic consecutive selections with the same number
and lengths of pages changed the 128K kernel by less than 0.2 µs.
Sorting on-device added about 1.3–1.5 µs to the call. The retained
pipeline keeps the original order.

## Experiments

- Constructing the V mask in its token-axis layout reduced 512-query, 128K
  time from 2,442 to 2,247 µs. Packing both buffers in VMEM and sharing their
  wait further reduced this variant to 2,186 µs. The cache retains its
  public layout.
- Grouping two work items reduced time to 1,885 µs with one future pair
  and 1,844 µs with three. Sharing the K/V wait cut the three-pair design
  to about 1,780 µs. A batched dot and two separate dots performed similarly
  with one future pair.
- Grouping four work items reached 1,747 µs in a paired comparison, about
  1.6% faster than two. Its scoped VMEM was 19.32 MiB versus 9.98 MiB and
  it had about twice as many scheduled spills. Grouping eight took
  1,797–1,895 µs. The retained prefill implementation groups two.
- Deeper prefetch alone in the original schedule gave 2,435–2,492 µs
  at four to seven tiles ahead. Moving the V masking pass to conditional
  per-page stores cost 2,765–2,990 µs. Transposing QK, PV, or both cost
  2,880–3,568 µs. Increasing the original prefill query rows to 32, 64
  or 128 grew latency to 2,564, 2,865 or 3,482 µs.
- Using negative infinity to omit the second softmax predicate slightly
  helped some one-item schedules. It raised the shared-wait pair variant
  from roughly 1,790 to 2,333 µs. The selected implementation keeps both
  predicates.
- Padding decode Q to 32 rows outside the kernel cut the standalone
  latency to about 5.05 µs. The full forward regressed because the
  compiler inserted separate pad and slice operations. Moving both into
  the custom call restored the full-forward gain.

## Reproduction

Run the benchmark from each revision with the same inputs and device.
The reported attention time covers the attention custom call and the
full-forward time includes routing and the indexer.

```bash
LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true JAX_PLATFORMS=tpu \
  .venv/bin/python -m benchmarks.sparse_attention.bench_msa_attention \
  --shared-host-locks --query-tokens 1 32 128 512 \
  --context-tokens 4096 32768 131072 --samples 20 \
  --trace-dir results/benchmark/msa-main-bandwidth/current
```

For a separate instruction capture, use 1 and 32 queries at 128K with
`--samples 1`. Add `--xla_xprof_enable_custom_call_tracing=true` to
`LIBTPU_INIT_ARGS`. [XProf custom-call profiling](https://openxla.org/xprof/custom_call_profiling)
