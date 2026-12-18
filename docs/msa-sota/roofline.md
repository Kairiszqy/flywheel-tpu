# Flywheel and adapted RPA v3 roofline on TPU v6e

Flywheel's sparse attention reaches **3.1–5.8%** of the modeled HBM roof.
Adapted RPA v3 reaches **42.0–57.4%** with the same inputs and page selections.
Both main attention kernels sit near **16 useful FLOP per KV byte**, far
below the **560 FLOP/byte** ridge on one v6e chip. Their arithmetic intensity
is similar. The measured latency gap shows up as a difference in effective
KV throughput. [Published TPU v6e peaks](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines)

![Roofline chart and modeled KV bandwidth for Flywheel and adapted RPA v3](roofline.png)

## Attention after page selection

| Workload | Context | Flywheel / RPA latency (µs) | Flywheel / RPA useful TFLOP/s | Flywheel / RPA modeled KV GB/s | Flywheel / RPA share of HBM roof |
|---|---:|---:|---:|---:|---:|
| Decode | 32K | 82.6 / 6.1 | 0.81 / 11.01 | 50.8 / 688.2 | 3.1% / 42.0% |
| Decode | 128K | 82.8 / 6.0 | 0.81 / 11.25 | 50.6 / 703.3 | 3.1% / 42.9% |
| 128-token prefill | 32K | 5,609.0 / 553.4 | 1.48 / 15.04 | 95.7 / 940.0 | 5.8% / 57.4% |
| 128-token prefill | 128K | 10,508.2 / 553.6 | 0.79 / 15.04 | 51.1 / 939.8 | 3.1% / 57.4% |

For prefill, Flywheel requests **512 MiB** of KV data and adapted RPA v3
requests **496.125 MiB** because it copies only the visible portion of the
local page. At the published 1,638 GB/s peak, these transfers have ideal
times of **328 µs** and **318 µs**, respectively. The 3.1% difference in
requested bytes is small relative to the latency gap. The earlier tiling
experiments showed sizable gains from queuing multiple DMAs together,
computing across several pages per softmax update, and prefetching the
next tile. The roofline measures the gap to peak, while those ablations
provide evidence about the scheduling costs. [Tiling and prefetch results](#reproduction-and-data)

Flywheel's two prefill cells have the same modeled FLOPs and KV bytes.
Those quantities alone cannot explain the increase from 5.61 to 10.51 ms
as context grows. Both times are traced inside their original forward
calls. [Device traces](#reproduction-and-data)

## Index scoring and full forward

At 128K decode, both paths score the context in about **157 µs** at roughly
**213 modeled index-K GB/s**. Index scoring alone accounts for about **88%**
of adapted RPA's 179 µs forward call. Improving the attention loop further
has limited effect on 128K decode unless scoring gets faster too. At 128K
prefill, Flywheel still spends most of the call in main attention, while
adapted RPA spends about **690 µs on scoring**, **404 µs on the compiled
top-k operation**, and **554 µs on attention**. [Device traces](#reproduction-and-data)

In the 128-token fixtures, selected pages repeat across queries within a
KV group. A schedule that loaded each distinct page once per group would
read **64 MiB** at 32K and **217.19 MiB** at 128K for main K/V. These are
reuse bounds derived from the recorded routes. They exclude the extra
routing and merge work a page-oriented kernel would need.

## Model and limits

- Use the same 64 query heads, 4 KV heads, 128-wide heads, 128-token
  pages, and 16 selected pages as the M3 comparison. Tile padding and
  masked positions are outside the useful work count.
- Useful attention FLOPs are `4 × query_heads × head_dim × sum(visible_keys)`,
  counting two FLOPs per multiply-add in each of the QK and PV products.
  Each query sees 15 full pages and the causal prefix of its local page.
  The 128-token chunk therefore has 8.324 GFLOP of useful attention work,
  and one decode token has 67.109 MFLOP.
- KV traffic is `2 × sizeof(BF16) × KV_heads × head_dim × sum(tokens_fetched)`.
  The leading 2 accounts for K and V. Flywheel's page loop requests a whole
  page for both; RPA uses dynamic-copy lengths. This counts repeated requests
  across queries and omits Q, output, page tables, spills, and split
  intermediates. The score model uses the shared index-K cache width and
  the indexer's query tile count. The full-forward rows in the CSV use the
  sum of the two modeled stages over the trace's full-call duration.
- Plot useful FLOP/s against FLOP per modeled byte. The roof is
  `min(918 TFLOP/s, intensity × 1,638 GB/s)`. At these intensities, the
  plotted share of the roof is modeled KV GB/s divided by the published
  HBM peak. The 918 TFLOP/s BF16 ceiling is an upper bound.
- Latency is the median of eight on-device events. XProf's operation-level
  FLOP and bandwidth fields were zero for the Pallas custom calls in
  these captures, so the bytes and FLOPs reported here are source-derived
  estimates. They do not measure physical HBM utilization or establish
  which hardware resource was saturated.
  [XProf roofline definitions](https://openxla.org/xprof/roofline_model)

## Reproduction and data

- [Derived rows for attention, index scoring and full forward](data/roofline.csv)
- [Original trace summaries](data/trace-summary.jsonl) and
  [additional 32K decode trace](data/roofline-trace-decode-32k.jsonl)
- [XProf custom call coverage](data/roofline-xprof-coverage.jsonl)
- [Tiling and prefetch analysis](README.md#tile-size-and-prefetch-experiments)
