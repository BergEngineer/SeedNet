# Performance Lab: physical ESP32-S3 results

**24 December 2026. 99 profiles, 13,728/13,728 exact final INT8 reference comparisons.** This is the on-device continuation of the [1.7.0 host and footprint experiments](performance_lab_report.md), on the same nine trained Pair networks and 45 dense controls (27 optimized INT8 and 18 portable packed INT4). The six Pair schedules per model retain the same weights and exact tested reference outputs. No retraining was introduced by the schedule changes.

## Main findings

| Task | Original Pair (µs) | Fastest tested Pair (µs) | Paired latency change | Full host accuracy | Fastest Pair model data |
|---|---:|---|---:|---:|---:|
| HAR | 16.708 | **15.554** (fast) | −6.95% ± 2.19 pp | 84.76% | 2,084 B |
| Digits | 13.668 | **9.859** (fast) | −27.87% ± 0.02 pp | 95.56% | 1,332 B |
| Fashion-MNIST | 52.065 | **32.885** (direct compact) | −36.84% ± 0.70 pp | 82.00% | 1,312 B |

- **HAR:** fast Pair has 67.92% less model data than optimized ESP-NN dense32 and comparable mean latency (15.554 vs 15.669 µs; −0.72% paired mean, 6.07 pp sample SD). Accuracy is 84.76% vs 84.48% on the full host test. Do not claim a decisive speed win; the near-budget INT8 controls are faster but less accurate.
- **Digits:** fast Pair is 32.62% faster than optimized dense32 and stores 47.64% less model data, with 1.63 pp lower full test accuracy. The original near-budget dense INT8 control is effectively equally fast (9.870 µs) and slightly more accurate with slightly fewer model bytes.
- **Fashion-MNIST:** direct compact is 36.84% faster than original Pair, with 1,312 B of model data (routes in code) and 448 B of explicit temporary tile arrays versus 1,427 B mean originally. It remains 11.18% slower than dense32, with 1.68 pp lower full accuracy. Data reduction is 80.61% versus dense32, **not** total flash reduction; the compiled route code increases the model-specific object footprint.
- **Negative result:** bit-packed table routes save data but cause major decoding overhead (HAR +165%, Digits +99%, Fashion +86% relative to original Pair). Use compact table for a tight storage budget, not maximum throughput. The uncompressed table remains portable; use tested fast/direct alternatives only when the target and constraints warrant it.
- Against the portable packed INT4 near-budget control, direct compact Fashion is 74.51% faster with 15.14% fewer reported model-data bytes and +2.59 pp accuracy, but more executable code. This is a comparison with the project scalar packed-INT4 kernel, not an optimized INT4 vendor implementation.

## Protocol

ESP32-S3, 240 MHz, 2 cores, 16 MiB flash, Arduino ESP32 core 3.3.5 / ESP-IDF SDK v5.5.1-931-g9bb7aa84fe. Combined sketch reports 965,712 B, containing all 99 profiles and benchmark harness; no per-model linked image inference from that number. Fixed 96 HAR or 160 Digits/Fashion inputs per seed/profile, final output INT8 LSB 0.125. Seven timing rounds, each 24 repetitions of that task's fixed subset; reported latency includes the common output conversion and timing-loop overhead. All 99 rows match the published metadata names, order, model-data counts, sample counts, correctness counts and exact reference counts; timing intervals and stack watermarks are valid. The board end marker is present. The uploaded parsed CSV records are normalized to one index column (the duplicated identical index in the rendered table was removed), LF line endings, and unchanged measurement values. No full independent test dataset was executed on the device: reported full accuracy is from the host.

Board latency below is the mean of per-seed medians. Relative change is the mean of three paired ratios against original Pair (negative is faster), with sample SD in percentage points. Data bytes include the output multiplier; direct routes encoded into code are not counted as data. Object sections include model-specific text, literal, rodata and initialized data from actual S3 relocatable compiler outputs, not total application size. Tile arrays are explicit temporary arrays excluding hidden activations and other stack state. Stack watermarks are benchmark-task observations, not total SRAM or an isolated kernel peak. All controls' comparison outcomes and limitations are retained.

| Dataset | Schedule | Board latency (µs) | Change vs Pair ± SD | Model data (B) | Tile arrays (B) | S3 model-specific object sections (B) | Full host accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| har | pair | 16.708 | +0.00% ± 0.00 pp | 2084 | 205 | 2865 | 84.76% |
| har | espnn32 | 15.669 | -6.14% ± 3.42 pp | 6496 | 0 | 6728 | 84.48% |
| har | espnnnear | 8.100 | -51.48% ± 1.66 pp | 2052 | 0 | 2284 | 74.89% |
| har | pair_compact | 44.294 | +165.35% ± 10.29 pp | 1721 | 205 | 2561 | 84.76% |
| har | pair_head | 16.228 | -2.96% ± 3.74 pp | 2084 | 205 | 2928 | 84.76% |
| har | pair_fast | 15.554 | -6.95% ± 2.19 pp | 2084 | 205 | 3090 | 84.76% |
| har | pair_fast_compact | 42.697 | +155.80% ± 10.66 pp | 1721 | 205 | 2798 | 84.76% |
| har | pair_direct_compact | 17.349 | +3.90% ± 2.84 pp | 1560 | 32 | 5399 | 84.76% |
| har | espnncompactnear | 6.718 | -59.76% ± 1.38 pp | 1648 | 0 | 1880 | 71.22% |
| har | dense4_near | 138.941 | +732.26% ± 28.49 pp | 1680 | 0 | 2125 | 80.84% |
| har | dense4_32 | 275.835 | +1552.27% ± 56.58 pp | 3328 | 0 | 3773 | 83.61% |
| digits | pair | 13.668 | +0.00% ± 0.00 pp | 1332 | 293 | 2258 | 95.56% |
| digits | espnn32 | 14.631 | +7.05% ± 0.85 pp | 2544 | 0 | 2774 | 97.19% |
| digits | espnnnear | 9.870 | -27.78% ± 0.57 pp | 1296 | 0 | 1526 | 95.63% |
| digits | pair_compact | 27.256 | +99.41% ± 2.70 pp | 1148 | 293 | 2135 | 95.56% |
| digits | pair_head | 12.242 | -10.43% ± 0.09 pp | 1332 | 293 | 2295 | 95.56% |
| digits | pair_fast | 9.859 | -27.87% ± 0.02 pp | 1332 | 293 | 2298 | 95.56% |
| digits | pair_fast_compact | 23.561 | +72.38% ± 1.77 pp | 1148 | 293 | 2172 | 95.56% |
| digits | pair_direct_compact | 11.792 | -13.71% ± 3.14 pp | 1056 | 64 | 3440 | 95.56% |
| digits | espnncompactnear | 11.765 | -13.93% ± 2.54 pp | 1114 | 0 | 1344 | 95.70% |
| digits | dense4_near | 90.952 | +565.48% ± 4.42 pp | 1114 | 0 | 1567 | 96.67% |
| digits | dense4_32 | 111.073 | +712.70% ± 4.94 pp | 1360 | 0 | 1801 | 96.52% |
| fashion | pair | 52.065 | +0.00% ± 0.00 pp | 1908 | 1427 | 5619 | 82.00% |
| fashion | espnn32 | 29.578 | -43.19% ± 0.48 pp | 6768 | 0 | 6999 | 83.69% |
| fashion | espnnnear | 12.516 | -75.96% ± 0.18 pp | 1728 | 0 | 1960 | 81.12% |
| fashion | pair_compact | 96.893 | +86.10% ± 0.43 pp | 1649 | 1427 | 5503 | 82.00% |
| fashion | pair_head | 51.120 | -1.81% ± 0.08 pp | 1908 | 1427 | 5655 | 82.00% |
| fashion | pair_fast | 38.023 | -26.96% ± 1.64 pp | 1908 | 1427 | 5695 | 82.00% |
| fashion | pair_fast_compact | 82.813 | +59.07% ± 2.28 pp | 1649 | 1427 | 5568 | 82.00% |
| fashion | pair_direct_compact | 32.885 | -36.84% ± 0.70 pp | 1312 | 448 | 8078 | 82.00% |
| fashion | espnncompactnear | 14.671 | -71.82% ± 0.25 pp | 1518 | 0 | 1750 | 79.52% |
| fashion | dense4_near | 129.001 | +147.78% ± 2.06 pp | 1546 | 0 | 1999 | 79.42% |
| fashion | dense4_32 | 289.769 | +456.57% ± 4.23 pp | 3472 | 0 | 3921 | 82.86% |

## Comparison with optimized dense32

| Dataset | Pair option | Mean data reduction | Paired latency change ± SD | Full host accuracy difference |
|---|---|---:|---:|---:|
| har | pair_fast | 67.92% | -0.72% ± 6.07 pp | +0.28 pp |
| digits | pair_fast | 47.64% | -32.62% ± 0.54 pp | -1.63 pp |
| fashion | pair_direct_compact | 80.61% | +11.18% ± 0.86 pp | -1.68 pp |

The validation-selected accuracy-control experiment remains a **separate host study**: its selected widths were not included in this hardware image. Do not attribute any 99-profile latency to those separately chosen models.

## Deployment and next experiments

- For these HAR/Digits models, try `batch=True, batch_head=True, wide_batch=True` with the S3 SIMD and batch macros. The portable fallback and original table remain available.
- For this Fashion model, try `strategy="direct", compact=True, batch=True, batch_head=True, wide_batch=True`; measure code footprint as well as arrays, since generated routing uses executable instructions.
- Avoid packed table for latency-critical devices in these tested shapes. A promising next engineering target is keeping bias-only narrowing separate from route decoding to retain the storage benefit without bit-unpacking cost. Another target is accuracy-matched physical benchmarking with locked validation-selected widths and stronger optimized controls.
- For latency-only selection, the near-budget INT8 alternatives may be preferable. No energy measurement, multi-device replication, or universal superiority claim.

[Raw board CSV](performance_lab_esp32s3_2026-12-24.csv) · [Board metadata](performance_lab_esp32s3_2026-12-24_metadata.txt) · [Reference profile metadata](performance_lab_board_metadata.json) · [S3 object sections](performance_lab_s3_objects.csv) · [Separate one-model footprint builds](performance_lab_standalone.csv) · [Reproduce firmware](../examples/multitask_benchmark/README.md#performance-lab-99-profile-variant) · [Energy protocol](../docs/energy.md).
