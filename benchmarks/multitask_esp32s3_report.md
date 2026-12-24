# Multi-task ESP32-S3: three datasets, three seeds, 27 profiles

Measured on one physical ESP32-S3 on 2026-12-24. **All 3,744/3,744 sample predictions exactly match their own integer reference logits**, and every model's observed subset accuracy and parameter size agree with the archived host metadata. This broadens physical validation, but it does not establish a universal latency or accuracy advantage.

- [Raw board CSV](multitask_esp32s3_2026-12-24.csv) · [Device metadata](multitask_esp32s3_2026-12-24_metadata.txt) · [Full holdout and configuration metadata](multitask_board_metadata.json)
- [Reproduction and protocol](../examples/multitask_benchmark/README.md)
- Benchmark source: [`62d9eb9`](https://github.com/BergEngineer/SeedNet/tree/62d9eb90463f2b96acd8c01dd5a07f4402791b84).

## Results

Mean ± sample standard deviation over three independently trained seeds (11, 22, 33). The latency column summarizes the per-model median of seven repeated batch timings on one board, not seven independent devices. Full holdout accuracy is measured on the host using the same final integer representation; subset accuracy is measured physically on ESP32-S3. Task stack is the minimum reported remaining high-water mark across seeds (bytes), not total SRAM; activation and tile-array sizes are explicit model working buffers.

| Dataset | Model | Model data (B) | Full host accuracy (%) | Board subset accuracy (%) | Board latency (µs) | Activation (B) | Tile arrays (B, range) | Remaining task stack (B, min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UCI HAR | Pair | 2,084 | 84.76 ± 0.39 | 86.46 ± 1.80 | 16.669 ± 0.617 | 128 | 196–220 | 6984 |
| UCI HAR | ESP-NN dense32 | 6,496 | 84.48 ± 1.01 | 86.11 ± 1.59 | 15.629 ± 0.000 | 32 | 0–0 | 7064 |
| UCI HAR | ESP-NN near-budget | 2,052 | 74.89 ± 6.49 | 76.04 ± 9.08 | 8.100 ± 0.000 | 16 | 0–0 | 7080 |
| Digits | Pair | 1,332 | 95.56 ± 0.80 | 94.38 ± 1.08 | 13.668 ± 0.108 | 64 | 264–324 | 6936 |
| Digits | ESP-NN dense32 | 2,544 | 97.19 ± 0.26 | 97.29 ± 0.72 | 14.630 ± 0.000 | 32 | 0–0 | 7064 |
| Digits | ESP-NN near-budget | 1,296 | 95.63 ± 0.64 | 95.21 ± 0.36 | 9.870 ± 0.000 | 16 | 0–0 | 7080 |
| Fashion-MNIST | Pair | 1,908 | 82.00 ± 0.61 | 78.96 ± 2.95 | 51.948 ± 0.629 | 64 | 1412–1448 | 5784 |
| Fashion-MNIST | ESP-NN dense32 | 6,768 | 83.69 ± 0.40 | 82.29 ± 1.30 | 29.715 ± 0.269 | 32 | 0–0 | 7064 |
| Fashion-MNIST | ESP-NN near-budget | 1,728 | 81.12 ± 0.54 | 77.29 ± 0.72 | 12.303 ± 0.275 | 16 | 0–0 | 7080 |

### Paired differences

Latency changes are mean ± sample SD of per-seed percentage changes, negative means faster. Accuracy changes are percentage points on the full host holdout. The near-budget INT8 controls use slightly fewer model bytes than Pair (HAR 2,052 vs 2,084; Digits 1,296 vs 1,332; Fashion 1,728 vs 1,908); these are not exact equal-byte matches.

| Dataset | Pair data saving vs dense32 | Pair latency change vs dense32 | Pair accuracy change vs dense32 | Pair latency change vs near-budget | Pair accuracy change vs near-budget |
|---|---:|---:|---:|---:|---:|
| UCI HAR | 67.92% | 6.65 ± 3.95% | 0.28 pp | 105.79 ± 7.62% | 9.87 pp |
| Digits | 47.64% | -6.58 ± 0.74% | -1.63 pp | 38.48 ± 1.10% | -0.07 pp |
| Fashion-MNIST | 71.81% | 74.83 ± 2.19% | -1.68 pp | 322.42 ± 12.39% | 0.88 pp |

- HAR: 67.92% less model data than dense32 with comparable full-holdout accuracy; generalized Pair is 6.65% slower on average, not faster. At near budget it gains 9.87 percentage points of mean accuracy at roughly twice latency; the dense control has substantially higher seed variation here.
- Digits: 47.64% less model data and 6.58% lower latency than dense32, with a 1.63-point accuracy cost. The near-budget dense INT8 control is both faster and slightly more accurate on average, so Pair is not the preferred option in that comparison.
- Fashion-MNIST: 71.81% less model data than dense32 but 74.83% higher latency and 1.68-point lower accuracy. Near-budget dense INT8 is much faster, although Pair scores 0.88 points higher on average. Longer tile-array work is an important candidate for further investigation, not a measured causal decomposition.

## Protocol and limits

The board reports 240 MHz, 2 cores, 16 MiB flash, SDK v5.5.1-931-g9bb7aa84fe and a combined benchmark sketch of 588,784 bytes. The entire multi-model app includes all controls, data and harness; this is **not** a per-model app footprint. Arduino ESP32 core 3.3.5 and official ESP-NN v1.6.0 optimized FC kernels were used. Pair uses the generalized exporter with the optional aligned vendor dot primitive. Each model sees the same fixed input subset for its task: 96 HAR or 160 Digits/Fashion windows (16 per class). Accuracy is reported separately for those balanced subsets and full host holdouts (2,947/450/10,000 respectively); do not conflate them. Identical INT8 input rows and output LSB 0.125 were used. Each model's physical prediction is tested against its own reference, not against another model. The same timing harness warms 16 inputs, acquires 7 rounds of 24 repeats of the subset, and reports minimum, median and maximum mean per-call duration including loop/checksum overhead, excluding setup and delays. All 27 profiles completed; the device reports an end checksum.

The earlier [specialized Pair32 U8 experiment](espnn_compact_report.md) demonstrated a latency and size win on a single HAR seed and different benchmark build. These more general results should not be pooled with that experiment or used to imply it reproduces the same latency advantage. Neither experiment measures energy, total peak memory, or independent boards. The baseline uses dense INT8 (not every quantized/pruned/optimized alternative). Three seeds are useful for assessing variation, not sufficient for strong statistical claims. Prefer the actual Pareto tradeoff to a single headline speedup. Independent reproductions and kernel profiling are welcome.
