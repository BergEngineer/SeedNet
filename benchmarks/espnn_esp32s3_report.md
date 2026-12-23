# SeedNet vs official ESP-NN 1.6.0 — physical ESP32-S3 result

On 2026-12-23, the same physical ESP32-S3 used in the [first hardware result](esp32s3_report.md) completed a new ten-profile benchmark. The control is the official Espressif optimized S3 fully-connected kernel, not our portable C baseline.

**Result:** SeedNet fast SIMD achieves **22.029 µs** per inference against **23.497 µs** for ESP-NN dense32 INT8, with both scoring **159/192 (82.81%)** on the fixed holdout subset. SeedNet reports 1,828 bytes of model data versus 6,496: **71.86% less model data, 6.25% less latency (1.067× speedup)**. All **1,920/1,920** sample-level reference comparisons matched exactly (11,520 logits). This is a result for one task, seed, board and captured run, not general superiority over ESP-NN.

## Raw results

| Profile | Model data (B) | Correct / 192 | Exact / 192 | Median µs | Min–max batch µs |
|---|---:|---:|---:|---:|---:|
| dense9 | 1,850 | 122 | 192 | 79.160 | 79.160–79.187 |
| dense17q4 | 1,783 | 157 | 192 | 206.360 | 206.351–206.361 |
| dense32 portable | 6,496 | 159 | 192 | 277.636 | 277.626–277.639 |
| dense32q4 | 3,328 | 161 | 192 | 278.364 | 278.354–278.366 |
| seednet_balanced | 1,572 | 163 | 192 | 166.461 | 166.461–166.476 |
| seednet_fast portable | 1,828 | 159 | 192 | 133.206 | 133.204–133.208 |
| seednet_tiny | 1,188 | 158 | 192 | 122.768 | 122.768–122.772 |
| **espnn_dense32** | **6,496** | **159** | **192** | **23.497** | **23.473–23.497** |
| **fast_simd** | **1,828** | **159** | **192** | **22.029** | **22.027–22.052** |
| fast_simd_lut | 2,084 | 159 | 192 | 28.188 | 28.187–28.211 |

The vendor control is 11.82× faster than our original portable dense32 kernel in this same firmware, which demonstrates why it is a much stronger control. The route-specialized SIMD variant is 6.05× faster than SeedNet's corresponding portable fast profile, with identical reference logits. The LUT specialization is slower than the vendor control by 19.96% while using 67.92% less model data. Both specialized SeedNet variants reuse the vendor's exact SIMD dot primitive; the algorithmic contribution is weight sharing, reuse of tile products and route specialization, not a claim of inventing the hardware dot operation.

## Storage and memory accounting

Model data include weights, biases, scales/seed accounting and the 4-byte final requantization multiplier. The latency winner specializes routes into code: some route information therefore lives in executable instructions, not just model data. The linked ELF symbol sizes observed at build time were 0xAC4=2,756 bytes for the unrolled `fast_simd_predict`, 0x177=375 bytes for `fast_simd_lut_predict`, and 0x29F=671 bytes for `seednet_fast_predict`. The unrolled variant's model-data figure **must not** be interpreted as its total flash footprint. These symbol sizes exclude constants, literal pools, called functions, SDK and shared code; a fair standalone linked-footprint comparison is still required. The vendor FC dispatcher and fused implementation were separate linked symbols.

The SIMD fast model materializes 128 bytes of hidden activation and 32 bytes of tile data versus the vendor control's 32-byte hidden activation; the compact LUT version has 64 tile-data bytes and 256 extra stored route bytes. FreeRTOS task stack observations are recorded in the CSV; they do not isolate kernel-only stack or full SRAM. The combined sketch was 393,920 bytes, including all ten profiles, samples, references, runtime and both kernels. Energy was not measured.

## Protocol and provenance

- ESP32-S3, 240 MHz, 2 cores, 16 MiB detected flash; SDK v5.5.1-931-g9bb7aa84fe; Arduino CLI 1.3.1, Arduino core 3.3.5.
- Firmware generator at [commit 7c875f2](https://github.com/BergEngineer/SeedNet/tree/7c875f2e5c23aa1bb8abe18423d0cc6cf7075560). The [official ESP-NN v1.6.0 archive](https://github.com/espressif/esp-nn/tree/v1.6.0) is pinned with SHA-256 `9ca3bdd1fa2cfa8eba8dfd8b3a8aa386b5f691ff5e29cb229a96d3ea8c4faf55`; linked map confirmed the FC dispatcher, fused S3 kernel and aligned dot primitive from those vendor sources.
- UCI HAR subject-disjoint official split, 192 deterministic class-balanced test windows, 32 per class, original training seed 11, same trained profiles as the first hardware test. Final output is symmetric INT8 with fixed real LSB 0.125 and aligned Q31 multipliers; the original benchmark used INT32 logits, so its accuracy and timing are not directly comparable to this run. Equal subset accuracy does not establish equal full-holdout accuracy; the subsequent [full host holdout](validation_report.md) now measures this output scale.
- Timing came from seven batches of 24 repeats × 192 inputs, with reference checks, warm-up and serial output outside the timed interval. The min/max columns are normalized per-inference batch averages, not individual latency percentiles. Batch spreads were small in this run, but cannot quantify between-run or between-device variability. No power or interrupt-free cycle measurements.
- The ESP-NN S3 control uses the vendor FC API with aligned input/weights and filter offset zero. The compact model and dense32 are separately trained architectures, not the same dense weights compressed losslessly. The subsequent [full host holdout](validation_report.md) evaluates the unchanged models with this INT8 output scale. No claims regarding all ESP-NN operators, all competing architectures, or all chips.

## Reproduce

Follow the [step-by-step ESP-NN hardware instructions](../examples/espnn_benchmark/README.md). Host checks pass for all ten models, and the same benchmark source can be built for another ESP32-S3. Repeat with other model seeds, devices, and a standalone per-model flash/peak-RAM test before making broader claims.

[Captured device CSV](espnn_esp32s3_2026-12-23.csv) · [Device metadata](espnn_esp32s3_2026-12-23_metadata.txt) · [Benchmark generator](../tools/prepare_espnn.py)
