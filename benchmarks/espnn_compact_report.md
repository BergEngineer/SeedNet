# Compact SeedNet SIMD — second physical ESP-NN comparison

Measured on ESP32-S3, 240 MHz, on 2026-12-23. The new **Fast Pair32 U8** variant is the best observed latency/complete-app-footprint combination of the tested fast profiles, with the same exact output as the previous SeedNet fast SIMD profile. Not a universally optimal model: Fast SIMD still uses less theoretical model data and Fast LUT32 has a smaller full app.

| Measure | ESP-NN optimized dense32 | SeedNet Fast SIMD (previous design, rerun) | SeedNet Fast Pair32 U8 |
|---|---:|---:|---:|
| Model data | 6,496 B | 1,828 B | 2,084 B |
| Median physical inference | 23.495 µs | 22.042 µs | **20.310 µs** |
| Correct / 192 | 159 | 159 | 159 |
| Exact / 192 | 192 | 192 | 192 |
| Single-model app binary | 337,600 B | 332,176 B | **330,784 B** |
| Prediction symbol | 155 B | 2,756 B | 627 B |

Pair32 U8 reduces elapsed time by **13.56%** (1.157× speedup) and model-data bytes by **67.92%** versus the official ESP-NN dense32 optimized kernel. Its complete single-model app is **6,816 bytes smaller** (2.02% of the full app). Relative to the prior fast SIMD design it improves measured latency by 7.86%, reduces its prediction symbol by 77.25%, and reduces app size by 1,392 bytes while adding 256 stored route bytes. All **2,880/2,880** fixed-window sample-level reference comparisons passed on the actual device (17,280 exact logits), including all 15 profiles. The new five variants also previously passed 20,480 randomized/extreme input comparisons on the host.

## Profile comparisons (same firmware run)

| Profile | Data (B) | Accuracy subset | Median µs | Min–max batch µs | Single-model app (B) |
|---|---:|---:|---:|---:|---:|
| ESP-NN dense32 | 6,496 | 82.81% | 23.495 | 23.472–23.496 | 337,600 |
| Fast SIMD | 1,828 | 82.81% | 22.042 | 22.042–22.057 | 332,176 |
| Fast SIMD LUT | 2,084 | 82.81% | 28.473 | 28.470–28.474 | 330,528 |
| Fast SIMD32 | 1,828 | 82.81% | 22.715 | 22.714–22.731 | 332,160 |
| Fast LUT32 | 2,084 | 82.81% | 23.314 | 23.313–23.332 | 330,480 |
| Fast Pair32 | 2,084 | 82.81% | 21.718 | 21.718–21.728 | 330,768 |
| Fast Pair32 U4 | 2,084 | 82.81% | 21.414 | 21.401–21.420 | 330,784 |
| **Fast Pair32 U8** | **2,084** | **82.81%** | **20.310** | **20.305–20.331** | **330,784** |

LUT32 provides the smallest app in this set (7,120 bytes less than ESP-NN) and a narrow 0.77% latency advantage over the vendor baseline; this narrow margin needs more independent runs. The Pair32 variants trade a larger temporary pair table for fewer lookups per hidden neuron. Their measured run-to-run and binary-placement sensitivities are not established; equal symbol sizes do not imply identical instruction sequences. No inference-energy claims.

## Where the improvement comes from

The `fast_pair32` path uses the same fixed trained fast-model weights as the original SeedNet SIMD model and the official ESP-NN aligned dot primitive. It computes eight dictionary tile products, then caches 21 and 24 distinct canonical pair sums (cancellation and commutative duplicates eliminated). Packed route words select two pair sums per hidden neuron, instead of evaluating four signed single terms. The hidden output requantization uses a proved clamp-before-32-bit-multiply transformation for multiplier 14,136 and output saturation 127: clipping to [0,150136] ensures the product and rounding offset fit within 32 unsigned bits, without changing output. Finally, six aligned SIMD dot products compute the dense head. A compile-time loop-unroll hint of eight distinguishes the fastest profile.

Model-data accounting adds an explicit 256-byte route table and includes the 4-byte output multiplier, so the 2,084-byte figure is not a claim that the routes are free. The complete app is separately compiled with a common timing harness, runtime and equal-size reference inputs: see [standalone footprint protocol](espnn_compact_footprint.md). Pair32 uses 128 bytes hidden activation and 212 bytes for base/pair tables, versus 32 bytes hidden for the vendor control; task stack high-water values are in the CSV but not pure kernel stack. Static DRAM section sizes match in the single-model build. These measurements do not show a 67.92% reduction in total SRAM or full firmware.

## Scope and reproducibility

Same ESP32-S3 board, 240 MHz, 16 MiB detected flash; SDK v5.5.1-931-g9bb7aa84fe; Arduino CLI 1.3.1 / Arduino ESP32 core 3.3.5. Combined fifteen-profile firmware reported 409,040 bytes. Generator source [commit 3e2866e](https://github.com/BergEngineer/SeedNet/tree/3e2866ed3523586481b671fe5f983ea49df6d01c). The previous [ESP-NN comparison](espnn_esp32s3_report.md) measured the official ESP-NN control at 23.497 µs and the original fast design at 22.029 µs; both are closely replicated by this separate firmware run, at 23.495 and 22.042 µs.

The dataset, fixed output LSB of 0.125, same seed-11 trained models, 192 deterministic class-balanced windows drawn from the official subject-disjoint UCI HAR split, seven batches of 24×192 inferences and normalization to per-inference elapsed time are unchanged. Identical sample accuracy does not establish full-holdout accuracy by itself. The subsequent [validation report](validation_report.md) evaluates the unchanged models on the full holdout and addresses multi-seed/multi-task host validation. Additional boards, independent sessions, minimal inference app footprints and measured energy are required for broader claims.

[Raw captured CSV](espnn_compact_esp32s3_2026-12-23.csv) · [Device metadata](espnn_compact_esp32s3_2026-12-23_metadata.txt) · [Standalone binary sizes](espnn_compact_footprint.csv) · [Step-by-step reproduction](../examples/espnn_compact/README.md)
