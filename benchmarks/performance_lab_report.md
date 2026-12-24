# Performance Lab: compact exact execution and stronger controls

**1.7.0 source milestone, 24 December 2026.** This report separates host measurements and compilable target footprints from the [physical 99-profile follow-up](performance_lab_esp32s3_report.md). Energy is still unmeasured. The original [63-profile S3 silicon results](pair_schedule_esp32s3_report.md) remain valid; no default kernel was replaced.

## What is new

- **Lossless storage compression:** exact narrow signed biases (8/16/32-bit selected per layer); bit-packed Pair table routes with a charged guard byte, if smaller than the original. No narrower weights, retraining, or rounding. Direct and stream compact modes narrow biases only; direct encodes routes in code.
- **New S3 experimental execution:** reuse input vectors for the output head, and for full 128-byte rows keep six input vectors and reload only the last two. Unaligned and unsupported widths fall back. These paths are cross-compiled and subsequently validated on the tested ESP32-S3 models; see the linked physical report.
- **Stronger controls:** optimized INT8 dense references, packed INT4 dense controls, and a separate training-validation-only width search for comparable accuracy. None of the controls were selected on the test set. Packed INT4 is the project portable C kernel, not an ESP-NN s8 optimized kernel.

## Lossless model-data savings and host measurements

Three training seeds per dataset, all schedules run the *same* trained Pair model. Host timing includes the same final Q31 output conversion; mean of seven interleaved timing medians over three seeds, per-seed ratios averaged, negative is faster. Host GCC 14.2.0 -O3, shared cloud machine, not a silicon speed proxy. S3 relocatable sections are actual size-optimized S3 text + literals + rodata + initialized data, not linked images. Table routes include their extra bytes; direct routes consume code. All model-data sizes include the common four-byte output multiplier.

| Dataset | Variant | Model data (B) | Full test accuracy | Host µs | Host change vs Pair | S3 model-specific object sections (B) |
|---|---|---:|---:|---:|---:|---:|
| har | pair | 2084 | 84.76% | 0.404 | +0.00% | 2865 |
| har | pair_compact | 1721 | 84.76% | 0.681 | +69.62% | 2561 |
| har | pair_head | 2084 | 84.76% | 0.477 | +18.87% | 2928 |
| har | pair_fast | 2084 | 84.76% | 0.411 | +2.94% | 3090 |
| har | pair_fast_compact | 1721 | 84.76% | 0.645 | +61.55% | 2798 |
| har | pair_direct_compact | 1560 | 84.76% | 0.271 | -32.69% | 5399 |
| har | dense32 | 6496 | 84.48% | 0.474 | +17.55% | 6728 |
| har | dense_near | 1648 | 71.22% | 0.145 | -63.71% | 1880 |
| har | dense4_near | 1680 | 80.84% | 3.875 | +863.45% | 2125 |
| har | dense4_32 | 3328 | 83.61% | 7.516 | +1764.33% | 3773 |
| digits | pair | 1332 | 95.56% | 0.228 | +0.00% | 2258 |
| digits | pair_compact | 1148 | 95.56% | 0.299 | +31.69% | 2135 |
| digits | pair_head | 1332 | 95.56% | 0.207 | -8.49% | 2295 |
| digits | pair_fast | 1332 | 95.56% | 0.235 | +2.39% | 2298 |
| digits | pair_fast_compact | 1148 | 95.56% | 0.326 | +42.02% | 2172 |
| digits | pair_direct_compact | 1056 | 95.56% | 0.169 | -25.55% | 3440 |
| digits | dense32 | 2544 | 97.19% | 0.204 | -9.46% | 2774 |
| digits | dense_near | 1114 | 95.70% | 0.146 | -36.44% | 1344 |
| digits | dense4_near | 1114 | 96.67% | 1.969 | +770.09% | 1567 |
| digits | dense4_32 | 1360 | 96.52% | 2.745 | +1116.68% | 1801 |
| fashion | pair | 1908 | 82.00% | 0.718 | +0.00% | 5619 |
| fashion | pair_compact | 1649 | 82.00% | 1.282 | +84.78% | 5503 |
| fashion | pair_head | 1908 | 82.00% | 0.678 | -1.31% | 5655 |
| fashion | pair_fast | 1908 | 82.00% | 0.748 | +5.38% | 5695 |
| fashion | pair_fast_compact | 1649 | 82.00% | 1.196 | +65.85% | 5568 |
| fashion | pair_direct_compact | 1312 | 82.00% | 0.657 | -9.00% | 8078 |
| fashion | dense32 | 6768 | 83.69% | 0.566 | -19.79% | 6999 |
| fashion | dense_near | 1518 | 79.52% | 0.161 | -76.64% | 1750 |
| fashion | dense4_near | 1546 | 79.42% | 3.573 | +421.20% | 1999 |
| fashion | dense4_32 | 3472 | 82.86% | 8.422 | +1128.64% | 3921 |

**Trade-off:** compact table reduces HAR 2,084 → 1,721 B, Digits 1,332 → 1,148 B (mean), Fashion 1,908 → 1,649 B exactly. Bit unpacking costs host latency; keep the uncompressed table default for speed. Direct compact reduces data further but increases code, and achieved lower host timing on all three tasks in this run. The physical follow-up confirmed a large packing overhead and a 27.87% Digits / 36.84% Fashion improvement for the fastest tested Pair schedules.

## Validation-selected dense controls

One fixed training-validation split (HAR by subject, others stratified), seed 11, eight predeclared widths per precision. Select the smallest dense width achieving validation accuracy no more than 1 percentage point below the compact Pair validation score. Retrain the locked architecture on full training data for seeds 11, 22 and 33. The full test set is never used for selection. The target may fail to transfer to the held-out test; report that rather than label every control accuracy-matched.

| Dataset | Model | Validation-selected width | Mean model data | Held-out accuracy mean ± SD | Difference vs Pair |
|---|---|---:|---:|---:|---:|
| har | pair_compact | 128 | 1721 B | 84.76% ± 0.39 pp | +0.00 pp |
| har | dense8_selected | 24 | 4880 B | 84.31% ± 1.19 pp | -0.45 pp |
| har | dense4_selected | 24 | 2504 B | 83.58% ± 1.96 pp | -1.19 pp |
| digits | pair_compact | 64 | 1148 B | 95.56% ± 0.80 pp | +0.00 pp |
| digits | dense8_selected | 12 | 984 B | 94.59% ± 0.26 pp | -0.96 pp |
| digits | dense4_selected | 12 | 540 B | 93.93% ± 0.13 pp | -1.63 pp |
| fashion | pair_compact | 64 | 1649 B | 82.00% ± 0.61 pp | +0.00 pp |
| fashion | dense8_selected | 12 | 2568 B | 82.33% ± 0.10 pp | +0.33 pp |
| fashion | dense4_selected | 8 | 904 B | 79.72% ± 1.30 pp | -2.28 pp |

HAR compact Pair uses 64.73% less model data than validation-selected dense INT8 (1,721 vs 4,880 B) with +0.45 pp mean held-out accuracy, and 31.27% less than the selected packed INT4 control with +1.19 pp. Fashion compact uses 35.79% less data than the selected dense INT8, with −0.33 pp accuracy. Digits has a smaller dense INT8 control within 1 pp on mean test accuracy; the much smaller dense INT4 control falls outside that tolerance. Fashion dense INT4 also falls outside the held-out 1 pp tolerance. These are storage/accuracy observations, not proof of speed/energy dominance.

## Actual linked S3 application size (compile-only)

Each row is a separately linked one-model benchmark application with the same core, harness and fixed reference subset for that dataset, seed 11. The linker retains only one prediction symbol. Absolute app size includes SDK/harness/test data, and is not the size of a production deployment.

| Profile | App binary (B) | Model-specific object sections (B) |
|---|---:|---:|
| har_11_pair | 315,808 | 2,861 |
| har_11_pair_compact | 315,504 | 2,553 |
| har_11_pair_direct_compact | 317,488 | 5,423 |
| har_11_espnn32 | 322,576 | 6,728 |
| digits_11_pair | 311,184 | 2,253 |
| digits_11_pair_compact | 311,072 | 2,134 |
| digits_11_pair_direct_compact | 311,888 | 3,378 |
| digits_11_espnn32 | 314,592 | 2,774 |
| fashion_11_pair | 337,568 | 5,619 |
| fashion_11_pair_compact | 337,408 | 5,502 |
| fashion_11_pair_direct_compact | 339,744 | 8,266 |
| fashion_11_espnn32 | 341,856 | 7,000 |

The compact table produces a smaller linked application on each tested task; direct increases total app bytes relative to the compact table even though its model-data count is lower. The SDK and reference subset dominate absolute flash.

## Verification and reproduction

- 401,910 full-holdout raw INT32 reference comparisons and the same 401,910 final INT8 comparisons across 90 host profiles; no mismatch.
- Separate validation-selected control test: 120,573 held-out raw comparisons across 27 profiles (same datasets, three alternatives, three seeds).
- 100 randomized exports × 128 samples (12,800) passed ASan/UBSan, including packed routes, narrow bias fallback, partial shapes and batch fallback.
- All 33 original/extended core tests and five additional board-audit/energy tests passed. CLI compact export C smoke: 10/10.
- 99-profile actual S3 application cross-compiled using Arduino ESP32 3.3.5 and GCC 14.2.0; program usage 965,567 B; app binary 965,712 B. 13,728/13,728 fixed-window host references matched. ELF contains official ESP-NN optimized FC/dot symbols; S3 object disassembly contains the new 128-byte row ACCX instructions. The subsequent physical run also passed all 13,728 final INT8 reference comparisons; see [measured device latency](performance_lab_esp32s3_report.md).
- Optional energy-trigger application also cross-compiled with the test-only pin selected; integration tested on known constant-power traces. Physical instrumentation is still required.

[Raw host CSV](performance_lab.csv) · [Host protocol](performance_lab.json) · [Validation candidate/holdout data](accuracy_matched.json) · [S3 object sections](performance_lab_s3_objects.csv) · [Standalone S3 app footprints](performance_lab_standalone.csv) · [99-profile metadata](performance_lab_board_metadata.json) · [Sanitizer result](fuzz_performance_lab.json) · [Reproduce firmware](../examples/multitask_benchmark/README.md#performance-lab-99-profile-variant) · [Energy measurement](../docs/energy.md).
