# Speed Lab: physical ESP32-S3 results

**24 December 2026 — 63 profiles, 8,736/8,736 exact reference comparisons.** This is the on-device continuation of the [host schedule experiments](pair_schedule_report.md), using the same nine trained Pair networks and 18 optimized ESP-NN controls. Every alternate schedule preserves the tested integer logits exactly; no retraining or accuracy concession was introduced.

## Main findings

- **Fashion-MNIST:** batched S3 dot products reduce mean inference from 51.962 to 41.441 µs (−20.25% mean paired change, ±0.74 percentage points across three seeds). Direct routing reaches 46.687 µs (−10.15% ±1.02 pp), with 448 B temporary tile arrays versus 1,427 B mean for the table strategy. Direct consumes more model-specific code.
- **HAR and Digits:** the original table schedule remains the fastest Pair implementation on this device. Host Direct improvements did not transfer to these two workloads. Batch is slower on both.
- **Against optimized dense:** the fastest Fashion Pair variant remains slower than both dense controls. The original HAR Pair still has a useful accuracy/model-data trade-off, while Digits' near-budget dense control remains compelling. No universal speed claim.

## Protocol and provenance

ESP32-S3, 240 MHz, 2 cores, 16 MiB flash, Arduino ESP32 core 3.3.5 / ESP-IDF SDK v5.5.1-931-g9bb7aa84fe. The combined sketch is 744,288 B; it contains all 63 profiles and the harness, not one deployed network. On-device raw results were checked against the exact published profile order, data bytes, sample counts and correct counts in the host metadata, and all 63 latency intervals and exact counts passed. The board end marker is present. The uploaded CSV is preserved here as normalized text records (LF line endings). Every profile uses 96 fixed HAR samples or 160 fixed Digits/Fashion samples. The full holdout accuracy comes from the host, not from an on-device full-dataset evaluation.

The table reports mean of per-seed board medians in µs. Relative change is the mean of the three paired percentage changes versus the original table (negative is faster), with sample standard deviation in percentage points. Data bytes exclude compiled route instructions; S3 sections include model-specific text, literals, read-only and initialized data from relocatable objects, not linked firmware. Tile arrays are explicit temporary arrays excluding hidden activations and other stack state. Stack watermarks are for the benchmark task, not total SRAM or an isolated per-model peak. Model data reductions and code footprint must be evaluated separately.

| Dataset | Schedule | Board latency (µs) | Change vs table ± SD | Model data (B) | Tile arrays (B) | Model-specific object sections (B) | Full host accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| har | pair | 16.668 | +0.00% ± 0.00 pp | 2084 | 205 | 2865 | 84.76% |
| har | espnn32 | 15.629 | -6.15% ± 3.40 pp | 6496 | 0 | 6728 | 84.48% |
| har | espnnnear | 8.100 | -51.36% ± 1.76 pp | 2052 | 0 | 2284 | 74.89% |
| har | pair_u8 | 22.956 | +37.81% ± 3.48 pp | 2084 | 205 | 3173 | 84.76% |
| har | pair_stream | 19.874 | +19.35% ± 4.56 pp | 2084 | 636 | 3030 | 84.76% |
| har | pair_direct | 19.022 | +14.20% ± 3.40 pp | 1828 | 32 | 5129 | 84.76% |
| har | pair_batch | 22.584 | +35.59% ± 4.37 pp | 2084 | 205 | 3243 | 84.76% |
| digits | pair | 13.668 | +0.00% ± 0.00 pp | 1332 | 293 | 2258 | 95.56% |
| digits | espnn32 | 14.630 | +7.05% ± 0.85 pp | 2544 | 0 | 2774 | 97.19% |
| digits | espnnnear | 9.870 | -27.78% ± 0.57 pp | 1296 | 0 | 1526 | 95.63% |
| digits | pair_u8 | 17.283 | +26.45% ± 0.66 pp | 1332 | 293 | 2558 | 95.56% |
| digits | pair_stream | 15.627 | +14.34% ± 0.50 pp | 1332 | 427 | 2438 | 95.56% |
| digits | pair_direct | 15.419 | +12.82% ± 2.76 pp | 1204 | 64 | 3392 | 95.56% |
| digits | pair_batch | 14.094 | +3.12% ± 1.09 pp | 1332 | 293 | 2574 | 95.56% |
| fashion | pair | 51.962 | +0.00% ± 0.00 pp | 1908 | 1427 | 5619 | 82.00% |
| fashion | espnn32 | 29.847 | -42.56% ± 0.51 pp | 6768 | 0 | 6999 | 83.69% |
| fashion | espnnnear | 12.151 | -76.62% ± 0.44 pp | 1728 | 0 | 1960 | 81.12% |
| fashion | pair_u8 | 53.151 | +2.29% ± 0.25 pp | 1908 | 1427 | 6421 | 82.00% |
| fashion | pair_stream | 54.310 | +4.52% ± 0.98 pp | 1908 | 539 | 6132 | 82.00% |
| fashion | pair_direct | 46.687 | -10.15% ± 1.02 pp | 1460 | 448 | 8151 | 82.00% |
| fashion | pair_batch | 41.441 | -20.25% ± 0.74 pp | 1908 | 1427 | 6457 | 82.00% |

## Deployment recommendations

| Priority | HAR | Digits | Fashion-MNIST |
|---|---|---|---|
| Fastest measured Pair schedule | table | table | batch |
| Smallest explicit Pair tile arrays | direct | direct | direct |
| Fastest of all measured profiles | ESP-NN near-budget | ESP-NN near-budget | ESP-NN near-budget |

Use the original exporter default (`table`) for portability; the batched optional S3 path is physically verified for this particular firmware and tested shapes, not all devices or shapes. For Fashion and similar workloads, evaluate batch with `SEEDNET_ESP32S3_BATCH_DOT` and the S3 SIMD flag, and confirm numerical parity on your board. Direct is an opt-in when working-memory arrays matter more than extra instruction storage. Keep dense references in deployment evaluations. These are measurements on one board, not independent replications or energy measurements.

[Raw board CSV](pair_schedule_esp32s3_2026-12-24.csv) · [Board metadata](pair_schedule_esp32s3_2026-12-24_metadata.txt) · [Exact host profile metadata](pair_schedule_board_metadata.json) · [S3 object sizes](pair_schedule_s3_objects.csv) · [Reproduce the 63-profile firmware](../examples/multitask_benchmark/README.md#speed-lab-63-profile-variant).
