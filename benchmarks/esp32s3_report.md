# Physical ESP32-S3 benchmark — first real-device result

Measured on an actual ESP32-S3 connected by USB on 2026-12-23. This is the first physical SeedNet benchmark, distinct from the [Arm CMSIS-NN functional emulation](cmsis_report.md). The board completed all seven models and **1,344/1,344 exact reference-logit comparisons** (8,064 logits).

## Results

| Model | Model data (B) | Accuracy, board subset | Median µs / inference | Full holdout accuracy (host) |
|---|---:|---:|---:|---:|
| dense9 INT8 | 1,846 | 63.54% | 78.509 | 68.20% |
| dense17 INT4 | 1,779 | 81.25% | 205.532 | 83.51% |
| dense32 INT8 | 6,492 | 81.77% | 277.141 | 83.64% |
| dense32 INT4 | 3,324 | 83.85% | 277.551 | 82.59% |
| **SeedNet balanced 4/8** | **1,568** | **84.38%** | **165.821** | **83.75%** |
| SeedNet fast INT8 | 1,824 | 82.29% | 132.880 | 84.15% |
| **SeedNet tiny INT4** | **1,184** | **83.33%** | **122.383** | **82.19%** |

- **Tiny vs dense32 INT8:** 81.76% fewer model-data bytes, 55.84% less elapsed inference time (2.26× speedup), +1.56 percentage points of accuracy on the subset. The full held-out set gives tiny accuracy 1.46 points lower, so the subset difference is not evidence that tiny generally improves accuracy.
- **Balanced vs dense32 INT8:** 75.85% less stored model data, 40.17% less elapsed time (1.67×), +2.60 points subset accuracy and +0.10 points full-holdout accuracy for this seed.
- **Balanced vs near-budget dense17 INT4:** 11.86% less stored model data, 19.32% less elapsed time, +3.13 points subset and +0.24 points full-holdout accuracy. The smaller dense9 is faster but has much lower accuracy.
- **Tiny vs dense32 INT4:** 64.38% less model data and 55.91% less elapsed time, with subset accuracy −0.52 points and full-holdout accuracy −0.41 points.

## Device and protocol

- Chip: ESP32-S3 at 240 MHz, 2 cores, 16 MiB detected flash; SDK v5.5.1-931-g9bb7aa84fe. Combined benchmark sketch reported 376,784 bytes (all models, data, references and runtime).
- Firmware source: [`ee54747`](https://github.com/BergEngineer/SeedNet/tree/ee54747c4ef6a2a16f45606ac286693e612ac4e1/examples/esp32_benchmark), compiled with Arduino CLI 1.3.1 / Espressif Arduino core 3.3.5. UART build size is consistent with the metadata; the serial mode is not needed to interpret the inference measurement.
- Data: [UCI HAR](https://doi.org/10.24432/C54S4K), official subject-disjoint held-out split; fixed seed 11, 40+8 training epochs. Device benchmark uses 192 deterministic class-balanced windows (32 per class). All candidates use the same inputs and reference logits. Full held-out accuracy (2,947 windows) comes from the existing host [metadata](../examples/esp32_benchmark/metadata.json), not from this physical timing run.
- Timing: `esp_timer_get_time()` wall-clock; 7 batches × 24 repeats × 192 windows, each batch normalized to per-inference elapsed time. Warm-up, reference parity checks and serial output are outside timing batches; a volatile checksum preserves kernel execution. Each model gets a fresh 8,192-byte FreeRTOS task pinned to the same core as the caller.
- The printed stack observations are task-level high-water free-stack values, not pure per-model stack requirements. Don't compare the combined sketch size with individual parameter bytes. Energy was not measured.
- The dense baselines use the portable C dense kernel, **not Espressif ESP-NN vector-optimized kernels**. This is one board, one model seed and one captured run; further runs, additional boards and ESP-NN controls are required before general speed/energy claims. This is evidence of a concrete on-device tradeoff, not proof of universal state-of-the-art efficiency.

## Reproduce

Follow the [hardware benchmark instructions](../examples/esp32_benchmark/README.md). On Linux with an ESP32-S3 connected via USB-to-UART, run:

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
python3 tools/run_esp32.py --fqbn esp32:esp32:esp32s3
```

For native USB CDC use `--fqbn esp32:esp32:esp32s3:CDCOnBoot=cdc,USBMode=hwcdc`. Check the chip and confirm before replacing existing firmware, bootloader and partition table. The uploader records results and metadata; send `S` to the serial monitor at 115200 baud to repeat. The provided result CSV is the user's captured device data with column names preserved and no device-specific identifier or personal data.

[Physical measurements CSV](esp32s3_2026-12-23.csv) · [Device metadata](esp32s3_2026-12-23_metadata.txt) · [Benchmark source](../examples/esp32_benchmark)
