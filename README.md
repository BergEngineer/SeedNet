# SeedNet

**Smaller neural models through procedural weight sharing.** An open-source research toolkit for resource-constrained integer inference, with NumPy training and dependency-free C99 model export.

[Quick start](#quick-start) · [Interactive notebook](https://colab.research.google.com/github/BergEngineer/SeedNet/blob/main/examples/SeedNet_quickstart.ipynb) · [Results](#measured-results) · [How it works](#how-it-works) · [Documentation](#documentation) · [Italiano](README.it.md)

[![Tests](https://github.com/BergEngineer/SeedNet/actions/workflows/test.yml/badge.svg)](https://github.com/BergEngineer/SeedNet/actions) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![Status: research](https://img.shields.io/badge/status-research-orange.svg)

## Measured results

**Latest broader physical test (December 24, 2026):** 27 models, three datasets, three seeds, **3,744/3,744 exact outputs**. The table shows Pair against official ESP-NN dense32; accuracy is the full host holdout mean and latency is the mean of per-seed board medians.

| Dataset | Pair model data saving | Pair / dense32 accuracy | Pair / dense32 latency |
|---|---:|---:|---:|
| HAR | 67.92% | 84.76% / 84.48% | 16.669 / 15.629 µs |
| Digits | 47.64% | 95.56% / 97.19% | 13.668 / 14.630 µs |
| Fashion-MNIST | 71.81% | 82.00% / 83.69% | 51.948 / 29.715 µs |

Smaller near-budget dense INT8 models are faster on all three tasks; on HAR they lose about 9.87 accuracy points versus Pair, while on Digits they match or slightly exceed Pair's mean accuracy. See the [complete multi-task physical results, raw CSV and limitations](benchmarks/multitask_esp32s3_report.md).

### Earlier specialized HAR result (single seed, separate benchmark build)

![SeedNet specialized physical ESP32-S3 benchmark: 67.92% less model data, 13.56% less latency, 6,816 bytes smaller complete app.](docs/assets/esp32-results.svg)

The earlier specialized physical run on an ESP32-S3 compared the same 192 held-out UCI HAR windows with identical final INT8 output boundaries. The vendor control calls the **official optimized ESP-NN 1.6.0** fully connected kernel, not an unoptimized substitute.

| | ESP-NN dense32 | SeedNet Pair32 U8 |
|---|---:|---:|
| Model data | 6,496 B | **2,084 B** |
| Median inference | 23.495 µs | **20.310 µs** |
| Complete single-model benchmark app | 337,600 B | **330,784 B** |
| Board subset correct | 159/192 | 159/192 |
| Full held-out accuracy (native host, same INT8 interface) | 83.98% | 84.32% |

All 15 physical profiles matched their reference logits on the 192-window subset. The full 2,947-window host evaluation confirmed exact outputs across all fast model variants. This is a demonstrated tradeoff for one sensor task and one physical board, not a claim that SeedNet beats all networks, platforms or tasks.

[Physical report and raw data](benchmarks/espnn_compact_report.md) · [Measured full app footprints](benchmarks/espnn_compact_footprint.md) · [Full host holdout](benchmarks/espnn_full_holdout.csv) · [ARM CMSIS-NN comparison](benchmarks/cmsis_report.md)

## Quick start

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BergEngineer/SeedNet/blob/main/examples/SeedNet_quickstart.ipynb) — try the end-to-end Python and C export demo without a local setup.

### 1. Run a pretrained model in C (no Python, no ML library)

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
cc -std=c99 -O2 examples/har_demo.c -o har-demo
./har-demo
```

The example verifies exact integer logits against known test windows.

### 2. Train and export your own model

Requires Python 3.10+ and a C compiler for optional C tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
seednet --model affine --hidden 64 --pools 256,dense --block 64 \
  --terms 2 --bits 8 --schedule pair --epochs 20 --out build/model
cc -std=c99 -O2 build/model/smoke.c -o build/model/smoke
./build/model/smoke
```

The default demo uses scikit-learn's built-in handwritten digits dataset. The CLI writes `brain.h` (portable C inference), `model_info.json` (scales, accuracy and data/working-buffer bytes), and `smoke.c` (exact reference test). For custom classification data, see [the step-by-step guide](docs/usage.md). **Pair** is an exact two-term INT8 affine-hidden/dense-head scheduler; use `--schedule stationary` for packed INT4 or other supported layouts.

### 3. Run on a real ESP32-S3

For the portable seven-profile benchmark on Linux with USB connected:

```bash
python3 tools/run_esp32.py
```

It compiles, requests explicit confirmation before replacing the board firmware, and captures serial results. For the official vendor-optimized comparison and compact profiles, follow [ESP-NN benchmark](examples/espnn_benchmark/README.md) and [Pair32 benchmark](examples/espnn_compact/README.md). The optimized C export requires linking the supported ESP-NN aligned dot primitive (otherwise it uses portable C). For all 27 profiles, see [multi-task benchmark](examples/multitask_benchmark/README.md). No physical-board claim is made for untested targets or arbitrary user-trained architectures.

## How it works

![Diagram of dictionary-based tile reuse, signed routing and dense head](docs/assets/architecture.svg)

Instead of learning and storing an independent coefficient for every edge of a dense neural layer:

1. Train a small dictionary of weight tiles and biases.
2. Generate repeatable signed tile routing from a seed.
3. Reuse shared tile dot products during integer inference.
4. Optionally pair repeated signed sums, or stream activations, to trade model bytes, code size and working memory.

The seed is **not** a lossless encoding of arbitrary weights. The learned dictionary remains necessary, and the compressed model architecture is trained separately from the dense control.

## Documentation

| Guide | What it covers |
|---|---|
| [Usage](docs/usage.md) | CLI, custom NPZ data, C integration and model options |
| [Architecture](docs/architecture.md) | Routing, quantization and scheduling |
| [Embedded deployment](docs/hardware.md) | Supported targets and physical measurement tips |
| [Pair32 and ESP32-S3](examples/espnn_compact/README.md) | Vendor-optimized comparison and compact kernel |
| [Benchmark reproduction](docs/benchmarking.md) | Exact commands, datasets, hardware and metrics |
| [Research evidence](RESEARCH.md) | Detailed previous benchmarks, protocols and limitations |
| [Validation](benchmarks/validation_report.md) | Multi-seed accuracy, exactness and stress testing |
| [Contributing](CONTRIBUTING.md) | Reproduction, reports, changes and tests |

## Limitations and status

SeedNet is research software, not a production-ready universal neural compiler. Different datasets and budgets can favor dense models; the fixed HAR result should not be generalized to them. Model-data bytes are not peak SRAM, code size, or battery energy. The standalone app includes the common runtime and benchmark data. We publish unfavorable results alongside favorable ones and distinguish physical timing from host testing and ARM functional emulation.

Contributions and independent reproductions are welcome. See the [changelog](CHANGELOG.md). Report the chip, compiler, model, input/output format, dataset and exact source commit when sharing benchmark numbers.

MIT license for original code. Dataset and external kernel licenses are preserved; see the linked benchmark reports for attribution.
