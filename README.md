# SeedNet

**Smaller neural models through procedural weight sharing.**

Learn a compact weight dictionary, reuse its integer dot products, and export a self-contained C99 classifier. SeedNet is an open-source research toolkit for TinyML and memory-constrained microcontrollers; training runs on a normal CPU with NumPy and inference requires no ML framework or dynamic allocation.

[![Tests](https://github.com/BergEngineer/SeedNet/actions/workflows/test.yml/badge.svg)](https://github.com/BergEngineer/SeedNet/actions/workflows/test.yml) [![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE) [![Research software](https://img.shields.io/badge/Status-research-orange)](#scope-and-limitations)

[Quick start](#quick-start) · [Results and raw data](#measured-results) · [How it works](#how-it-works) · [Documentation](#documentation) · [Contribute](#contribute) · [Italiano](README.it.md)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BergEngineer/SeedNet/blob/main/examples/SeedNet_quickstart.ipynb) Train a classifier and verify the exported C logits directly in the notebook.

## Measured results

[![One ESP32-S3, 27 profiles, three seeds, 3,744 exact outputs; absolute model bytes and latency for each task and model](docs/assets/multitask-results.svg)](benchmarks/multitask_esp32s3_report.md)

**Physical multi-task benchmark, 24 December 2026.** Model bytes, mean full-host-test accuracy and mean board latency over seeds 11, 22 and 33. All 27 models matched their integer reference logits on the physical test subset (3,744/3,744 sample outputs). Both controls use official optimized ESP-NN 1.6.0 INT8 fully connected kernels.

| Dataset / model | Model data ↓ | Full host accuracy ↑ | ESP32-S3 latency ↓ |
|---|---:|---:|---:|
| HAR / SeedNet Pair | 2,084 B | 84.76% | 16.669 µs |
| HAR / ESP-NN dense32 | 6,496 B | 84.48% | 15.629 µs |
| HAR / ESP-NN near-budget | 2,052 B | 74.89% | 8.100 µs |
| Digits / SeedNet Pair | 1,332 B | 95.56% | 13.668 µs |
| Digits / ESP-NN dense32 | 2,544 B | 97.19% | 14.630 µs |
| Digits / ESP-NN near-budget | 1,296 B | 95.63% | 9.870 µs |
| Fashion-MNIST / SeedNet Pair | 1,908 B | 82.00% | 51.948 µs |
| Fashion-MNIST / ESP-NN dense32 | 6,768 B | 83.69% | 29.715 µs |
| Fashion-MNIST / ESP-NN near-budget | 1,728 B | 81.12% | 12.303 µs |

**Where it pays off:** HAR Pair stores 67.92% less model data than dense32 with similar mean accuracy, but is 6.65% slower. Against the slightly smaller near-budget dense control, Pair gains 9.87 percentage points of accuracy on average, trading roughly 2× latency. On Digits the near-budget control is both faster and slightly more accurate; on Fashion-MNIST neither speed comparison favors Pair. This is a research trade-off, not a universal win.

[Full results with per-seed variation](benchmarks/multitask_esp32s3_report.md) · [Raw CSV](benchmarks/multitask_esp32s3_2026-12-24.csv) · [Host metadata](benchmarks/multitask_board_metadata.json) · [Reproduce on ESP32-S3](examples/multitask_benchmark/README.md)

<details>
<summary>Earlier specialized HAR benchmark (single seed, different benchmark build)</summary>

The earlier compact Pair32 U8 kernel used the same 192 held-out HAR windows as an optimized ESP-NN dense32 control:

| | ESP-NN dense32 | SeedNet Pair32 U8 |
|---|---:|---:|
| Model data | 6,496 B | 2,084 B |
| Median inference | 23.495 µs | 20.310 µs |
| Linked single-model benchmark app | 337,600 B | 330,784 B |
| Board subset correct | 159/192 | 159/192 |
| Full held-out accuracy (host, same INT8 interface) | 83.98% | 84.32% |

All 15 physical profiles matched their reference logits on the 192-window subset. Full 2,947-window host parity was confirmed. This specialized experiment differs from the generalized multi-task build above; do not combine latency results or generalize its speed advantage.

[Physical report](benchmarks/espnn_compact_report.md) · [App footprints](benchmarks/espnn_compact_footprint.md) · [Full host holdout](benchmarks/espnn_full_holdout.csv) · [ARM CMSIS-NN comparison](benchmarks/cmsis_report.md)

</details>

## Speed Lab: 63 physical profiles, exact outputs

**Earlier Speed Lab silicon run:** 8,736/8,736 exact comparisons on ESP32-S3, without retraining. The S3 batched kernel makes Fashion-MNIST Pair **20.25% faster** than the original Pair schedule; Direct reduces temporary tile arrays from 1,427 B to 448 B on average and is 10.15% faster for Fashion. Direct uses more executable code. The original table is still fastest among Pair variants on HAR and Digits. Optimized dense remains faster on Fashion.

| Dataset | Original Pair | Fastest exact Pair | Mean paired change |
|---|---:|---:|---:|
| HAR | 16.668 µs | table: 16.668 µs | 0% |
| Digits | 13.668 µs | table: 13.668 µs | 0% |
| Fashion-MNIST | 51.962 µs | batch: 41.441 µs | −20.25% |

[Physical results and deployment tradeoffs](benchmarks/pair_schedule_esp32s3_report.md) · [Raw CSV](benchmarks/pair_schedule_esp32s3_2026-12-24.csv) · [Host schedule experiments](benchmarks/pair_schedule_report.md)

## Performance Lab: compact exact inference (1.7.0)

The latest source milestone losslessly packs Pair routing and narrows biases. **99 physical profiles, 13,728/13,728 exact final INT8 comparisons on ESP32-S3.** New wide/head and Direct kernels have now been verified on the tested models.

[![Validation-selected controls: model data and holdout accuracy on three tasks](docs/assets/performance-lab.svg)](benchmarks/performance_lab_report.md)

| Dataset | Original Pair data | Compact Pair data | Full host accuracy (unchanged) |
|---|---:|---:|---:|
| HAR | 2,084 B | **1,721 B** | 84.76% |
| Digits | 1,332 B | **1,148 B** | 95.56% |
| Fashion-MNIST | 1,908 B | **1,649 B** | 82.00% |

For HAR, a stronger validation-selected dense INT8 control needs 4,880 B at 84.31%; its packed INT4 counterpart needs 2,504 B at 83.58%. These validation-selected controls were measured separately on host; the 99-profile firmware uses a different, fixed-budget control grid. Compact routing incurs a substantial decoding cost on the board, so the portable table remains the default.

| Task | Original Pair | Fastest tested Pair | Paired change |
|---|---:|---:|---:|
| HAR | 16.708 µs | **15.554 µs (fast)** | −6.95% |
| Digits | 13.668 µs | **9.859 µs (fast)** | −27.87% |
| Fashion-MNIST | 52.065 µs | **32.885 µs (direct compact)** | −36.84% |

Against optimized ESP-NN dense32, fast HAR has comparable latency (−0.72% paired mean; high seed variation) and 67.92% less model data; Digits is 32.62% faster with 47.64% less data and −1.63 pp accuracy. Fashion remains 11.18% slower, though Direct stores fewer data bytes at the cost of increased code. The faster/smaller near-budget dense controls remain relevant and energy is not measured.

[99-profile physical report](benchmarks/performance_lab_esp32s3_report.md) · [Raw CSV](benchmarks/performance_lab_esp32s3_2026-12-24.csv).

[Full Performance Lab evidence](benchmarks/performance_lab_report.md) · [Interactive results explorer (Colab)](https://colab.research.google.com/github/BergEngineer/SeedNet/blob/main/examples/PerformanceLab_explorer.ipynb) · [Independent test selection protocol](benchmarks/accuracy_matched.json) · [Energy measurement](docs/energy.md)

## Quick start

Choose an entry point:

| I want to… | Start here |
|---|---|
| Run a model without Python | [Pretrained C demo](#1-run-existing-inference-in-c) |
| Try a model in the browser | [Interactive Colab notebook](https://colab.research.google.com/github/BergEngineer/SeedNet/blob/main/examples/SeedNet_quickstart.ipynb) |
| Train and export from my laptop | [Python-to-C workflow](#2-train-quantize-and-export) |
| Deploy on a device | [Embedded deployment guide](docs/hardware.md) |
| Reproduce research claims | [Benchmark instructions](docs/benchmarking.md) |

### 1. Run existing inference in C

No Python, no package installer, no dataset download. From a terminal with Git and a C compiler:

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
cc -std=c99 -O2 examples/har_demo.c -o har-demo
./har-demo
```

Look for `host parity: 10/10`. This checks a small fixed sensor sample, not the full holdout accuracy. The pretrained demo is not the 27-model benchmark.

### 2. Train, quantize and export

Python 3.10+, with the same repository checkout. On Windows, use WSL for these shell commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
seednet --model affine --hidden 64 --pools 256,dense --block 32 \
  --terms 2 --bits 8 --schedule pair --epochs 20 --out build/model
cc -std=c99 -O2 build/model/smoke.c -o build/model/smoke
./build/model/smoke
```

Expected last line: `PASS: 10 samples, exact integer logits`.

The CLI uses scikit-learn's built-in Digits dataset by default. It writes:

| Output | Use |
|---|---|
| `brain.h` | Portable C99 integer inference, learned data and interface constants |
| `model_info.json` | Training settings, held-out accuracy, scales and explicit buffer sizes |
| `smoke.c` | Compile-and-run verification against exact reference outputs |

Supply a custom dataset using `--npz data.npz`; the [step-by-step guide](docs/usage.md) explains the feature/label format and preprocessing. See [Python API example](examples/python_pair.py) to train from code. The exact paired scheduler requires an INT8 two-term affine hidden layer and a dense head. Use the stationary scheduler for supported packed INT4 or other layouts.

### 3. Run on a real ESP32-S3

The simple seven-profile portable benchmark has an installer/runner for Ubuntu Linux x86_64:

```bash
python3 tools/run_esp32.py
```

The runner compiles and requests explicit confirmation before replacing any existing device firmware; back up the board first. For the optimized vendor comparisons and additional profiles, follow the [compact ESP-NN benchmark](examples/espnn_compact/README.md) or [multi-task benchmark](examples/multitask_benchmark/README.md). C inference can fall back to portable arithmetic; the optional accelerated exporter requires a supported target and matching ESP-NN dot primitive.

## How it works

![Input tiles, learned dictionary, signed routing and dense head](docs/assets/architecture.svg)

A conventional dense layer stores independent weights for its edges. SeedNet trains a smaller dictionary of weight tiles and learns against deterministic signed routing, allowing repeated tile dot products to be reused in C.

1. Learn compact dictionaries and biases using NumPy.
2. Quantize weights and calibrate activations on training inputs.
3. Reuse shared tile dot products in a deterministic integer kernel.
4. Choose a scheduling strategy and measure data bytes, working memory, accuracy and actual latency on your target.

The seed controls routing; **it does not encode or reconstruct arbitrary dense pretrained weights**. The weight-shared network and dense controls train separately. A learned dictionary remains necessary.

[Read the architecture and integer representation](docs/architecture.md).

## Documentation

| Guide | What it covers |
|---|---|
| [Usage](docs/usage.md) | CLI flags, custom NPZ data and Python API |
| [Architecture](docs/architecture.md) | Routing, quantization and scheduling |
| [Hardware](docs/hardware.md) | C/C++ integration, board setup and measurement |
| [Benchmark reproduction](docs/benchmarking.md) | Protocol, commands, datasets, raw data auditing |
| [Physical results](benchmarks/multitask_esp32s3_report.md) | Three tasks, three seeds, real ESP32-S3 |
| [Validation](benchmarks/validation_report.md) | Multi-seed accuracy, exactness and stress testing |
| [Research history](RESEARCH.md) | Previous benchmarks, experiments, limitations |
| [Contributing](CONTRIBUTING.md) | Tests, reproductions and pull requests |

## Scope and limitations

- SeedNet is research software for small fully connected classifiers; it is not a production-ready universal neural compiler, an LLM compression tool or a zero-weight model.
- Memory figures distinguish stored model data from executable size, working arrays and FreeRTOS stack observations. None alone measures whole-system SRAM or energy.
- Real board measurements are specific to the stated ESP32-S3, models, timing harness and compiler; ARM functional emulation is not physical timing.
- A comparable dense INT8 model or optimized alternative may be the better solution, depending on the latency, storage and accuracy requirement.

## Contribute

Independent hardware reproductions, optimized kernels and honest comparisons are welcome. Use the [benchmark issue template](https://github.com/BergEngineer/SeedNet/issues/new?template=benchmark.yml) or [bug report](https://github.com/BergEngineer/SeedNet/issues/new?template=bug_report.yml). Report your source commit, chip, compiler, dataset/split and exact I/O format. See [CONTRIBUTING.md](CONTRIBUTING.md) for running tests and submitting improvements.

To cite this research software use its [citation metadata](CITATION.cff) and include the exact Git commit of the version evaluated. Original code is [MIT](LICENSE); datasets and external kernels retain their licenses. See the [changelog](CHANGELOG.md) for changes.
