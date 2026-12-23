# SeedNet: Research history

For the latest full-holdout and robustness tests, see the [validation report](benchmarks/validation_report.md). This page preserves earlier benchmark context; later reports supersede historical pending statements.

**Train less, reconstruct weights on demand, run integer inference on small devices.**

[Getting started](#quick-start) · [Step-by-step guide](docs/usage.md) · [Architecture](docs/architecture.md) · [Embedded deployment](docs/hardware.md) · [Benchmark report](benchmarks/v13_report.md) · [Guida italiana](README.it.md)

SeedNet is an MIT-licensed research toolkit for compact neural classifiers. Instead of storing an independent parameter for every connection, it trains a dictionary of shared weight tiles and generates their placement and sign from a seed. The C inference engine uses integer arithmetic and reconstructs or reuses tile dot products without allocating an expanded weight matrix. It can trade extra computation or SRAM for much smaller model storage. **The seed does not encode arbitrary trained weights**; the learned dictionary is still required.

## v1.4 validation: official CMSIS-NN comparison and physical ESP32 benchmark

We now compare the actual Arm CMSIS-NN 8.0.0 optimized fully-connected routines on the same UCI HAR subject-disjoint split, using equal training budgets and final INT8 logits for both methods. With `-Os`, the three-seed median first-input Cortex-M4 instruction count and max observed kernel stack are:

| | CMSIS-NN dense32 INT8 | SeedNet fast INT8 |
|---|---:|---:|
| Stored model data | 6,496 B | 1,828 B |
| Accuracy (mean) | 84.59% | 84.90% |
| ARM instructions | 14,402 | 12,211 |
| Observed kernel stack | 284 B | 156 B |
| Linked code + constants | 8,174 B | 2,564 B |

**71.86% less stored data, 15.21% fewer emulated instructions, 45.07% less observed stack for this matched control and compiler configuration.** Results remain favorable to the fast profile at `-O3`; the balanced packed profile has a different tradeoff. This is functional ARM emulation, not physical cycles or energy; no claim of general superiority. [Official CMSIS-NN comparison: exact setup and raw results](benchmarks/cmsis_report.md).

### Physical result: ESP32-S3 at 240 MHz

| Model | Stored model data | Board accuracy (192 windows) | Median latency |
|---|---:|---:|---:|
| Dense32 INT8 | 6,492 B | 81.77% | 277.141 µs |
| Dense17 INT4 | 1,779 B | 81.25% | 205.532 µs |
| SeedNet balanced | 1,568 B | 84.38% | 165.821 µs |
| SeedNet tiny INT4 | 1,184 B | 83.33% | 122.383 µs |

**Tiny: 81.76% less model data and 2.26× faster on actual hardware** than our portable dense32 INT8 baseline. All 1,344 sample-level reference comparisons matched exactly. Balanced achieves comparable full-holdout accuracy (83.75% vs 83.64% for dense32); tiny trades 1.46 percentage points on the full host holdout for reduced storage and latency. Single board, seed and run; not a comparison against ESP-NN. [Physical benchmark report and raw data](benchmarks/esp32s3_report.md).

### Physical comparison against official ESP-NN 1.6.0 (ESP32-S3, 240 MHz)

| Profile | Model data | Board accuracy | Median latency |
|---|---:|---:|---:|
| ESP-NN optimized dense32 INT8 | 6,496 B | 82.81% | 23.497 µs |
| **SeedNet fast SIMD** | **1,828 B** | **82.81%** | **22.029 µs** |
| SeedNet fast SIMD LUT | 2,084 B | 82.81% | 28.188 µs |

**71.86% less stored model data and 6.25% less latency** (1.067× speedup) against the official optimized kernel, on this single-board single-seed 192-window benchmark. All 1,920 reference comparisons matched exactly on the board. The winning variant reuses ESP-NN's SIMD dot primitive and specializes routes into executable code: model-data bytes are not total footprint, and full-holdout INT8 accuracy for this new output scale is pending. [Physical report, raw CSV and limitations](benchmarks/espnn_esp32s3_report.md) · [Step-by-step reproduction](examples/espnn_benchmark/README.md).

### Standalone flash footprint and compact SIMD follow-up

| Profile | Model data | Physical latency | Complete single-model app |
|---|---:|---:|---:|
| ESP-NN optimized dense32 | 6,496 B | 23.495 µs | 337,600 B |
| SeedNet fast SIMD | 1,828 B | 22.042 µs | 332,176 B |
| SeedNet fast LUT32 | 2,084 B | 23.314 µs | 330,480 B |
| **SeedNet fast Pair32 U8** | **2,084 B** | **20.310 µs** | **330,784 B** |

**Pair32 U8: 13.56% less latency, 67.92% less model data and 6,816 fewer bytes in the complete single-model app** versus ESP-NN, at equal 82.81% accuracy on the fixed 192-window subset. All fifteen profiles passed 2,880/2,880 physical reference comparisons. The new path uses canonical paired tile sums and exact 32-bit requantization; it reduces the previous fast SIMD prediction symbol from 2,756 to 627 bytes. Model-data savings do not equal SRAM savings. Single board, seed and task; further independent runs and full-set INT8 evaluation are needed. [Physical compact report](benchmarks/espnn_compact_report.md) · [Footprint report](benchmarks/espnn_compact_footprint.md) · [Reproduce](examples/espnn_compact/README.md).

### Run the physical ESP32 benchmark

Run `python3 tools/run_esp32.py` on Ubuntu/Linux with the board connected. The script compiles and (after your explicit confirmation) uploads a seven-model benchmark, checks exact reference logits and captures real device timing to CSV. [Full instructions and scope](examples/esp32_benchmark/README.md).

## v1.3: an exact SRAM-aware scheduler, and a real sensor task

SeedNet now supports a **stationary tile lookup table** with exact hidden/output layer fusion. It computes a small table of dictionary dot products once, streams hidden neurons in chunks as small as one, and consumes each chunk immediately in the final dense head. The existing per-input cache remains available for different shapes. For suitable models the table safely uses signed INT16 instead of INT32, without approximate arithmetic.

New benchmark: [UCI Human Activity Recognition](https://doi.org/10.24432/C54S4K), official split of 21 training / 9 held-out human subjects (7,352 train and 2,947 test windows), six inertial sensor channels. This moves beyond image toy datasets. Each candidate and dense/packed/deeper control receives the same training budget; numbers are mean accuracy over three seeds, first-input instructions and kernel stack on real Cortex-M4 Thumb code in functional emulation.

| HAR model/profile | Model data | Accuracy | ARM instructions | Stack |
|---|---:|---:|---:|---:|
| Dense32 INT8 DSP | 6,492 B | 84.30% | 18,039 | 68 B |
| Dense17 INT4 DSP | 1,779 B | 81.31% | 19,345 | 80 B |
| Compact bottleneck8×32 INT4 | 1,184 B | 77.90% | 12,573 | 104 B |
| **SeedNet balanced 4/8** | **1,568 B** | **84.45%** | **15,381** | 112 B |
| SeedNet fast INT8 | 1,824 B | 84.59% | 12,075 | 156 B |
| SeedNet tiny INT4 | 1,184 B | 83.68% | 19,915 | 148 B |

**Balanced profile: 75.85% less stored model data, 14.73% fewer emulated instructions, and +0.15 percentage points mean accuracy versus dense32 INT8.** Against the near-budget dense17 INT4 control it uses 11.86% less stored data, 20.49% fewer instructions and reaches +3.14 points mean accuracy. It still uses more observed stack. For the prior Fashion fast model, exact fusion reduces kernel stack from 724 to 188 B and instruction count from 16,971 to 15,874 with identical logits. These are research results on a defined protocol, not a significance claim, physical board measurement, or global state of the art.

[Full v1.3 report: raw results, controls, methods](benchmarks/v13_report.md) · [Real sensor model and Arduino instructions](examples/arduino_har/)

Try the pre-trained activity classifier (without Python):

```bash
cc -std=c99 -O3 examples/har_demo.c -o har-demo
./har-demo
```

Train and export a stationary fused model using the CLI (one affine hidden layer followed by a dense output):

```bash
python -m seednet --model affine --pools 1024,dense --block 16 \
  --bits 4,8 --epochs 80 --qat-epochs 8 --schedule stationary \
  --fuse-width 4 --indexed --arm-dsp --out build/my_model
cc -std=c99 -O3 build/my_model/smoke.c -o build/my_model/smoke
./build/my_model/smoke
```

Choose `--fuse-width 1,4,8,16,32` for fusion or `0` for unfused stationary; use `--indexed` to evaluate indexed routing. `--activation-bits 6,7,8` changes symmetric activation range, not array storage, and must be calibrated/evaluated anew. The default 8-bit is strongest in our sensor tests.

## Previous v1.2 improvements

- **Group-permutation routing:** generate tile assignments for groups of 32 outputs rather than hashing every connection. A controllable 32/64/128-row cache reuses dot products. The direct path keeps scratch small.
- **Packed INT4 and mixed INT4/INT8 weights:** two weights per byte, optional straight-through weight quantization-aware fine tuning, integer activation calibration; optional Cortex-M DSP with scalar fallback.
- **Fairer benchmarks:** three datasets overall (Digits, Fashion-MNIST, MNIST); new matched dense INT4 controls with the same fine-tuning protocol, and dense INT8 with the same DSP acceleration. Real Thumb kernel emulation checks exact integer logits, instructions and kernel stack. Physical timing/energy remain unmeasured.
- **Practical usage:** a CLI trains and exports a model header, a numeric summary, and an exact C smoke test. Pretrained C/Arduino examples work without Python. A full guide explains using your own labelled sensor data.

## Results: smaller model at comparable accuracy

Fashion-MNIST (14×14 inputs, fixed 12k train and 10k official test, mean of three seeds):

| Model | Weight precision | Stored data | Accuracy |
|---|---|---:|---:|
| Dense32 | INT8 | 6,764 B | 84.07% |
| Dense32 + weight QAT | INT8 | 6,764 B | 84.59% |
| Dense32 + weight QAT | INT4 | 3,468 B | 84.18% |
| Dense21 + weight QAT | INT4 | 2,291 B | 82.73% |
| SeedNet affine32 + weight QAT | 4 / 8 bit | 2,352 B | 84.03% |
| SeedNet affine32 + weight QAT | INT4 | 1,712 B | 83.67% |
| SeedNet affine64 + weight QAT | 4 / 8 bit | 2,352 B | 83.86% |
| SeedNet affine128, two terms + QAT | INT8 | 2,864 B | 84.13% |

**65.23% less stored model data** than dense32 INT8 for a 0.04 percentage-point lower mean accuracy (mixed model). Relative to packed dense32 INT4 with the same QAT protocol, the mixed model saves 32.18% of data with a 0.15 point difference. Fully INT4 affine saves 50.63% of data versus dense32 INT4 with a 0.51 point difference. On the independent MNIST image dataset under the same small-input protocol, affine32 mixed reaches 94.62% at 2,352 B, versus dense32 INT8 94.31% at 6,764 B (94.67% with the matching extra QAT schedule). The differences are exploratory seed means, not statistical guarantees.

**Measured execution-work improvement against stronger, DSP-optimized dense controls with equal fine-tuning budget:**

| Fashion model | Parameter B | Emulated ARM instructions | Kernel stack |
|---|---:|---:|---:|
| Dense32 INT8 + QAT | 6,764 | 18,811 | 68 B |
| SeedNet fast128 / two terms + QAT | 2,864 | 16,971 | 724 B |
| Dense32 INT4 + QAT | 3,468 | 37,806 | 96 B |
| SeedNet balanced64 mixed + QAT | 2,352 | 29,773 | 748 B |

The fast profile uses 9.78% fewer instructions and 57.66% less model data than the equally fine-tuned dense32 INT8 at a 0.46-point accuracy difference. The balanced profile uses 21.25% fewer instructions and 32.18% less model data than the equally fine-tuned dense32 INT4 at a 0.32-point difference. **Both use more SRAM stack.** These comparisons count real linked Cortex-M4 instructions in functional emulation, not physical elapsed time or energy. The small dense13 remains a strong speed/RAM control. SeedNet is not universally faster, nor established as state-of-the-art. See the [detailed measurement tables and limitations](benchmarks/v12_report.md) before choosing a profile.

## Quick start

### 1 — Download and run the existing model (no Python)

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
cc -std=c99 -O3 examples/affine_demo.c -o affine-demo
./affine-demo
```

This runs ten fixed held-out digit inputs through a trained integer model, prints class predictions and checks them against the host reference. The committed demo gives 9/10 correct labels and 10/10 exact reference predictions. For embedded boards, use the [Arduino sketch](examples/arduino_affine/) and follow the [hardware guide](docs/hardware.md). Real hardware has not yet been flashed in these experiments.

### 2 — Install training dependencies

```bash
# On Ubuntu if required: sudo apt install git python3 python3-venv build-essential
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -v
```

### 3 — Train, quantize and export

```bash
python -m seednet --model affine --pools 1024,256 --block 16 \
  --bits 4,8 --epochs 80 --qat-epochs 8 --cache-rows 32 --arm-dsp \
  --out build/my_model
```

The default dataset is Digits. Three output files are produced: `brain.h` (portable C integer inference), `model_info.json` (holdout accuracy, model data and scales), `smoke.c` (first ten test inputs and exact reference logits). Verify your trained export:

```bash
cc -std=c99 -O3 build/my_model/smoke.c -o build/my_model/smoke
./build/my_model/smoke
# PASS: 10 samples, exact integer logits
```

### 4 — Train on your own labelled data

Save an `.npz` containing `x_train`, `y_train`, `x_test`, `y_test` (2D finite numeric features and contiguous integer labels). Keep test observations truly independent. For a robot, the input could be a fixed vector of sensor measurements after preprocessing rather than image pixels.

```bash
python -m seednet --npz robot_data.npz --model affine --hidden 64 \
  --pools 256,dense --block 8 --bits 8 --epochs 80 --cache-rows 0 \
  --out build/robot
```

See the [step-by-step usage guide](docs/usage.md) for the NPZ format, all CLI options, selecting tile width and precision, and verifying the C output. Use `--cache-rows 0` for minimum extra scratch; `32`, `64`, `128` trade SRAM for work saved. `--arm-dsp` uses supported Cortex-M DSP instructions, falling back on ordinary C for platforms such as ESP32.

### 5 — Deploy on a microcontroller

Open `examples/arduino_affine/arduino_affine.ino` in Arduino IDE; select your real board and port, compile, upload, open Serial Monitor at 115200 baud. For your own data, copy its `brain.h` into your sketch, preprocess inputs exactly as during training, quantize to `[-127,127]` using the input scale, and invoke:

```c
#include "brain.h"
int8_t input[SEEDNET_INPUTS];  /* fill with quantized features */
int32_t logits[SEEDNET_OUTPUTS];
void infer(void) { seednet_predict_int8(input, logits); }
```

Use argmax on the INT32 logits; no softmax is needed for classification. [Full embedded instructions](docs/hardware.md) include quantization code and measuring actual board performance.

## Repository map

| Path | Purpose |
|---|---|
| `seednet/` | NumPy trainers, deterministic mappings, calibration, C exporters, CLI |
| `examples/arduino_affine/` | Current mixed-precision, trained digit demo |
| `examples/fashion_model/` | Trained Fashion-MNIST candidate headers and model metadata |
| `examples/affine_demo.c` | PC host demo |
| `benchmarks/` | Executable experiments, raw CSV/JSON, ARM functional emulation |
| `docs/` | Architecture, step-by-step guide, board deployment, historical experiments |
| `tests/` | Deterministic mapping, integer parity, quantization, CLI and C export tests |

For an accuracy/latency/flash/SRAM decision, see the [v1.3 report](benchmarks/v13_report.md) and [v1.2 report](benchmarks/v12_report.md). Earlier methods and numerical results remain available in [v1.1](benchmarks/tile_report.md), [v1.0](benchmarks/validation.md), and the [historical README](docs/history.md). Benchmark reproduction commands are in the reports; native timings vary with hardware and load.

## Related work and novelty

Weight sharing, vector codebooks and quantization are established methods: [HashedNets (ICML 2015)](https://proceedings.mlr.press/v37/chenc15.html), [ROAST (ICML 2023)](https://proceedings.mlr.press/v202/desai23b.html), and [optimized product quantization (ICCV 2013)](https://openaccess.thecvf.com/content_ICCV_2013/papers/Ge_Optimized_Product_Quantization_2013_ICCV_paper.pdf). SeedNet explores a deterministic signed-tile/group-permutation representation with small integer kernels, reusable tile dot products and reproducible matched-budget controls. No claim has been made that it invents weight sharing, is a general pretrained-model or LLM compressor, or establishes a universal state of the art. Contributions, replication and negative results are welcome.

MIT license. See [LICENSE](LICENSE).
