# Step-by-step user guide

## A. Install (Ubuntu/Linux, macOS with Clang, or Windows WSL)

```bash
# Linux if Python/venv/compiler are not installed:
sudo apt install git python3 python3-venv build-essential
# Clone the current version:
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Editable installation installs NumPy and scikit-learn and provides the `seednet` CLI; `python -m seednet` is equivalent and works directly from the repository. No GPU, PyTorch or TensorFlow is needed. The pre-trained C demos do not require Python or pip at all.

## B. Run the pre-trained model in C first

From the repository root:

```bash
cc -std=c99 -O3 examples/affine_demo.c -o affine-demo
./affine-demo
```

The demo uses a committed trained `brain.h` and the first ten fixed held-out 8×8 handwritten-digit inputs in `examples/arduino_affine/samples.h`. It prints the actual prediction and expected label for each sample, then counts matching host predictions (9/10 correct labels; 10/10 host parity for the committed sample set). It runs purely in integer C; no neural-network library, dataset download or dynamic allocation is required. The demo is a sanity check, not a dataset-wide accuracy estimate. A nonzero process exit signals mismatch with the checked reference.

## C. Train an actual neural network and produce your own C header

Start with the paired scheduler and the basic classifier used in the README:

```bash
python -m seednet --model affine --hidden 64 --pools 256,dense --block 32 \
  --terms 2 --bits 8 --schedule pair --epochs 20 --out build/my_model
```

Defaults use the built-in scikit-learn Digits dataset (8×8 grayscale, normalized to `[0,1]`; 1,347 train / 450 holdout). The command trains, calibrates input/activation scales on training data only, evaluates the holdout, and writes the following files. Add `--qat-epochs 8` if you want to fine-tune the quantized weights.

| File | Purpose |
|---|---|
| `brain.h` | Self-contained trained integer model, interface constants and prediction function |
| `model_info.json` | Architecture, holdout accuracy, precision, seed, scales and byte accounting |
| `smoke.c` | First ten fixed test inputs and exact reference logits |

Compile and check the exported model immediately:

```bash
cc -std=c99 -O3 build/my_model/smoke.c -o build/my_model/smoke
./build/my_model/smoke
# Expect: PASS: 10 samples, exact integer logits
```

This confirms the generated C matches the Python integer reference. Compare the `heldout_accuracy_pct`, `model_data_bytes`, `activation_bytes`, and `cache_array_bytes` in `model_info.json`; the latter two are not complete stack/firmware figures.

## D. Train on your own data (e.g. robot sensor classification)

Collect independent labelled observations. Features must be a fixed-length numeric vector per observation; class labels must be integers `0..C-1`, with every class present in training. In the example below, create data using known sensor features and labels. Do not mix adjacent observations from the same recording into train/test if that leaks information. Use your own independently recorded holdout when possible.

```python
import numpy as np
# Replace these arrays with independently recorded or labelled observations.
# Every row must contain the same sensor features, in the same order.
x_train = np.asarray(train_features, dtype=np.float32)
y_train = np.asarray(train_labels, dtype=np.int64)
x_test = np.asarray(test_features, dtype=np.float32)
y_test = np.asarray(test_labels, dtype=np.int64)
np.savez('robot_data.npz', x_train=x_train, y_train=y_train,
         x_test=x_test, y_test=y_test)
```

Then use a compact first layer and dense output, e.g.:

```bash
python -m seednet --npz robot_data.npz --model affine --hidden 64 \
  --pools 256,dense --block 8 --bits 8 --epochs 80 --cache-rows 0 \
  --out build/robot
cc -std=c99 -O3 build/robot/smoke.c -o build/robot/smoke
./build/robot/smoke
```

`--divisor 255` is useful if custom inputs are raw 8-bit pixels. The same preprocessing (feature order, divisor, centering if you applied it externally, class map) must be used at inference. The CLI assumes you have already made features meaningful; it is not an image-resizing or sensor-processing engine. If `x_test/y_test` are omitted, the CLI uses an automatic stratified 25% holdout; for correlated recordings create explicit splits instead.

## E. Choose model and precision

| Option | Meaning |
|---|---|
| `--model affine` | v1.2 group-permutation tiles; `--bits 4` or mixed precision supported |
| `--model tile` | v1.1 independently hashed tiles; INT8 only |
| `--model dense` | Ordinary fully connected control; INT8 / packed INT4 supported |
| `--hidden 128` | Number of virtual hidden neurons |
| `--pools 1024,256` | Learned pool entries per layer, powers of two; `dense` as a layer value keeps ordinary weights |
| `--block 16` | Tile width (power of two up to 128, must fit in each pooled layer) |
| `--terms 2` | Sum two generated tiles from the same pool; default 1 |
| `--schedule pair` | Exact paired tiles for a two-term INT8 affine hidden layer plus dense INT8 head |
| `--pair-compact` | Lossless bias narrowing; pack table route bits if beneficial (can increase decoding latency) |
| `--pair-batch`, `--pair-batch-head` | Optional S3 dictionary/output-head batching; portable fallbacks |
| `--pair-wide-batch` | Experimental 128-byte SIMD variant; requires at least one batching flag |
| `--schedule stationary` | Complete compact dot table, rather than output accumulator cache; affine only |
| `--fuse-width 4` | Fuse an affine hidden layer with a dense output in 1/4/8/16/32-neuron chunks; 0 disables fusion |
| `--indexed` | Indexed route variant in stationary scheduler |
| `--activation-bits 6,7,8` | Symmetric activation range (still stored int8), default 8; recalibrate/test accuracy |
| `--bits 4,8` | First layer INT4, second layer INT8; `4` or `8` applies to both |
| `--qat-epochs 8` | Weight STE fine-tuning after normal training; recommended for INT4 |
| `--cache-rows 0` | Direct kernel; no additional cache arrays |
| `--cache-rows 32`, `64`, `128` | Affine cache chunk; SRAM/compute tradeoff, choose a multiple of 32 |
| `--arm-dsp` | DSP-specific acceleration on supported little-endian ARM, scalar fallback elsewhere |
| `--seed 11` | Reproducible model initialization/training; fixed train split seed 42 when automatic |

Run `python -m seednet --help` for the live options. S3 batching only executes with `SEEDNET_ESP32S3_BATCH_DOT` and the Xtensa target; link the official aligned dot primitive when enabling `SEEDNET_ESP32S3_SIMD`. Wide and head paths passed the [99-profile on-device check](../benchmarks/performance_lab_esp32s3_report.md) for the tested models; verify parity on each new deployment. Compact table decoding was substantially slower on the physical board, so leave it off for latency-sensitive deployments unless your own measurements favor it. With the legacy tile model, cache can be `0` or the whole hidden width; affine supports output chunk sizes. Dense has no cache. Four-bit weights are packed in flash; activations remain INT8. Quantization-aware fine tuning is not a guarantee of higher heldout accuracy. See [architecture](architecture.md) and [benchmark report](../benchmarks/v12_report.md) for limitations.

## F. Bring it to an embedded target

Follow the [Arduino / ESP32 deployment guide](hardware.md). In a C/C++ program, include `brain.h` and supply `int8_t input[SEEDNET_INPUTS]`, `int32_t logits[SEEDNET_OUTPUTS]`. Convert input with the training preprocessing plus `SEEDNET_INPUT_SCALE`; clip and round to `[-SEEDNET_INPUT_QMAX, SEEDNET_INPUT_QMAX]` (127 for legacy INT8 headers). The model returns logits, not softmax probabilities. Use argmax to choose a class. A generated model header should be built into one translation unit to avoid duplicate static constant arrays.

## G. Reproduce the research and tests

```bash
python -m unittest discover -v
# Two classification benchmarks on a 12k-train, 10k-test protocol:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.affine_eval --dataset fashion
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.affine_eval --dataset mnist
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.qat_eval --dataset fashion
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.qat_eval --dataset mnist
```

Fashion/MNIST datasets download into `.data/` with checksums verified. The optional ARM instructions are in the [benchmark report](../benchmarks/v12_report.md). A rerun overwrites the corresponding local CSV; use `--out new_filename.csv` to preserve the published data. Native timing depends on host CPU, compiler and load. On a constrained board, measure flash, stack/SRAM, real latency and energy separately; functional emulation is not a board measurement.

## Exact paired-tile scheduler (INT8)

The `pair` scheduler is a generalized implementation of the fast paired route idea from the ESP32-S3 benchmark. It requires a two-term affine INT8 hidden layer and a dense INT8 output layer. The exported C returns exact INT32 logits; explicit route storage is included in `model_data_bytes`.

```bash
seednet --model affine --hidden 64 --pools 256,dense --terms 2 \
  --block 32 --bits 8 --schedule pair --epochs 20 --out build/pair
cc -std=c99 -O2 build/pair/smoke.c -o build/pair/smoke
./build/pair/smoke
```

By default the export uses portable C99. To opt in to the ESP32-S3 SIMD dot primitive, compile with `SEEDNET_ESP32S3_SIMD` on a supported Xtensa S3 target and link the official ESP-NN v1.6.0 aligned dot implementation. The generated kernel checks address alignment and length at runtime and falls back to scalar C if the SIMD path is not valid. The general exporter has native parity checks across multiple tasks and shapes; physical performance for arbitrary user models remains to be measured. See [the compact hardware benchmark](../examples/espnn_compact/README.md).

From Python:

```python
from seednet import AffineNetwork, IntegerModel, export_pair, pair_memory_report
# x_train and y_train are your finite features and integer class IDs.
model = AffineNetwork([x_train.shape[1], 64, num_classes],
                      [256, None], terms=2, seed=11, block=32)
model.train(x_train, y_train, epochs=20)
integer_model = IntegerModel(model, x_train[:2048], weight_bits=8)
export_pair(integer_model, "brain.h", esp32s3=True)
print(pair_memory_report(integer_model))
```

### Choose an exact execution schedule

All three Pair strategies preserve the same learned network and integer logits. The original `table` remains the default. Try `stream` to bound the number of simultaneous pair arrays, or `direct` to compile routes into instructions rather than storing a routing array. For example:

```bash
seednet --model affine --hidden 64 --pools 256,dense --terms 2 \
  --block 32 --bits 8 --schedule pair --pair-strategy direct --epochs 20 --out build/direct
cc -std=c99 -O2 build/direct/smoke.c -o build/direct/smoke
./build/direct/smoke
```

The `--pair-unroll 4` or `8` option explicitly unrolls supported hidden loops (it has no effect on direct, already fully specialized). `model_info.json` accounts for the stored route bytes; direct routes in instructions can increase code size. Always measure linked image and stack separately.

Python supports `export_pair(..., esp32s3=True, strategy="stream", unroll=4)` and `pair_memory_report(..., strategy="stream")`. For an **experimental** S3-only dictionary-dot kernel, `export_pair(..., esp32s3=True, batch=True, unroll=8)` generates an optional path. Enable it **only on ESP32-S3** with `SEEDNET_ESP32S3_BATCH_DOT` alongside `SEEDNET_ESP32S3_SIMD` and the official ESP-NN dot primitive. It reuses aligned input vectors across dictionary rows for 16-, 32- and 64-byte chunks, and falls back when unsupported. It has been cross-compiled; physical parity and performance are pending. See the [Speed Lab report](../benchmarks/pair_schedule_report.md).
