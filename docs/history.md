# Historical experiment archive

The following README records the v1.1 and earlier results. See the [current home page](../README.md) for the latest API and guide.

# SeedNet
**Procedurally reconstructed neural weights for small devices**

Research toolkit (v1.1). SeedNet trains a much smaller parameter pool rather than storing every connection's weight, then regenerates weight assignments during C inference. This is a memory/compute tradeoff, not a way to recover arbitrary trained weights from a seed. A seed is an address/sign generator, not the learned knowledge.

## v1.1: faster inference with signed tiles and Cortex-M DSP

SeedNet now supports a counter-hashed dictionary of signed, aligned weight tiles. Instead of regenerating a sign per weight, it selects a contiguous tile, calculates a dot product, then applies one sign. An optional cache reuses dot products across output neurons. An optional Cortex-M DSP path uses paired signed multiply-accumulates, with a portable fallback on other devices.

**Fashion-MNIST (32-wide hybrid): 2,864 B of model data, 83.84% mean accuracy, unchanged at two decimals from v1.0.** In Cortex-M4 functional emulation, first-input instructions:

| Kernel | Instructions | Stack high-water |
|---|---:|---:|
| SeedNet v1.0 | 354,739 | 164 B |
| v1.1 direct DSP | 116,101 | 176 B |
| v1.1 cached DSP | 43,908 | 820 B |
| Dense32 INT8 v1.0 control | 40,171 | 60 B |

Native x86 portable C latency drops from 45.13 µs to 4.42 µs direct and 2.01 µs cached (10.2× / 22.5× in these host observations). The direct DSP variant executes 3.06× fewer instructions than v1.0, with only 12 B more observed kernel stack. Cached DSP achieves 8.08× fewer instructions, approaching the ordinary dense32 control while retaining 57.66% less stored model data and 52.64% smaller linked kernel code+constants. The extra stack is a genuine tradeoff. This is not a physical-board latency or energy claim. All 7,766 sample-level ARM comparisons were exact. The new tile16 Digits model also reaches 97.78% mean accuracy, with 1,844 B of parameters and 2.97× fewer instructions in direct DSP than v1.0.

**[Full v1.1 report, implementation and reproduction](../benchmarks/tile_report.md)** · [ARM measurements](../benchmarks/tile_arm_v11.csv) · [Digits](../benchmarks/tile_digits_v11.csv) · [Fashion](../benchmarks/tile_fashion_v11.csv)

Try the new classifier:

```sh
cc -std=c99 -O3 examples/tile_demo.c -o tile-demo
./tile-demo
```

The [new Arduino sketch](../examples/arduino_tiles/) uses the trained tile16 model and automatically selects the ARM DSP path when supported. On ESP32 or other platforms it uses the portable integer fallback. Use `Network(..., block=16, tile=True)` and `export_integer(model, "brain.h", arm_dsp=True)`; add `tile_cache=True` for the extra-SRAM mode. See the report for the exact API and limitations.

## v1.0: concrete results and a runnable integer demo

**Result:** replacing explicit weights with a deterministic learned parameter pool is viable for reducing stored model data. It does **not** generally beat conventional quantization or a smaller network in speed or total working memory. In the new independent Fashion-MNIST experiment, a hybrid model (procedural first layer, ordinary dense output) gives a useful data/accuracy tradeoff against carefully matched dense INT8 controls.

| Dataset / model (all integer inference) | Model data | Mean accuracy | Host latency |
|---|---:|---:|---:|
| Digits dense128 | 10,028 B | 98.44% | 0.99 µs |
| Digits dense22 | 1,760 B | 97.19% | 0.11 µs |
| Digits dense40 | 3,164 B | 97.78% | 0.22 µs |
| Digits SeedNet4, 1,280 pooled weights | 1,844 B | 97.63% | 14.80 µs |
| Fashion dense8 | 1,724 B | 81.62% | 0.13 µs |
| Fashion SeedNet4, 1,152 pooled weights | 1,716 B | 82.24% | 41.53 µs |
| Fashion dense13 | 2,774 B | 82.93% | 0.29 µs |
| Fashion dense16 | 3,404 B | 83.09% | 0.30 µs |
| Fashion dense32 | 6,764 B | 84.07% | 0.49 µs |
| Fashion dense128 | 26,924 B | 85.03% | 2.59 µs |
| Fashion hybrid4, 1,024 pooled first-layer weights | 2,864 B | 83.84% | 45.18 µs |

![Fashion-MNIST accuracy versus model data bytes](../benchmarks/fashion_tradeoff.svg)

- The Fashion hybrid reduces model data **89.36%** versus the dense128 architecture (1.19 percentage-point accuracy loss), and **57.66%** versus dense32 (0.23 point loss). It beats dense16 by 0.75 points while using 15.86% less model data. The near-matched dense13 uses 90 B less but scores 0.91 points lower. These are exploratory means of three seeds, not a significance claim.
- Direct INT8 vs INT8 controls matter: the first fully pooled model at 1,716 B is only modestly more accurate than dense8 at 1,724 B. The hybrid needs substantially more arithmetic and temporary activation storage: 128 B vs 32 B for dense32. Host latency is about 92 times greater than dense32; these are x86 C timings, not board timings.
- **ARM demonstration:** real Cortex-M4 Thumb machine code was linked and executed in Unicorn: all 2,630 sample-level predictions had exactly equal INT32 logits to the Python reference. For Fashion hybrid, linked kernel `.text` + `.rodata` is 3,088 B vs 6,934 B for dense32 (55.47% smaller). The first sample executed 354,739 instructions vs 40,171; kernel stack high-water 164 vs 60 B. This is a functional emulator, not a physical board or a cycle-accurate speed/energy measurement. Cross-compilation to Cortex-M0 also succeeded at object level.

See the complete [v1.0 experiment report](../benchmarks/validation.md), [raw integer results (digits)](../benchmarks/integer_digits.csv), [Fashion-MNIST results](../benchmarks/integer_fashion.csv), [ARM emulation results](../benchmarks/arm_emulation.csv), and [ARM object footprint](../benchmarks/integer_footprint.csv).

### Run the actual classifier (no Python needed)

```sh
cc -std=c99 -O3 examples/integer_demo.c -o seednet-demo
./seednet-demo
```

This runs a trained procedural digit classifier on the first ten fixed held-out images (not selected for correctness). The committed model classified 10/10 correctly and matched the integer reference. For the full generalization result use the 450-image benchmark above, not the ten-sample demo. The [Arduino integer sketch](../examples/arduino_integer/) contains the same trained model and inputs; open its `.ino` file in the Arduino IDE for a 32-bit board (e.g. ESP32), flash it and open Serial Monitor at 115200 baud. It reports classifications, host parity and actual device timing; physical-board validation remains to be done.

### Integer training/export API

```python
from seednet import Network, IntegerModel, export_integer
net = Network([64, 128, 10], buckets=[1024, 256], terms=1, seed=11, block=4)
net.train(x_train, y_train, epochs=80, batch=128, seed=11)
model = IntegerModel(net, x_train[:2048]) # calibration: train only
q = model.quantize_input(x_test)
pred = model.predict_int(q).argmax(1)
export_integer(model, "brain.h")
```

The C interface is `seednet_predict_int8(const int8_t *input, int32_t *output)`. Quantize inputs to symmetric `[-127,127]` using the input scale in the header; the returned logits share the output scale and can be compared directly by argmax. Hidden activations are INT8; accumulator and bias INT32; requantization uses a fixed Q24 multiplier and an INT64 intermediate. No FP operations or expanded weight matrices are used by the integer kernel. On AVR or other unusual memory architectures, port the placement/read of constants appropriately; no claim of AVR compatibility is made.

## How it works

For a fully connected layer of shape (m × n), we define
```
W[j,k] = sum_s sign(j,k,s) * pool[index(j,k,s)]
y[j]   = bias[j] + sum_k W[j,k] * x[k]
```
The indices and signs are generated in deterministic row-major order by unsigned 32-bit xorshift, with a different nonzero seed per layer. A power-of-two pool size allows a mask instead of modulo. Each connection uses either one or two independently generated draws with replacement (not independent learned weights). Repeated addresses share gradients during training. Biases remain independent. ReLU is used in each hidden layer; the final layer returns logits.

Python caches the generated index/sign maps and materializes matrices during training for speed. The C99 exporter instead walks the generator during inference: **no expanded weight matrix, index table, malloc, or ML library**. Only constant parameter pools, biases, optional scales, small scalar state and hidden activations. The original `export()` supports weight-only INT8 quantization (FP32 bias, activations and arithmetic); the v1.0 `export_integer()` above provides integer-only inference.

## Quick start

Python 3.10+ and a C99 compiler. From the repository directory:
```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.run
python -m benchmarks.summarize
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.optimize
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.footprint
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.blockwise
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.fastblocks
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.export_example
```

These legacy v0.1–v0.2 benchmarks use the bundled scikit-learn digits dataset; no network needed after dependencies are installed. For v1.0 integer and Fashion-MNIST benchmarks, follow the validation report. Run time depends on CPU. The CSVs and environment metadata are committed; a rerun overwrites the corresponding output. For a first fast check, use `python -m unittest discover -v`.

### Train and export from your own data
```python
from seednet import Network, export
# x: float32 NumPy array [samples, 64], y: integer class IDs [samples]
model = Network([64, 128, 10], buckets=[512, 128], terms=2, seed=11)
model.train(x, y, epochs=80, seed=11)
logits = model.predict(x)
export(model, "brain.h", quant=True)
```
Choose input normalization and class mapping consistently. Dense control: use `buckets=None`. For the generated model, bucket counts must be powers of two. Use `branchless=True` to try alternative sign arithmetic; it is not the default (see results).

C or Arduino/ESP32:
```c
#include "brain.h"
float input[SEEDNET_INPUTS];  /* fill with normalized features */
float output[SEEDNET_OUTPUTS];
void infer(void) { seednet_predict(input, output); }
```
The generated header is self-contained. Input and output must not alias. `examples/arduino/` supplies a trained example header and timing sketch, with zero input only to exercise the API (not a meaningful image classification or a board-validated result).

## Evidence, not just compression ratio

Protocol: 1,797 grayscale 8×8 handwritten digit images, 1,347 training and 450 held-out test images, stratified fixed split (42). Three initialization/training seeds (11, 22, 33), 80 epochs, batch size 64, Adam learning rate .003. Same protocol for each architecture; no test-set tuning or selection of the best seed in the reported mean. No separate validation-based hyperparameter search. The same trained model is then exported both FP32 and weight-only INT8 and checked against NumPy inference on every test item. Timing uses C with `-O3 -ffp-contract=off`, five repeated batches, then median per seed and across seeds. These are native Linux x86-64 timings, not MCU performance.

| Comparison | Model data | Accuracy mean | Median C latency |
|---|---:|---:|---:|
| Dense 64→128→10 FP32 | 38,440 B | 98.44% | 5.87 µs |
| Dense 64→10→10 FP32 | 3,040 B | 96.15% | 0.43 µs |
| SeedNet 640 pool, two draws, FP32 | 3,120 B | 96.96% | 46.71 µs |
| Dense 64→14→10 INT8 weights | 1,140 B | 96.81% | 0.88 µs |
| SeedNet 640 pool, two draws, INT8 weights | 1,208 B | 96.74% | 51.23 µs |
| Dense 64→40→10 INT8 weights | 3,168 B | 97.63% | 2.57 µs |

See [all cases and SD](../benchmarks/summary.md), [raw CSV](../benchmarks/results.csv), and [environment metadata](../benchmarks/results.json). Both terms and pool sizes are compared, including 320 buckets. Small dense controls are important:
- At the same virtual architecture, the two-draw FP32 model reduces stored model data **12.32× (91.88%)** and loses 1.48 percentage points.
- Against dense FP32 of similar stored size, it gains 0.81 points, but is much slower and uses 512 B of hidden activation storage vs 40 B.
- Against roughly matched dense weight-INT8, SeedNet is not superior: dense14 has both slightly higher measured accuracy and lower data size, latency and activation storage. At ~3 KB, dense40 INT8 is also stronger. This is a negative result for the present implementation, not evidence that no generator can ever be useful.

"Model data bytes" counts raw pools/dense weights, FP32 bias, quantization scales (4 B each) and a 4-byte seed per procedural layer; not the linked binary or peak RAM. Data may be in flash, alignment and placement vary. "Hidden activation bytes" sums declared intermediate arrays; input/output, call frame, registers, libraries and allocator/buffers are excluded. [Footprint CSV](../benchmarks/footprint.csv) measures native GCC -Os object .text/.rodata section sizes and a compiler stack estimate, not actual MCU flash/peak RAM. [Optimization CSV](../benchmarks/optimization.csv) compares branch-based vs arithmetic sign generation on the exact same models; arithmetic did not reliably improve speed, so the simpler default stays. Host timing can vary with CPU load; don't extrapolate to ESP32.

For example, the standalone x86 object (seed 11, -Os) has 38,464 B of read-only data and 195 B of text for dense128 FP32, versus 3,152 B and 367 B for two-draw SeedNet FP32. For dense14 weight-INT8 it is 1,192 B and 199 B, versus 1,240 B and 403 B for two-draw SeedNet INT8. The compiler stack report is only a per-function estimate, not the total stack high-water mark.

The scientific question is whether *procedural representation* yields a better accuracy/memory/compute Pareto frontier than quantization or a smaller dense model. Current data do not establish that. The subsequent v0.2 and v1.0 sections address locality-aware/blockwise assignment, integer dense baselines and an independent dataset; physical-board measurements remain open. Do not equate pool size with number of independent connections.

## v0.2: amortize the generator over a block

Instead of drawing a PRNG word for each connection, `block=4,8,16` draws a word per consecutive block per term. The lower bits select the initial pool address; the lane offsets select consecutive addresses modulo pool size; distinct high bits determine signs. Blocks follow the flattened row-major connection order. No persistent index table or extra learned coefficients are required. The C fast path moves the PRNG draw outside the inner loop where input widths are divisible by the block size; nonaligned layers keep the generic exact generator. This is related to locality-aware hashing (ROAST), not a claim of novel weight sharing.

```python
model = Network([64, 128, 10], buckets=[512, 128], terms=1, seed=11, block=4)
model.train(x, y, epochs=80, seed=11)
export(model, "brain.h", quant=True, fast_blocks=True)
```

The [blockwise raw sweep](../benchmarks/blockwise.csv) covers four sizes, two term counts, three seeds, two precisions (48 results). The [paired loop experiment](../benchmarks/fastblocks.csv) uses the same weights in both C variants (36 measurements). Both checked C logits against NumPy; below, accuracy comes from the blockwise sweep, and latency comes from the paired C timings. All methods use the same fixed split, so this is exploratory development, not independent validation of a selected winner.

| Block / terms | Data bytes (weight-INT8) | Mean accuracy | Generic C median µs | Aligned C median µs |
|---|---:|---:|---:|---:|
| 4 / 1 | 1,208 | 97.11% | 16.65 | 10.87 |
| 8 / 1 | 1,208 | 96.44% | 17.91 | 10.09 |
| 16 / 1 | 1,208 | 95.78% | 17.85 | 10.51 |

For FP32, 4/1 had 96.96% mean accuracy and an aligned median 9.75 µs, versus 46.71 µs for the original two-term model at the same 3,120 B and 96.96% accuracy. For weight-INT8 the 4/1 fast path improves over the original two-term result (51.23 to 10.87 µs, approximately 4.7×), while increasing the measured mean accuracy from 96.74% to 97.11%. It still trails small dense INT8 in latency and SRAM. These are native CPU observations, not proof of performance on a microcontroller or of statistical superiority. The comparison to dense INT8 above uses weight-only FP32 arithmetic; v1.0 above adds fully integer dense controls, a new dataset and linked ARM kernel measurements. Physical-board measurements remain open.

## Related work and novelty

Weight sharing is established research, not a new invention. This implementation is an educational and experimental platform with a portable exporter and reproducible matched-budget controls:
- Chen et al., [Compressing Neural Networks with the Hashing Trick (HashedNets)](https://proceedings.mlr.press/v37/chenc15.html), ICML 2015.
- Desai et al., [Hardware-Aware Compression with Random Operation Access Specific Tile (ROAST) Hashing](https://proceedings.mlr.press/v202/desai23b.html), ICML 2023.
- [Bit-serial Weight Pools](https://proceedings.mlsys.org/paper_files/paper/2022/hash/b6856f264cd38f1d8f01d7769be62444-Abstract.html), MLSys 2022.
- Ha et al., [HyperNetworks](https://arxiv.org/abs/1609.09106), ICLR 2017, a related but distinct approach.

## Status / limitations
- Reproducible research toolkit; two datasets and three random seeds, not a production library.
- Native C and integer parity tested, ARM Cortex-M4 machine code verified in functional emulation; no physical board available, Arduino example not flashed; no physical energy or full firmware memory measurement.
- Uses 32-bit seeds and, for the legacy float export only, 32-bit float; check compiler/ABI, linker placement of constants in flash, and stack space (especially AVR) on your board.
- It is not a language model, a general weight decompressor or a guarantee of savings; never apply results from this network directly to an LLM.

MIT licensed. Contributions and experiments welcome.
