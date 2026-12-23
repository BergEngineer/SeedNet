# SeedNet
**Procedurally reconstructed neural weights for small devices**

Research prototype (v0.2). SeedNet trains a much smaller parameter pool rather than storing every connection's weight, then regenerates weight assignments during C inference. This is a memory/compute tradeoff, not a way to recover arbitrary trained weights from a seed. A seed is an address/sign generator, not the learned knowledge.

## How it works

For a fully connected layer of shape (m × n), we define
```
W[j,k] = sum_s sign(j,k,s) * pool[index(j,k,s)]
y[j]   = bias[j] + sum_k W[j,k] * x[k]
```
The indices and signs are generated in deterministic row-major order by unsigned 32-bit xorshift, with a different nonzero seed per layer. A power-of-two pool size allows a mask instead of modulo. Each connection uses either one or two independently generated draws with replacement (not independent learned weights). Repeated addresses share gradients during training. Biases remain independent. ReLU is used in each hidden layer; the final layer returns logits.

Python caches the generated index/sign maps and materializes matrices during training for speed. The C99 exporter instead walks the generator during inference: **no expanded weight matrix, index table, malloc, or ML library**. Only constant parameter pools, biases, optional scales, small scalar state and hidden activations. It supports symmetric signed 8-bit **weight-only** post-training quantization (FP32 bias, activations and arithmetic). It does not claim integer-only inference.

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

All benchmarks use the bundled scikit-learn digits dataset; no network needed after dependencies are installed. Run time depends on CPU. The CSVs and environment metadata are committed; a rerun overwrites the corresponding output. For a first fast check, use `python -m unittest discover -v`.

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

See [all cases and SD](benchmarks/summary.md), [raw CSV](benchmarks/results.csv), and [environment metadata](benchmarks/results.json). Both terms and pool sizes are compared, including 320 buckets. Small dense controls are important:
- At the same virtual architecture, the two-draw FP32 model reduces stored model data **12.32× (91.88%)** and loses 1.48 percentage points.
- Against dense FP32 of similar stored size, it gains 0.81 points, but is much slower and uses 512 B of hidden activation storage vs 40 B.
- Against roughly matched dense weight-INT8, SeedNet is not superior: dense14 has both slightly higher measured accuracy and lower data size, latency and activation storage. At ~3 KB, dense40 INT8 is also stronger. This is a negative result for the present implementation, not evidence that no generator can ever be useful.

"Model data bytes" counts raw pools/dense weights, FP32 bias, quantization scales (4 B each) and a 4-byte seed per procedural layer; not the linked binary or peak RAM. Data may be in flash, alignment and placement vary. "Hidden activation bytes" sums declared intermediate arrays; input/output, call frame, registers, libraries and allocator/buffers are excluded. [Footprint CSV](benchmarks/footprint.csv) measures native GCC -Os object .text/.rodata section sizes and a compiler stack estimate, not actual MCU flash/peak RAM. [Optimization CSV](benchmarks/optimization.csv) compares branch-based vs arithmetic sign generation on the exact same models; arithmetic did not reliably improve speed, so the simpler default stays. Host timing can vary with CPU load; don't extrapolate to ESP32.

For example, the standalone x86 object (seed 11, -Os) has 38,464 B of read-only data and 195 B of text for dense128 FP32, versus 3,152 B and 367 B for two-draw SeedNet FP32. For dense14 weight-INT8 it is 1,192 B and 199 B, versus 1,240 B and 403 B for two-draw SeedNet INT8. The compiler stack report is only a per-function estimate, not the total stack high-water mark.

The scientific question is whether *procedural representation* yields a better accuracy/memory/compute Pareto frontier than quantization or a smaller dense model. Current data do not establish that. A next experiment is locality-aware/blockwise assignment and actual board measurements with fully integer quantized dense baselines, independent data sets and measured peak SRAM, flash, latency and energy. Do not equate pool size with number of independent connections.

## v0.2: amortize the generator over a block

Instead of drawing a PRNG word for each connection, `block=4,8,16` draws a word per consecutive block per term. The lower bits select the initial pool address; the lane offsets select consecutive addresses modulo pool size; distinct high bits determine signs. Blocks follow the flattened row-major connection order. No persistent index table or extra learned coefficients are required. The C fast path moves the PRNG draw outside the inner loop where input widths are divisible by the block size; nonaligned layers keep the generic exact generator. This is related to locality-aware hashing (ROAST), not a claim of novel weight sharing.

```python
model = Network([64, 128, 10], buckets=[512, 128], terms=1, seed=11, block=4)
model.train(x, y, epochs=80, seed=11)
export(model, "brain.h", quant=True, fast_blocks=True)
```

The [blockwise raw sweep](benchmarks/blockwise.csv) covers four sizes, two term counts, three seeds, two precisions (48 results). The [paired loop experiment](benchmarks/fastblocks.csv) uses the same weights in both C variants (36 measurements). Both checked C logits against NumPy; below, accuracy comes from the blockwise sweep, and latency comes from the paired C timings. All methods use the same fixed split, so this is exploratory development, not independent validation of a selected winner.

| Block / terms | Data bytes (weight-INT8) | Mean accuracy | Generic C median µs | Aligned C median µs |
|---|---:|---:|---:|---:|
| 4 / 1 | 1,208 | 97.11% | 16.65 | 10.87 |
| 8 / 1 | 1,208 | 96.44% | 17.91 | 10.09 |
| 16 / 1 | 1,208 | 95.78% | 17.85 | 10.51 |

For FP32, 4/1 had 96.96% mean accuracy and an aligned median 9.75 µs, versus 46.71 µs for the original two-term model at the same 3,120 B and 96.96% accuracy. For weight-INT8 the 4/1 fast path improves over the original two-term result (51.23 to 10.87 µs, approximately 4.7×), while increasing the measured mean accuracy from 96.74% to 97.11%. It still trails small dense INT8 in latency and SRAM. These are native CPU observations, not proof of performance on a microcontroller or of statistical superiority. The comparison to dense INT8 above uses weight-only FP32 arithmetic; a fully integer dense kernel is a necessary next baseline. Independent data/task validation, linked flash and physical-board measurements remain open.

## Related work and novelty

Weight sharing is established research, not a new invention. This implementation is an educational and experimental platform with a portable exporter and reproducible matched-budget controls:
- Chen et al., [Compressing Neural Networks with the Hashing Trick (HashedNets)](https://proceedings.mlr.press/v37/chenc15.html), ICML 2015.
- Desai et al., [Hardware-Aware Compression with Random Operation Access Specific Tile (ROAST) Hashing](https://proceedings.mlr.press/v202/desai23b.html), ICML 2023.
- [Bit-serial Weight Pools](https://proceedings.mlsys.org/paper_files/paper/2022/hash/b6856f264cd38f1d8f01d7769be62444-Abstract.html), MLSys 2022.
- Ha et al., [HyperNetworks](https://arxiv.org/abs/1609.09106), ICLR 2017, a related but distinct approach.

## Status / limitations
- Reproducible research prototype; single small dataset, fixed holdout, three random seeds, not a production library.
- Native C parity and host timings tested (six unit tests, including nonaligned and aligned block paths); no hardware board available, Arduino example not flashed; no energy or full firmware memory measurement.
- Uses 32-bit seeds and 32-bit float; check compiler/ABI, linker placement of constants in flash, and stack space (especially AVR) on your board.
- It is not a language model, a general weight decompressor or a guarantee of savings; never apply results from this network directly to an LLM.

MIT licensed. Contributions and experiments welcome.
