# SeedNet v1.1 — signed tiles, reuse and Cortex-M DSP

## Executive result

The most important v1.0 limitation was execution cost. A new counter-hashed signed tile representation and two execution strategies substantially reduce that cost **at the same stored model-data budget**. On Fashion-MNIST, the 32-wide hybrid tile model has 2,864 bytes of parameters and 83.84% mean accuracy, the same rounded figures as v1.0. Its direct DSP kernel takes 116,101 instructions on the first input in Cortex-M4 functional emulation, versus 354,739 for v1.0 (3.06× fewer), with kernel stack high-water 176 B vs 164 B. With dot-product caching and DSP, it takes 43,908 instructions (8.08× fewer), but stack rises to 820 B. This is a new trained representation, not a lossless conversion of a v1.0 model.

## Representation

Split each output row into tiles of B adjacent input positions (`B` = 2, 4, 8, 16, 32). A short final tile uses its true width. A deterministic 32-bit counter hash of the seed, row, tile and term selects an **aligned** dictionary vector from `pool_size / B` possibilities and a common sign for the entire vector. No stored tile index or expanded weights. Shared gradients update the learned codebook. Unlike v1.0's per-lane signs and sliding pool addresses, tiles are contiguous and can be evaluated as dot products. The hash is random access, so dot evaluation order can be changed without changing the model.

```
r = hash(seed, ((row * ntiles + tile) * terms + term))
base = (r & (pool_size / B - 1)) * B
acc[row] += sign(r) * dot(pool[base:base + width], input[tile*B:tile*B + width])
```

This is related to existing structured weight sharing and codebook compression, not a claim of invention of codebook dot-product lookup. See the [v1.0 related work](../README.md#related-work-and-novelty), and the [ICCV product quantization paper](https://openaccess.thecvf.com/content_ICCV_2013/papers/Ge_Optimized_Product_Quantization_2013_ICCV_paper.pdf) for established use of precomputed lookup costs in a different setting.

- **Direct** (default): reconstruct and dot one tile at a time; no extra cache arrays. `tile_specialized=True` explicitly specializes full tiles (used for portable ARM comparisons).
- **Cached** (`tile_cache=True`): for each input tile, compute every dictionary tile dot once, then hash to reuse it across output rows. Requires `4*(outputs + dictionary_tiles)` temporary bytes for accumulator and dot arrays at a tiled layer. The header reports the maximum of these arrays across layers; actual stack includes frames, activations, etc. For Fashion B=32: 640 B extra declared scratch. C outputs match the Python integer reference exactly in both modes. Cache is optional, not automatically selected, because it can be worse for a tiny SRAM budget or a large dictionary.
- **ARM DSP** (`arm_dsp=True`): on little-endian ARM with `__ARM_FEATURE_DSP` and GCC/Clang, `SXTB16` and `SMLAD` compute paired signed INT8 products via halfwords. Uses defined `__builtin_memcpy` into 32-bit values (no misaligned pointer casts); full tiles use the DSP path, partial tails use scalar C. Non-DSP builds use a portable scalar specialization. No floating-point operation executes in the integer kernel. Instruction counts below are actual executed instructions in an emulator, not estimates of board cycles.
- **Unrolled v1.0** (`unroll=True`): an exact alternative for the old aligned generator, retained as an experimental opt-in; it did not consistently accelerate host performance. The default v1.0 path remains unchanged.

## Native host results (portable C, three training seeds)

| Dataset/model | Mean accuracy | Model data B | Direct median µs | Cached median µs |
|---|---:|---:|---:|---:|
| Digits v1.0 | 97.63% | 1,844 | 15.28 | — |
| Digits tile4 | 97.26% | 1,844 | 11.59 | 7.19 |
| Digits tile8 | 97.26% | 1,844 | 9.22 | 5.10 |
| Digits tile16 | 97.78% | 1,844 | 8.37 | 3.10 |
| Digits tile32 | 96.59% | 1,844 | 1.73 | 0.87 |
| Fashion v1.0 | 83.84% | 2,864 | 45.13 | — |
| Fashion tile4 | 83.75% | 2,864 | 30.24 | 17.36 |
| Fashion tile8 | 83.91% | 2,864 | 13.02 | 11.44 |
| Fashion tile16 | 83.87% | 2,864 | 6.30 | 3.85 |
| Fashion tile32 | 83.84% | 2,864 | 4.42 | 2.01 |

The Fashion direct and cached paths are about 10.2× and 22.5× faster in these native host medians, respectively. These speedups are not Cortex-M timing estimates. The unchanged dense32 INT8 v1.0 result was 0.49 µs in the earlier run, so dense inference remains much faster on x86; the new kernels close part of the gap. ARM measurements are a separate deterministic execution-work comparison.

## ARM results (Zig Cortex-M4, `-Os`, seed 11)

| Dataset/model | Kernel | First-input instructions | Kernel stack B | Linked text + rodata B |
|---|---|---:|---:|---:|
| Digits v1.0 | original | 132,446 | 164 | 2,110 |
| Digits tile16 | direct | 70,062 | 176 | 2,150 |
| Digits tile16 | direct DSP | 44,575 | 176 | 2,224 |
| Digits tile16 | cache DSP | 31,479 | 944 | 2,346 |
| Fashion v1.0 | original | 354,739 | 164 | 3,088 |
| Fashion tile32 | direct | 192,475 | 176 | 3,182 |
| Fashion tile32 | direct DSP | 116,101 | 176 | 3,202 |
| Fashion tile32 | cache | 63,889 | 816 | 3,256 |
| Fashion tile32 | cache DSP | 43,908 | 820 | 3,284 |
| Fashion dense32 (v1.0 control) | dense | 40,171 | 60 | 6,934 |

Fashion tile32 cache DSP is within 9.3% of the dense32 reference's first-input instruction count with 57.66% less stored model data and 52.64% smaller linked kernel text+constants, at the cost of 760 additional observed stack bytes and 0.23 percentage points lower measured mean accuracy. **Separate flash and SRAM budgets matter**: not every MCU can accommodate the cache. For severely RAM-constrained devices use the direct DSP path; it cuts v1.0's instructions by 67.27% and raises observed stack by only 12 bytes. The conventional control is ordinary C, not a CMSIS-NN optimized kernel. We do not claim throughput superiority on physical hardware.

Digits tile16 direct DSP cuts instructions 66.34% at 1,844 parameter bytes and 97.78% mean accuracy (v1.0 97.63%). Tile32 obtains higher speed but 96.59% accuracy, so tile16 is the preferred accuracy/compute compromise for digits.

## Validation and reproduction

- Training, split, epochs, calibration and three seeds match [v1.0](validation.md). 30 training runs across both datasets, 60 native kernel/seed comparisons with exact integer logit parity on all held-out samples. Each tile representation is retrained. The portable direct and cache branches are exact alternative evaluations of the same trained tile model.
- ARM 22 kernel/model combinations: all 450 Digits test inputs per Digits kernel and first 256 Fashion test inputs per Fashion kernel. **7,766 sample-level predictions (77,660 logits)** matched the NumPy integer reference exactly; first sample instruction and stack count. Same target and compiler as v1.0; no physical timing, energy, board SDK or whole-firmware footprint measurements. Same held-out sets as v1.0, exploratory architecture sweep, not a new independent test set or a significance claim.
- Replicate the host comparisons and ARM results from repository root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m benchmarks.tile_eval --dataset digits
python -m benchmarks.tile_eval --dataset fashion
pip install -r requirements-arm.txt
ZIG=$(python -c 'import ziglang; from pathlib import Path; print(Path(ziglang.__file__).parent / "zig")')
python -m benchmarks.tile_arm --zig "$ZIG"
python -m benchmarks.tile_demo
cc -std=c99 -O3 examples/tile_demo.c -o tile-demo && ./tile-demo
```

Raw data: [Digits](tile_digits_v11.csv), [Fashion](tile_fashion_v11.csv), [ARM](tile_arm_v11.csv). Native timings are batch medians on Linux x86-64, subject to host load; ARM instructions provide a separate deterministic measure of execution work, not time.

## Usage

```python
from seednet import Network, IntegerModel, export_integer
net = Network([196, 128, 10], buckets=[1024, None], terms=1,
              seed=11, block=32, tile=True)
net.train(x_train, y_train, epochs=20, batch=128, seed=11)
model = IntegerModel(net, x_train[:2048])
export_integer(model, 'brain.h', arm_dsp=True)  # low-scratch path
export_integer(model, 'brain_cached.h', tile_cache=True, arm_dsp=True)
```

The `tile=True` models need the integer exporter; float `export()` deliberately raises rather than silently using an incompatible mapping. Old API and original v1.0 examples remain available. On a non-ARM CPU the generated DSP header uses the portable scalar code automatically. Header `SEEDNET_TILE_SCRATCH_BYTES` distinguishes additional cache scratch from intermediate activation bytes; it is not the whole stack. Arduino tile demo uses the direct DSP-eligible header with portable fallback; physical board upload and timing are still pending.
