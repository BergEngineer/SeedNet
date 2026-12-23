# SeedNet v1.3: stationary lookup tables, fused inference, and subject-disjoint inertial sensor validation

## Executive result

The main v1.2 limitation was working RAM. Its cache stored an INT32 accumulator for every hidden neuron. v1.3 reverses the loop order: compute the small dictionary/input-tile dot-product table once, then stream hidden outputs. Optional exact layer fusion immediately consumes a few hidden activations into final class logits, eliminating the full hidden activation vector. Both schedules execute the **same quantized model** as v1.2; no retraining or approximate table is needed for schedule changes. The new evaluation also tests inertial time series from people not present in the training split, instead of only image classifiers.

### New practical result: UCI HAR activity recognition

All rows use the same official subject-disjoint data split and training budget. The mean is over three seeds; ARM instruction and stack observations use seed 11, first fixed test window. The optimized dense controls use Cortex-M DSP, and packed controls receive the same weight QAT. The compact profiles offer a real accuracy/storage/compute tradeoff, but **do not dominate every alternative in SRAM or physical time**.

| Model | Model bytes | Mean accuracy | First-input ARM instructions | Kernel stack |
|---|---:|---:|---:|---:|
| Dense9 INT8 | 1,846 | 72.44% | 5,146 | 52 B |
| Dense17 INT4 + QAT | 1,779 | 81.31% | 19,345 | 80 B |
| Dense 6→32 bottleneck INT8 | 1,720 | 77.06% | 5,105 | 80 B |
| Dense 8→32 bottleneck INT4 + QAT | 1,184 | 77.90% | 12,573 | 104 B |
| Dense32 INT8 | 6,492 | 84.30% | 18,039 | 68 B |
| Dense32 INT4 + QAT | 3,324 | 83.47% | 36,203 | 96 B |
| Dense64 INT8 | 12,956 | 85.91% | 35,974 | 100 B |
| SeedNet balanced mixed4/8, stationary indexed fuse4 | **1,568** | **84.45%** | **15,381** | 112 B |
| SeedNet fast INT8, stationary indexed fuse32 | 1,824 | 84.59% | 12,075 | 156 B |
| SeedNet tiny INT4, stationary indexed fuse16 | **1,184** | 83.68% | 19,915 | 148 B |
| SeedNet high-accuracy mixed32, stationary fuse16 | 1,824 | 85.16% | 51,688 | 544 B |

**Balanced profile vs dense32 INT8:** 75.85% less model data (1,568 vs 6,492 B), 14.73% fewer instructions (15,381 vs 18,039), +0.15 percentage points mean accuracy, but 44 B more observed kernel stack. Linked code + constants 2,306 vs 6,716 B (65.66% smaller), before firmware/runtime. Against the nearby dense17 INT4 control it uses 11.86% less model data, 20.49% fewer instructions and has +3.14 points higher observed mean accuracy, with 32 B more stack. The tiny fully packed profile matches the 1,184 B bottleneck control's stored size and has +5.78 points mean accuracy, but executes more instructions and consumes more stack. Small architecture controls matter; lower-byte dense models remain faster if the accuracy loss is acceptable.

**Fast profile vs dense32 INT8:** 71.90% less stored model data, 33.06% fewer instructions, +0.29 points in mean accuracy, with 88 B more stack. The v1.2 equivalent stored the full output accumulator and measured 708 B stack; stationary indexed fuse32 reduces that to 156 B with identical logits. We recommend the balanced profile for flash and SRAM; use fast for a higher compute budget tradeoff, and tiny only when flash is the limiting constraint.

The reported accuracy differences are exploratory seed means, not statistically significant guarantees, and the timing metrics are instruction counts from functional emulation, not physical cycles, elapsed time or energy. A physical firmware includes sensor preprocessing, input buffers, runtime, interrupts and other memory; those are not measured here.

## Exact scheduling improvement on prior benchmarks

On the exact same Fashion-MNIST fast128 two-term INT8 trained model as v1.2, with no change to weights, the indexed stationary fused32 schedule produces exactly the same logits for every test item. Compare first-input Cortex-M4 counts:

| Model/schedule | Stored model B | Instructions | Stack high-water |
|---|---:|---:|---:|
| Dense32 INT8 DSP + same QAT | 6,764 | 18,811 | 68 B |
| SeedNet v1.2 cache128 | 2,864 | 16,971 | 724 B |
| Stationary unfused, counted | 2,864 | 14,840 | 264 B |
| Stationary fused4, counted | 2,864 | 18,300 | 156 B |
| Stationary fused32, indexed | 2,864 | 15,874 | 188 B |

The indexed fused32 schedule reduces v1.2 stack by 74.03% and instructions by 6.46%, and compares to optimized dense with 57.66% less stored data, 15.61% fewer instructions, 0.46 percentage-point lower accuracy (84.13% vs 84.59% after equal QAT), and more working stack. The unfused table variant uses even fewer instructions at a somewhat larger stack cost. The mixed64 Fashion candidate also benefits: v1.2 748 B/29,773 instructions to stationary unfused 336 B/28,019, or fused4 232 B/31,467. Not all profiles benefit from stationary LUT: if the dictionary is large and many input tiles are needed, its complete table may cost more than a streamed cache. The INT4 affine32 experiments retain this negative result. Do not select the stationary schedule blindly.

## How the stationary kernel works

Let the input have N tiles and the dictionary K vectors. Instead of storing M output accumulators (`4*M` bytes), calculate `dot[k,t]` for each input tile k and dictionary vector t. The full table takes `N*K*4` bytes (or `N*K*2` when the signed 16-bit range is proved safe by `activation_qmax * max(sum(abs(tile_weights))) <= 32767`). This proof covers every allowed input including negative values under symmetric quantization. No lossy table compression is used; 16-bit storage is exact when selected. The code only calls the integer kernel with inputs within the documented symmetric range. For HAR small128 two-term model, N=2, K=4: the LUT is just 32 B for INT8 or 16 B for packed mixed weights within the measured bounds.

Each group of 32 outputs regenerates its route parameters from hashes. Counted mode increments a code index and shifts a sign mask; indexed mode recomputes code/sign from two words per route. Neither stores permanent routing. For the common small route count, the C compiler sees unrolled routes; for more than eight routes the implementation uses explicit arrays. Fusion supports one affine hidden layer followed by a dense head. With `fuse_width=4,8,16,32`, finish that many hidden activations, immediately apply their dense output contributions, and reuse the chunk. `fuse_width=1` transposes the dense output weights offline (same number of stored bytes) and adds each hidden neuron directly into output logits. Exact equivalence holds because the accumulator bound excludes overflow and integer addition order is safe. Total model bytes do not change between scheduling variants. Choose the fastest version satisfying the real stack budget; scalar fusion is not always faster.

The new scheduling strategy combines earlier seeded signed tiles with a compact per-input lookup table and exact producer/consumer fusion. Related ideas are established; [LUT-NN](https://arxiv.org/abs/2302.03213) uses centroid learning and lookup for approximate operators, while [MCUNetV2](https://proceedings.neurips.cc/paper/2021/hash/1371bccec2447b5aa6d96d2a540fb401-Abstract.html) studies memory-aware scheduling for CNNs. SeedNet's claimed contribution is the particular deterministic tile routing and exact integer scheduling implementation, not priority over all prior work. An independent literature review and comparison against optimized libraries and model families are required before claiming novelty or state of the art.

## Dataset and experiment protocol

- Fashion-MNIST and MNIST: exactly the v1.2 12,000/10,000 protocol, 20+8 epochs/QAT, fixed seed and input preprocessing. Each new schedule evaluates the same learned weights and reference logits. Native tests compare all 10k holdout items across 3 seeds; ARM tests use first 256 fixed held-out examples per compiled kernel.
- **New UCI Human Activity Recognition Using Smartphones** (Reyes-Ortiz, Anguita, Ghio, Oneto & Parra, 2013, [UCI dataset](https://doi.org/10.24432/C54S4K), CC BY 4.0). Official 7,352 training and 2,947 test windows from 21 and 9 disjoint subjects, respectively (verified no subject ID overlap). Six filtered inertial channels: `total_acc_x/y/z` and `body_gyro_x/y/z`. Each 128-sample window is reduced to 32 contiguous means per channel, concatenated channel-major, clipped to [-4,4] and divided by 4, producing 192 features. No test-derived feature normalization. Windowing/filtering/feature cost is excluded equally for all classifiers. No synthetic test data and no subject overlap. This is classification of provided pre-windowed signals, not measured streaming live-sensor performance.
- HAR: 40 initial epochs + 8 weight-STE fine-tune epochs, batch128, Adam .003 then .001, seeds 11,22,33; calibration training only. 6 classes. The baseline uses both dense INT8 and packed INT4, including matched-budget dense9/dense17 and deeper compact bottleneck models. All modes of a model use the same trained weights. Accuracy and balanced accuracy from all 2,947 official test windows. No hyperparameter search on a separate validation set, so exploratory comparisons are not confirmatory. HAR mixed/tiny profiles fine-tuned with same epochs as dense; lower activation range calibrated separately. Exact native C parity on every tested window, exact emulated ARM parity first 256 fixed windows per kernel.
- ARM target is Cortex-M4 Thumb (`zig cc`, -Os, Zig 0.17.1, Unicorn 2.1.4) identical to v1.2, DSP paths enabled for dense and procedural controls. **21,504 ARM sample-level predictions (84 kernel/run combinations)** exactly matched reference logits in these new experiments, including reduced-range and indexed variants. First-input instruction count and kernel stack high-water are recorded; no physical time, cycle, flash firmware or energy claims. 306 native model/seed/kernel comparisons (some repeated controls/schedule comparisons). Recorded host timings depend on CPU/load and may include concurrent development work; do not treat as statistically controlled speed claims. ARM instruction observations are deterministic for the specified inputs and binaries.

## Reproduction

Run in the repository root with activated environment. No dataset files redistributed beyond the ten attributed, transformed test windows in the Arduino demo. The UCI archive downloads from the official UCI site into `.data/har/` and is checked against SHA-256; a changed archive requires manual verification instead of silent substitution.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m benchmarks.stationary_eval --dataset fashion
python -m benchmarks.stationary_eval --dataset mnist
python -m benchmarks.har_eval
pip install -r requirements-arm.txt
ZIG=$(python -c 'import ziglang; from pathlib import Path; print(Path(ziglang.__file__).parent / "zig")')
python -m benchmarks.stationary_arm --zig "$ZIG"
python -m benchmarks.har_eval --zig "$ZIG"
for c in dense9 dense17q4 bottleneck6x32 bottleneck8x32q4; do
  python -m benchmarks.har_eval --zig "$ZIG" --case "$c" --out "benchmarks/har_${c}.csv"
done
python -m benchmarks.range_eval --zig "$ZIG"
python -m benchmarks.har_range --zig "$ZIG"
python -m benchmarks.indexed_eval --zig "$ZIG"
python -m benchmarks.indexed_eval --zig "$ZIG" --scalar-only --out benchmarks/stationary_scalar.csv
python -m benchmarks.har_demo
cc -std=c99 -O3 examples/har_demo.c -o har-demo && ./har-demo
```

[HAR native rows](har.csv) · [HAR packed/range rows](har_range.csv) · [HAR ARM](har_arm.csv) · [HAR packed ARM](har_range_arm.csv) · [Indexed schedule ARM and native](stationary_indexed.csv) · [Scalar fusion](stationary_scalar.csv) · [Fashion native](stationary_fashion.csv) · [MNIST native](stationary_mnist.csv) · [Fashion ARM](stationary_arm_fashion.csv). The raw files include configurations that did not improve on cache mode. See the JSON metadata alongside each CSV. The next decisive question is physical performance on an actual target and independent replication; the project does not claim revolutionary status solely from emulation.
