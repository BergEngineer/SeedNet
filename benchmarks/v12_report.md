# SeedNet v1.2 validation: group routing, packed precision and stronger controls

## Executive result

Group-permutation routing reduces address generation across output neurons. Packed precision with equal-protocol weight quantization-aware fine tuning makes the storage tradeoff stronger. The two most useful Fashion-MNIST candidates are:

- **Fast profile (affine128, two terms, INT8):** 2,864 model bytes, 84.13% mean accuracy after fine tuning, 16,971 first-input Cortex-M4 instructions, 724 B kernel stack. Dense32 INT8 with the same fine-tuning schedule has 6,764 bytes, 84.59%, 18,811 instructions, 68 B stack. Thus 57.66% less stored model data and 9.78% fewer emulated instructions at a 0.46 point accuracy difference, but 656 B more observed stack. This is a genuine Pareto tradeoff, not universal superiority.
- **Balanced packed profile (affine64, one term, 4-bit first layer / 8-bit output):** 2,352 model bytes, 83.86%, 29,773 instructions, 748 B stack. Compared to the equally fine-tuned dense32 INT4 control (3,468 B, 84.18%, 37,806 instructions, 96 B stack), it uses 32.18% less model data and 21.25% fewer instructions, at a 0.32 point accuracy difference and extra SRAM. The affine32 mixed model attains 84.03% at the same model size but costs more instructions. The fully packed affine32 reaches 83.67% at just 1,712 B, another option when flash matters more than speed.

These are comparisons against **DSP-accelerated dense INT8/INT4** using the same paired-MAC helper (not just the older scalar C control). A specialized library such as CMSIS-NN may still do better. The data do not establish state-of-the-art or theoretical novelty; they show a measurable operating point on a defined benchmark. Physical MCU latency and energy have not been measured. No universal best model is claimed.

## Protocol

- Fashion-MNIST source: [official Zalando dataset](https://github.com/zalandoresearch/fashion-mnist). MNIST source: [CVDF mirror](https://github.com/cvdfoundation/mnist); files fetched from its documented Google Cloud Storage URL and verified against published checksums ([torchvision implementation](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)). Both have independent 60,000-train/10,000-test official sets; use a fixed stratified subset of 12,000 from training with random state 42, all 10,000 official test examples. Downsample both 28×28 images by 2×2 mean pooling to 14×14; normalize by 255, do not claim these figures are full-resolution leaderboard results. Earlier [Digits experiments](tile_report.md) use the separate 8×8 sklearn dataset.
- Base training: three seeds 11, 22, 33; hidden width 128 for procedural networks, 13/21/26/32 for ordinary dense controls; 20 epochs, batch128, Adam LR .003, one hidden ReLU layer, 10 logits. Pool `[1024,None]` unless explicitly using `[512,None]`; dense output. Weight QAT fine-tuning uses another 8 epochs, LR .001, straight-through gradient through quantized weights, float activations during training; 4/8 or 8-bit weights as specified, then INT8 activation calibration on up to 2,048 training examples. Both dense and procedural QAT models get the same extra epochs. The original 20-epoch PTQ runs remain included; do not compare a 28-epoch model with a 20-epoch model as if training budgets matched.
- All native C result rows include exact integer parity across every test example; dense and affine kernel variants share the same quantized model parameters when evaluating different cache sizes. There are 354 native model/seed/kernel measurements (including repeated controls). Native timings are exploratory host observations and not the basis for the ARM claims. Early PTQ runs preceded the paired-nibble decode optimization, so their recorded latency is a historical observation; their accuracy, bytes and exact parity are unchanged. QAT rows and ARM runs use the paired decoder. Rerunning the current code may produce different timings. Grouped timing results are not controlled significance tests.
- ARM functional emulation: real linked Cortex-M4 Thumb machine code (Zig 0.17.1 `zig cc -target thumb-freestanding-eabi -mcpu=cortex_m4 -Os`, Unicorn 2.1.4) checks the first 256 fixed Fashion test inputs per model/kernel. There are **44 emulated model/kernel combinations**, 11,264 sample-level comparisons, 112,640 exact logits. Record instructions and stack high-water for first sample, linked `.text` + `.rodata`. These are **instructions**, not clock cycles, wall time or energy. Stack excludes the caller, I/O buffers, framework, interrupts. Compiler/library flags affect results. No physical MCU has been run.
- Model bytes include packed weights, biases, seed per procedural layer, requant multiplier. Scratch and code are separate metrics. Raw CSV files include all tested sizes and modes, not only preferred candidates. This is exploratory model development using these official test sets; further evaluation on application data without tuning on test outcomes is needed for a confirmatory claim.

## Accuracy/storage comparisons (three seeds, mean %)

| Model | Precision / training | Model bytes | Fashion | MNIST |
|---|---|---:|---:|---:|
| Dense13 | INT8 PTQ 20 epochs | 2,774 | 82.93 | 92.39 |
| Dense32 | INT8 PTQ 20 epochs | 6,764 | 84.07 | 94.31 |
| Dense32 | INT8 + 8 epoch QAT | 6,764 | 84.59 | 94.67 |
| Dense21 | packed INT4 + QAT | 2,291 | 82.73 | 92.98 |
| Dense26 | packed INT4 + QAT | 2,826 | 83.19 | 93.55 |
| Dense32 | packed INT4 + QAT | 3,468 | 84.18 | 93.89 |
| v1.1 tile32 | INT8 PTQ | 2,864 | 83.84 | 95.03 |
| affine16 | INT8 PTQ | 2,864 | 84.00 | 94.66 |
| affine32 | INT8 PTQ | 2,864 | 83.66 | 94.91 |
| affine32 | packed INT4 PTQ | 1,712 | 74.47 | 93.75 |
| affine32 | packed INT4 + QAT | 1,712 | 83.67 | 94.33 |
| affine32 | mixed 4/8 + QAT | 2,352 | 84.03 | 94.62 |
| affine32small | packed INT4 + QAT | 1,456 | 81.84 | 93.55 |
| affine64 | mixed 4/8 + QAT | 2,352 | 83.86 | not run |
| affine128, 2 terms | INT8 + QAT | 2,864 | 84.13 | 94.21 |

QAT substantially improves packed model accuracy for both families; raw un-fine-tuned INT4 numbers are not fair competitive baselines. On MNIST the affine32 INT4 model has 50.63% less model data than dense32 INT4 and mean accuracy 0.44 points higher; the mixed variant is within 0.05 points of equally fine-tuned dense32 INT8 using 65.23% less param storage. Seed dispersion and raw rows are in the CSV; do not interpret a small mean difference as significance. Larger tile widths reduce arithmetic but can reduce representational diversity; 64-wide mixed and 128-wide two-term variants are selected tradeoffs, not universally optimal. On MNIST v1.1 tile32 has the highest observed mean among these candidates.

## Real Cortex-M4 linked kernels, first-input instructions

| Fashion model | Bits / QAT | Cache rows | Instructions | Observed stack B | Linked text + rodata B |
|---|---|---:|---:|---:|---:|
| Dense13 optimized DSP | 8 / no | 0 | 7,719 | 56 | 3,016 |
| Dense32 optimized DSP | 8 / yes | 0 | 18,811 | 68 | 6,988 |
| Dense21 optimized DSP | 4 / yes | 0 | 24,882 | 88 | 2,705 |
| Dense32 optimized DSP | 4 / yes | 0 | 37,806 | 96 | 3,884 |
| v1.1 tile32 DSP | 8 / no | 128 | 43,908 | 820 | 3,284 |
| affine32 DSP | 8 / no | 128 | 36,653 | 808 | 3,292 |
| affine32 DSP | 4 / yes | 128 | 62,637 | 840 | 2,352 |
| affine32 DSP | mixed / yes | 128 | 52,546 | 812 | 2,834 |
| affine64 DSP | mixed / yes | 0 | 160,771 | 184 | 2,782 |
| affine64 DSP | mixed / yes | 32 | 80,903 | 388 | 2,858 |
| affine64 DSP | mixed / yes | 64 | 47,047 | 516 | 2,886 |
| affine64 DSP | mixed / yes | 128 | 29,773 | 748 | 2,830 |
| affine128 two terms DSP | 8 / yes | 0 | 164,276 | 192 | 3,404 |
| affine128 two terms DSP | 8 / yes | 32 | 30,296 | 352 | 3,402 |
| affine128 two terms DSP | 8 / yes | 64 | 21,444 | 488 | 3,470 |
| affine128 two terms DSP | 8 / yes | 128 | 16,971 | 724 | 3,424 |

Choose based on **separate flash and SRAM** budgets. With sufficient SRAM, the fast profile reaches fewer emulated instructions than dense32 DSP at smaller linked kernel size. The packed balanced profile beats dense32 INT4 instructions and linked kernel size, but both procedures consume substantially more stack than the small dense control. Under 256 B stack, use direct mode or a dense model; it may be better. If time is paramount, actual hardware and optimized library controls are essential. Even the fast profile is not guaranteed to beat optimized dense hardware wall time because instruction count ignores memory accesses, pipeline effects, SIMD throughput and cache/flash wait states.

## Reproduction

All commands from repository root with activated environment. Large tile and QAT/case commands use the same fixed data split. The default experiment scripts cover the base configs; additional cases use explicit `--case` names and `--out` paths. Add `--cache /path/to/data` if files are already available locally.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m benchmarks.affine_eval --dataset fashion
python -m benchmarks.affine_eval --dataset mnist
python -m benchmarks.qat_eval --dataset fashion
python -m benchmarks.qat_eval --dataset mnist
for c in affine64 affine128 affine64_2 affine128_2; do
  python -m benchmarks.affine_eval --dataset fashion --case "$c" --out "benchmarks/${c}_fashion.csv"
done
for c in affine64 affine128; do
  n=${c#affine}; python -m benchmarks.qat_eval --dataset fashion --case "$c" --out "benchmarks/qat${n}_fashion.csv"
done
for ds in fashion mnist; do
  python -m benchmarks.qat_eval --dataset "$ds" --case dense32 --include-int8 --out "benchmarks/qat_dense32_${ds}.csv"
  python -m benchmarks.qat_eval --dataset "$ds" --case affine128_2 --include-int8 --out "benchmarks/qat128_2_${ds}.csv"
done
pip install -r requirements-arm.txt
ZIG=$(python -c 'import ziglang; from pathlib import Path; print(Path(ziglang.__file__).parent / "zig")')
python -m benchmarks.affine_arm --zig "$ZIG"
python -m benchmarks.affine_arm --zig "$ZIG" --case affine64 --out benchmarks/affine64_arm_fashion.csv
python -m benchmarks.affine_arm --zig "$ZIG" --case affine128_2 --out benchmarks/affine128_2_arm_fashion.csv
python -m benchmarks.affine_arm --zig "$ZIG" --case affine128_2 --qat-int8 --out benchmarks/qat128_2_arm_fashion.csv
python -m benchmarks.affine_arm --zig "$ZIG" --case dense32 --qat-int8 --out benchmarks/qat_dense32_arm_fashion.csv
python -m benchmarks.export_fashion
python -m benchmarks.affine_demo
cc -std=c99 -O3 examples/affine_demo.c -o affine-demo && ./affine-demo
```

Raw data: [Fashion PTQ](affine_fashion.csv), [MNIST PTQ](affine_mnist.csv), [Fashion QAT](qat_fashion.csv), [MNIST QAT](qat_mnist.csv), [Fashion mixed64](qat64_fashion.csv), [Fashion fast128x2](qat128_2_fashion.csv), [matched dense32 QAT](qat_dense32_fashion.csv), [ARM base](affine_arm_fashion.csv), [ARM mixed64](affine64_arm_fashion.csv), [ARM fast128x2 QAT](qat128_2_arm_fashion.csv), [ARM dense32 QAT](qat_dense32_arm_fashion.csv). See the adjacent JSON files for protocol and local compiler info.
