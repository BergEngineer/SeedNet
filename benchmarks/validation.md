# SeedNet v1.0 validation report

## Research question and verdict

Can deterministic reconstruction reduce the storage required by a trained neural model instead of storing an independent weight for each connection? **Yes, on these small classification networks.** The most useful result is the hybrid procedural/dense integer model, which reduces parameter and executable kernel data at nearly the same accuracy as a larger conventional model. The downside is a substantial increase in arithmetic and stack use relative to small dense INT8 models. It is not a generally faster compression technique or a way to recover arbitrary trained weights from a random seed. The results are not evidence of LLM-scale applicability.

## Experiment protocol

- **Digits**: scikit-learn `load_digits`; stratified 1,347 train / 450 test split using random state 42, original 8×8 grayscale observations normalized to `[0,1]`, 80 epochs.
- **Fashion-MNIST**: official Zalando train/test files from [the project](https://github.com/zalandoresearch/fashion-mnist), verified against the project's published MD5 values. A fixed stratified subset of 12,000 from the 60,000 training examples (seed 42); all 10,000 official test examples. Downsample 28×28 to 14×14 by exact 2×2 average pooling, normalize `[0,1]`; 20 epochs. This is deliberately a small embedded-image benchmark, not a standard full-resolution Fashion-MNIST leaderboard score. No test data used for training or activation calibration.
- All models: seeds 11, 22, 33; batch size 128; Adam LR 0.003; ReLU then ten output logits. Every integer calibration uses first up to 2,048 training inputs; symmetric scales, biases converted to INT32 within a conservative bound. Models use block4/one draw when procedural; hybrid uses dense final weights. Dense small, near-matched and full-width comparisons included. No inference path materializes the dense matrix in C.
- 30 Digits + 27 Fashion model/seed combinations. Native C predictions checked for **exact integer equality on every test item** against NumPy reference. Branch and branchless kernels independently checked; branch C is the default because it was faster here. Native Linux x86-64 timings: five batches of up to 450 inputs, eight repetitions, median per model and then per seed; timings are uncontrolled host observations, not MCU performance or an optimized hardware-library baseline. See raw CSV/JSON files. The test-set comparisons describe an exploratory sweep, not a statistically independent confirmation of a selected winner.
- Model bytes include learned INT8 weight/pool, INT32 bias, 4 B per procedural seed and per requant multiplier. Input/output scale metadata and code not included in this number (the scales are header macros, not consumed by integer inference). Activation bytes are the internal INT8 arrays only, not the stack or caller I/O. Model-data accounting is a fair representation measure; compiled size varies.
- ARM Cortex-M0/M4 freestanding object footprints: Zig 0.17.1 `zig cc -target thumb-freestanding-eabi -mcpu=... -Os`; one trained seed 11 per case. `.text`, `.rodata`, `.data`, `.bss`, `.ARM.exidx`, undefined symbols logged. M0 code needs the compiler's software multiply helper and unwind symbols, unlike linked M4 kernel. These object sizes exclude a complete firmware/runtime.
- ARM Cortex-M4 functional emulation: eight trained models compiled as linked Thumb ELF and run in Unicorn 2.1.4; for each Digits model all 450 test images, for each Fashion model first 256 fixed official test images; exact INT32 logit comparison. Instruction count and stack high-water relative to entry SP measured on the first sample, from the machine code. Stack count excludes caller, buffers and interrupts; instruction count is not cycles. Emulator memory map is not board-specific.

## Main results

For the full numbers and seed dispersion run `python -m benchmarks.integer_summary`. Key results (mean accuracy, median C latency across seeds):

| Case | Stored model B | Accuracy | Host µs |
|---|---:|---:|---:|
| Digits dense128 | 10028 | 98.44% | 0.99 |
| Digits dense22 | 1760 | 97.19% | 0.11 |
| Digits dense29 | 2306 | 97.70% | 0.18 |
| Digits dense40 | 3164 | 97.78% | 0.22 |
| Digits seed4_1280 | 1844 | 97.63% | 14.80 |
| Fashion dense8 | 1724 | 81.62% | 0.13 |
| Fashion seed4_1152 | 1716 | 82.24% | 41.53 |
| Fashion dense13 | 2774 | 82.93% | 0.29 |
| Fashion dense16 | 3404 | 83.09% | 0.30 |
| Fashion dense32 | 6764 | 84.07% | 0.49 |
| Fashion dense128 | 26924 | 85.03% | 2.59 |
| Fashion hybrid4 | 2864 | 83.84% | 45.18 |

For Fashion hybrid4 versus dense32: **57.66% less model data**, 0.23 percentage points lower accuracy; 2.8 KB of parameters with an 83.84% mean, and 0.29 percentage point sample SD across three seeds. Against dense13 the hybrid spends 90 extra B for +0.91 points. A small dense model remains much faster. For digits seed4_1280 versus dense40: 41.72% fewer model bytes and 0.15 points lower accuracy. These comparisons do not account for all run-time memory or energy.

| ARM linked kernel | `.text` + `.rodata` B | First-input instructions | Kernel stack B |
|---|---:|---:|---:|
| Fashion dense128 | 27094 | 160261 | 156 |
| Fashion dense13 | 2948 | 16367 | 44 |
| Fashion dense32 | 6934 | 40171 | 60 |
| Fashion seed4_1152 | 1984 | 364430 | 164 |
| Fashion hybrid4 | 3088 | 354739 | 164 |
| Digits dense128 | 10198 | 59046 | 156 |
| Digits dense22 | 1934 | 10229 | 52 |
| Digits seed4_1280 | 2110 | 132446 | 164 |

All 2,630 emulated sample-level comparisons passed (26,300 logits exactly equal). The hybrid's linked kernel code+constants are 55.47% smaller than dense32 on this compilation; instruction count is 8.83× higher on the first sample, and stack rises by 104 B. **This is not a linked board application**, and no claims about physical latency, energy, battery life or peak whole-system SRAM are made.

## Reproduction

Run in the repository root with Python 3.10+ and a native C99 compiler. Fashion-MNIST uses a network download to `.data/fashion/` unless the cache already contains verified files; no dataset redistributed in this repository. Results may change in timing across hosts. For the ARM optional commands, install the pinned extra dependencies. The Zig executable is inside the `ziglang` package; adjust `ZIG` if using a system install instead.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m benchmarks.integer_eval --dataset digits --epochs 80
python -m benchmarks.integer_eval --dataset fashion --epochs 20
python -m benchmarks.integer_summary
python -m benchmarks.integer_demo
cc -std=c99 -O3 examples/integer_demo.c -o seednet-demo
./seednet-demo
pip install -r requirements-arm.txt
ZIG=$(python -c 'import ziglang; from pathlib import Path; print(Path(ziglang.__file__).parent / "zig")')
python -m benchmarks.integer_footprint --zig "$ZIG"
python -m benchmarks.arm_emulation --zig "$ZIG"
```

The research toolkit is complete and reproducible; remaining work for a production deployment includes timing and energy on an actual target, measuring linked application flash/SRAM including all I/O and libraries, and evaluating independently collected application data. Optimized CMSIS-NN kernels, packed lower-bit baselines, structured factorization and larger networks would be valuable further controls; the matching baseline here is ordinary dense INT8 C, not a specialized accelerator.
