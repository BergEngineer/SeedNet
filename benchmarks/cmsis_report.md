# Independent optimized-kernel control: official ARM CMSIS-NN 8.0.0

The next validation step compares SeedNet against **the actual Arm CMSIS-NN library**, not a hand-written approximation of a dense neural kernel. The ESP32 physical benchmark is separate because ESP32 is not an Arm Cortex-M platform and cannot execute CMSIS-NN's Arm DSP kernels. No physical-device measurements have been received at the time of this report.

## Result on subject-disjoint UCI HAR

Identical 40+8 training epochs, 192 input features, six classes, three seeds, same official 7,352/2,947 subject-disjoint train/test split, symmetric INT8 activations, same fixed per-layer quantization and **final INT8 logits** for both methods. Median first-input instruction count across three trained seeds and maximum observed kernel stack across those seeds. Exact integers verified on all 2,947 native test inputs, and first 256 fixed test windows on the compiled ARM binaries. CMSIS-NN version is pinned to official [v8.0.0](https://github.com/ARM-software/CMSIS-NN/releases/tag/v8.0.0), SHA-256 verified.

| Profile | Stored model B | Mean accuracy | -Os emulated instructions | -Os kernel stack | -Os linked code+constants B |
|---|---:|---:|---:|---:|---:|
| CMSIS dense9 INT8 | 1,850 | 72.72% | 4,510 | 260 B | 3,530 |
| CMSIS dense17 INT4 | 1,783 | 81.79% | 13,966 | 260 B | 3,610 |
| CMSIS dense32 INT8 | 6,496 | 84.59% | 14,402 | 284 B | 8,174 |
| CMSIS dense32 INT4 | 3,328 | 83.69% | 25,470 | 276 B | 5,154 |
| SeedNet balanced mixed4/8 | 1,572 | 84.26% | 15,432 | 112 B | 2,360 |
| **SeedNet fast INT8** | **1,828** | **84.90%** | **12,211** | **156 B** | **2,564** |
| SeedNet tiny INT4 | 1,188 | 83.83% | 20,059 | 148 B | 2,158 |

**Fast vs CMSIS dense32 INT8 (`-Os`):** 71.86% less stored model data, 15.21% fewer emulated instructions, 45.07% less observed stack, 68.63% smaller linked kernel `.text` + `.rodata`, and +0.31 percentage points observed mean accuracy. This is a more demanding control than the v1.3 hand-written dense DSP baseline. With `-O3` the fast profile still uses 13,266 vs 14,383 instructions and 164 vs 316 B observed stack. The compact mixed profile saves more flash but takes more instructions than dense32 at `-Os`; against the close-budget dense17 INT4 it has higher observed accuracy but more instructions at `-Os` (less at `-O3`). Small dense9 remains much faster if the accuracy loss is acceptable. The table shows a Pareto improvement for the fast candidate against a particular trained model and library configuration, **not universal superiority or a proof of novelty**.

| Profile | -O3 emulated instructions | -O3 observed kernel stack | -O3 linked code+constants B |
|---|---:|---:|---:|
| CMSIS dense9 INT8 | 4,562 | 292 B | 4,554 |
| CMSIS dense17 INT4 | 15,239 | 264 B | 3,742 |
| CMSIS dense32 INT8 | 14,383 | 316 B | 9,198 |
| CMSIS dense32 INT4 | 27,904 | 280 B | 5,286 |
| SeedNet balanced mixed4/8 | 14,060 | 128 B | 2,964 |
| SeedNet fast INT8 | 13,266 | 164 B | 2,920 |
| SeedNet tiny INT4 | 17,991 | 200 B | 3,360 |

## Method and fairness

- Source: official CMSIS-NN v8.0.0 archive, SHA-256 `e6963ee017e12b091bb3896b44e4866140d83d78c11cf7af7f469ddb551a4746`. The repository downloads and checks it; it does not redistribute or modify Arm source. The dense baseline invokes the official `arm_fully_connected_s8` or `arm_fully_connected_s4` for both layers, which call the library's optimized vector-matrix kernels. ARM DSP is selected by the official target feature macro. `-Os` and `-O3` run with same compiler, flag, CPU, linker layout and data for both pipelines. Third-party source is Apache 2.0; see its license in the downloaded archive.
- Both pipelines train per-tensor symmetric quantized weights, following the [v1.3 HAR training protocol](v13_report.md). CMSIS single-round `CMSIS_NN_USE_SINGLE_ROUNDING` converts each layer from SeedNet's Q24 multiplier to the exactly corresponding Q31/shift representation (`shift=7`, unchanged multiplier). To align output interfaces, both produce final symmetric INT8 logits with a scale derived from absolute training-calibration logits, not test data. SeedNet requantizes the final INT32 logits; CMSIS performs this final requantization in its FC API. Both wrappers return the sign-extended INT8 logits via the same INT32 output test harness. Output requantization can change argmax on ties, so accuracy in this report is **not the original INT32-logit accuracy**. The stored model metric includes an extra four bytes for the final multiplier (both methods). Descriptor and other actual constants are separately captured by the linked `.rodata` section.
- Native parity: compiled official scalar CMSIS on x86 checks exact logits on all 2,947 official test windows for all 7×3 trained models (61,887 distinct native comparisons, counted once across the two ARM flags). Native scalar CMSIS is only an exactness check, not an optimized timing control. ARM parity: 42 compiled configurations (7 models ×3 seeds ×2 flags), 256 fixed test inputs each, 10,752 exact sample-level comparisons, 64,512 exact logits. ARM instruction count and stack are for the first input, aggregated over three seeds. Neither the full test results nor the emulator instruction counts establish physical elapsed time or energy.
- Compiler: Zig 0.17.1 freestanding Thumb Cortex-M4. The small generated freestanding `string.h` shim maps memcpy/memset to compiler builtins for optimized constant-size copies (CMSIS remains unmodified). No external libc required for these linked kernels; the official feature selects DSP. Unicorn 2.1.4 functional emulation; not cycle-accurate. Linked kernel includes its wrappers, code, bias and metadata, excludes full SDK/runtime, I/O buffers, interrupts and board-specific preprocessing. Stack high-water is relative to the wrapper entry and includes library calls; it is not task/main RAM. Per-channel quantization, alternative optimized architecture families and target-specific instruction scheduling (e.g. Helium) may improve competing models; this is a controlled comparison, not exhaustive state of the art.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pip install -r requirements.txt -r requirements-arm.txt
ZIG=$(python -c 'import ziglang; from pathlib import Path; print(Path(ziglang.__file__).parent / "zig")')
python -m benchmarks.cmsis_benchmark --zig "$ZIG"
```

The command downloads the official checksummed ARM archive into `.data/cmsis_nn` and UCI HAR into `.data/har`, then produces `benchmarks/cmsis_har.csv` and JSON provenance. For a quick run use `--case seednet_fast --seeds 11`. See [raw results](cmsis_har.csv). On an ESP32, use the separate [physical benchmark and uploader](../examples/esp32_benchmark/README.md); the ARM comparison is deliberately labelled emulated. For an ESP32-S3, the relevant further vendor comparison is Espressif's [ESP-NN](https://github.com/espressif/esp-nn) library, which has chip-specific vector assembly; generic classic ESP32 FC is mapped to ANSI in the current library. No claim is made that the physical sketch tests this vendor library.
