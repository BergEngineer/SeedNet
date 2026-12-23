# Validation and robustness, December 2026

This report consolidates a new set of tests beyond the initial physical S3 benchmark. A portable implementation is not proof of target-device speed, and a model that is efficient for human activity recognition may be a poor choice for images.

## Full official UCI HAR holdout, archived physical models

All 15 generated C++ profiles were evaluated on the **full 2,947-window official held-out set**, using the same fixed input and final symmetric INT8 scales (real LSB 0.125) as the physical test. The 192 embedded reference windows were verified against the dataset; the dataset archive SHA-256 was checked. No retraining or test-derived calibration.

| Profile | Full accuracy | Correct |
|---|---:|---:|
| ESP-NN dense32 (ANSI host path) | 83.98% | 2,475/2,947 |
| SeedNet Fast Pair32 U8 (portable host fallback) | 84.32% | 2,485/2,947 |
| SeedNet Balanced | 83.88% | 2,472/2,947 |
| SeedNet Tiny | 82.22% | 2,423/2,947 |

All specialized fast variants matched their portable fast control on every window; official ANSI dense FC matched the portable dense32 control throughout. The test executable ran with GCC AddressSanitizer and UndefinedBehaviorSanitizer, no detected faults (leak detection disabled because the container's ptrace instrumentation prevents LSan). These are host computations, not physical timing or a 2,947-window on-device run. [CSV](espnn_full_holdout.csv) · [metadata](espnn_full_holdout.json).

## Multi-seed accuracy with a fixed final INT8 boundary

Common 40+8 epochs, train-only calibration, final real LSB 0.125, same test set within each task. HAR uses the official subject-disjoint split, digits the 75/25 stratified split with seed 42, Fashion-MNIST uses a fixed stratified 6,000-window *training subset* from the official 60,000, and all 10,000 official test images; Fashion inputs are 14×14 average-pooled pixels. All models per task train on identical data. Five seeds for HAR/digits (11,22,33,44,55); three for Fashion (11,22,33). Values below are test accuracy mean ± sample standard deviation in percentage points.

| Dataset | Dense32 (data bytes) | Dense near-budget INT4 (data bytes) | SeedNet fast (portable / pair data bytes) | SeedNet balanced (data bytes) |
|---|---:|---:|---:|---:|
| HAR | 84.87 ± 0.90 (6,496) | 80.54 ± 2.26 (1,783) | 84.37 ± 0.73 (1,828 / 2,084) | 84.06 ± 0.76 (1,572) |
| Digits | 97.33 ± 0.31 (2,544) | 97.11 ± 0.27 (1,688) | 90.84 ± 0.81 (2,100 / 2,228) | 90.04 ± 1.31 (1,972) |
| Fashion | 83.69 ± 0.40 (6,768) | 82.22 ± 0.42 (1,867) | 81.47 ± 0.43 (2,100 / 2,612) | 80.66 ± 1.11 (1,972) |

Data costs include the INT8 final multiplier and pair variants additionally include their stored routes. **234,925 portable native-C sample comparisons were exact**, plus **46,985 independent general pair-schedule comparisons** with the corresponding Python/reference logits. The fixed HAR-inspired architecture does not transfer competitively to digits or Fashion: that is an observed limitation, not a result omitted from the report. HAR fast's five-seed mean is about 0.50 points below dense32, although it retains a large data reduction; no claim of statistical equivalence is made. [HAR/digits CSV](validation_multiseed.csv) · [Fashion CSV](validation_fashion.csv).

## Architecture selection on training validation only

For digits/Fashion, we searched a small fixed grid of hidden widths, block sizes and dictionary sizes, using a 20% validation partition from the training set (split seed 9341, training seed 11). The decision rule was smallest model within 1 percentage point of dense32 validation accuracy and lower data bytes, otherwise best accuracy among smaller candidates. We then retrained selected architectures on the complete intended training split and assessed the untouched test sets using seeds 11,22,33. This is a separate, exploratory validation-only selection, not an exhaustive optimizer or a claim about all dense alternatives.

| Dataset | Dense32 test mean | Selected Pair test mean | Pair data bytes vs dense |
|---|---:|---:|---:|
| Digits | 97.19% | 95.56% | 1,332 vs 2,544 (47.64% less) |
| Fashion (6k train) | 83.69% | 82.00% | 1,908 vs 6,768 (71.81% less) |

The selected models improve the fixed fast layout's accuracy substantially, but both lose accuracy vs dense32, and the near-budget INT4 controls above remain competitive (on Fashion, slightly smaller and more accurate than the selected Pair). This is an accuracy/data tradeoff, not universal superiority. No ESP32 timing has been measured for these additional models. [Digits search/test](validation_tuned_digits.json) · [Fashion search/test](validation_tuned_fashion.json).

## Robustness and generalized exporter

- General `export_pair` supports two-term INT8 affine hidden layers and dense INT8 heads, diverse input/hidden/output widths, partial tiles and 6/7/8-bit activations. It does not silently assume alignment: the optional ESP32-S3 dot path checks addresses and widths and falls back to scalar C. General export returns INT32 logits; the board-specific comparison additionally implements the shared final INT8 boundary.
- A deterministic 100-configuration fuzzer covered dense, affine, stationary, legacy tile and pair export paths with randomized/extreme inputs, varied dimensions, precision, pool sizes, schedules and group/tile tails. **12,800 exact sample comparisons** under AddressSanitizer/UBSan; no observed faults. [Fuzz provenance](fuzz_export.json).
- Regression tests now reject malformed pools, dimensions, quantization values, NaNs, out-of-range class labels, unsupported pair configurations and handle all-zero/inactive hidden calibration without overflow. Unit tests cover the generalized pair exporter and the original modes. CI includes Python version matrix, portable C examples, randomized sanitizer checks, and pinned ESP-NN host parity.
- Wheel installation and CLI train → export → C smoke-tested outside the checkout in an isolated virtual environment with existing dependencies.

## Next evidence needed

Physical Pair32 measurements on additional model seeds and dimensions, independent ESP32-S3 units, repeated separate device sessions, peak SRAM and external energy measurements. The existing physical tests are valuable evidence of one specific operating point: expanding generalization and validation is more important than forcing a universal win claim.
