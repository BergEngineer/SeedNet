# Reproduce the research

All scripts run from the repository root in an environment installed with `pip install -e .`. Keep CPU thread counts fixed where possible:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m benchmarks.fuzz_export --cases 100 --samples 128 --sanitize
```

## Full UCI HAR holdout and independent seeds

```bash
python tools/prepare_espnn_compact.py
python -m benchmarks.espnn_full_holdout --sketch build/espnn_compact/espnn_benchmark --sanitize
python -m benchmarks.validation_multiseed
python -m benchmarks.validation_multiseed --datasets fashion --seeds 11 22 33 --fashion-train 6000 --out benchmarks/validation_fashion.csv
python -m benchmarks.validation_tuned --dataset digits
python -m benchmarks.validation_tuned --dataset fashion
```

The dataset downloads are pinned by checksum (see each script) and cached locally. No training on test windows. The validation-tuned scripts select using a partition of the training set and assess the independent test split only afterward. If the sanitizer environment cannot run LeakSanitizer, use `ASAN_OPTIONS=detect_leaks=0`; AddressSanitizer and UndefinedBehaviorSanitizer remain active.

## Physical measurements

Follow [portable HAR ESP32](../examples/esp32_benchmark/README.md), [vendor-optimized ESP-NN](../examples/espnn_benchmark/README.md), and [compact Pair32 and app footprint](../examples/espnn_compact/README.md). These are separate from host or emulator computations. Always capture raw measurements, chip/frequency, toolchain, input/output format, model configuration and source commit; do not share unique board identifiers.

For broader physical validation, the [multi-task benchmark](../examples/multitask_benchmark/README.md) compiles three datasets, three seeds and three profiles per seed into one flash. It passed all 3,744 host reference comparisons; the physical board matched all 3,744/3,744 reference outputs too. See [measurements across three seeds and three datasets](../benchmarks/multitask_esp32s3_report.md).

## Audit the archived physical data without hardware

The public vector chart and summary can be regenerated with Python 3.10+ and no dependencies or dataset downloads. From the repository root:

```bash
python tools/report_multitask.py --check
python tools/report_multitask.py --svg docs/assets/multitask-results.svg
```

The first command verifies that the committed SVG exactly matches the generated chart and prints machine-readable JSON (means, sample standard deviations and paired percent/point changes). The second rewrites the chart from the [board CSV](../benchmarks/multitask_esp32s3_2026-12-24.csv) and [host metadata](../benchmarks/multitask_board_metadata.json). The auditor rejects duplicate/missing profiles, inconsistent sizes or subset scores, invalid timing order and failed exact reference parity. This rechecks the published data, not the board.

For another run use `--csv <board-results.csv> --metadata <generated-metadata.json>` with the same model grid; preserve the archived CSV and chart. The near-budget models are genuine INT8 controls with slightly less model data than Pair; report their results alongside dense32. Negative latency change means faster.

## Reading the numbers

- Model data = learned dictionary/head/bias/scales plus explicitly stored route indices where used, as defined in the benchmark.
- Complete app binary = actual single-model linked sketch with common SDK, harness and test data, not the theoretical model bytes.
- Working buffers and task stack measurements are not total peak SRAM. Energy requires an external measurement.
- Native parity checks exact integer logits; it does not demonstrate time on a microcontroller.
- ARM emulator instructions are not wall time.
- Report accuracy on the full holdout and the fixed subset separately.

[Validation report](../benchmarks/validation_report.md) · [Physical results](../benchmarks/espnn_compact_report.md)

## Speed Lab: exact schedule comparison

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.pair_schedule
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.fuzz_export --cases 100 --samples 128 --sanitize --out /tmp/seednet-fuzz.json
```

Optional 63-profile ESP32-S3 firmware and kernel object-size measurement are documented in the [multi-task hardware guide](../examples/multitask_benchmark/README.md#speed-lab-63-profile-variant). See the [Speed Lab host evidence](../benchmarks/pair_schedule_report.md) and [63-profile physical results](../benchmarks/pair_schedule_esp32s3_report.md). Host speed and compile-only object sizes do not establish silicon latency; compare against the measured on-board CSV and metadata.

## Performance Lab (lossless compact and stronger controls)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.performance_lab
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.accuracy_matched
```

The first benchmark checks every raw and final INT8 output across six Pair schedules and four dense controls per seed and task. The accuracy-matched search selects dense widths using only a disjoint training validation subset, before evaluating the locked held-out test. Neither host timing nor validation accuracy proves on-device speed. The separate [99-profile physical report](../benchmarks/performance_lab_esp32s3_report.md) verifies the new schedules on silicon; the accuracy-selected widths remain host-only. See the [Performance Lab report](../benchmarks/performance_lab_report.md), [99-profile S3 firmware](../examples/multitask_benchmark/README.md#performance-lab-99-profile-variant) and [instrumented energy protocol](energy.md).
