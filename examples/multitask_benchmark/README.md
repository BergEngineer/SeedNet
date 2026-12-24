# Multi-task, multi-seed physical benchmark

This experiment tests the generalized Pair exporter against official optimized ESP-NN 1.6.0 on an ESP32-S3. It aggregates three datasets × three training seeds × three profiles = 27 configurations into a single upload. It is designed to test generalization rather than chase wins on one dataset.

- HAR: 192 features, six classes; predeclared fast architecture (128 hidden, 128 block, 512 pool). Official subject-disjoint training/test split.
- Digits: 64 features, ten classes; the earlier validation-only selected Pair architecture (64 hidden, 32 block, 256 pool) and fixed stratified split.
- Fashion-MNIST: 196 pooled features, ten classes; the earlier validation-only selected Pair architecture (64 hidden, 32 block, 512 pool) and fixed 6,000-image official training subset, full official test.

Each seed (11, 22, 33) trains one Pair network, one dense32 control, and one dense INT8 near-budget control whose hidden width is determined from the explicit Pair model-data budget. All models have the same training budget (40+8 epochs) and final real INT8 output LSB 0.125. Test windows are 16 deterministic samples per class, with 16-byte padded input rows for aligned SIMD loads; actual input width is unchanged. The generated data include full holdout scores (host) and fixed-window exact references. No selection using the test set. See [model metadata](../../benchmarks/multitask_board_metadata.json).

The official ESP-NN control runs its optimized FC API in the device and ANSI in the host check. Pair uses the generalized exporter with optional vendor SIMD dot, checking alignment and length at runtime and falling back to scalar arithmetic when necessary. All 3,744 host sample comparisons matched exact reference logits. The physical board also matched all 3,744/3,744 reference outputs. See [the full physical report and raw data](../../benchmarks/multitask_esp32s3_report.md), including the tradeoffs against faster near-budget alternatives.

## Generate and compile

From repository root, following the prior Arduino CLI setup:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tools/prepare_multitask_board.py
B="$PWD/build/multitask"
S="$B/multitask_benchmark"
I="$B/compiled/sketch/src/espnn"
arduino-cli compile --fqbn esp32:esp32:esp32s3 \
    --build-path "$B/compiled" \
    --build-property "compiler.c.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I$I" \
    --build-property "compiler.cpp.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -DSEEDNET_ESP32S3_SIMD=1 -I$I" "$S"
```

Upload using the same FQBN after checking the correct port and backing up prior firmware/data. For the USB-UART board, monitor via:

```bash
python3 tools/run_esp32.py --monitor-only --port /dev/ttyACM0 --metadata "$S/metadata.json"
```

Use the actual detected port. For native USB set an appropriate S3 board FQBN. The monitor saves all 27 profiles. Do not compare subset accuracy across datasets; compare candidates on identical task, seed, inputs, and output format.

## Host exactness

```bash
L="$S/src/espnn"
cc -O2 -ffunction-sections -fdata-sections -I"$L" -c "$L/fully_connected/esp_nn_fully_connected_ansi.c" -o "$B/ansi.o"
g++ -std=c++11 -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$L" -I"$S" "$S"/*.cpp examples/multitask_benchmark/host_test.cpp "$B/ansi.o" -o "$B/check"
"$B/check"
```

## Attribution

The generated sketch embeds transformed subsets of UCI HAR (Reyes-Ortiz et al., DOI 10.24432/C54S4K, CC BY 4.0), UCI Optical Recognition of Handwritten Digits (DOI 10.24432/C50P49, via scikit-learn, CC BY 4.0) and Fashion-MNIST (Zalando Research, MIT; 14×14 average pooling). Source data are retrieved and checksummed as described by the validation scripts; not all data are redistributed. ESP-NN v1.6.0 is Apache-2.0 and remains unmodified.

## Speed Lab: 63-profile variant

Pass `--pair-schedules` to include unrolled-table, bounded stream, compiled-direct and experimental batched S3 kernels for each of the nine trained Pair models. The same trained weights, exact references and dense32/near-budget controls are retained. The alternate direct layout stores routing in executable instructions; its model-data byte count is not total code size.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tools/prepare_multitask_board.py --pair-schedules --out build/schedule
B="$PWD/build/schedule"
S="$B/multitask_benchmark"
I="$B/compiled/sketch/src/espnn"
arduino-cli compile --fqbn esp32:esp32:esp32s3 \
  --build-path "$B/compiled" \
  --build-property "compiler.c.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I$I" \
  --build-property "compiler.cpp.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -DSEEDNET_ESP32S3_SIMD=1 -DSEEDNET_ESP32S3_BATCH_DOT=1 -I$I" "$S"
python tools/pair_object_footprint.py --build "$B/compiled" --metadata "$S/metadata.json" --size /path/to/xtensa-esp32s3-elf-size
```

Run the same host exactness commands above against this new `B` and `S`; expect **8,736/8,736**. After checking the port and backing up prior firmware, upload as above and collect using `--metadata "$S/metadata.json" --timeout 360`. Native USB users should select the appropriate FQBN. This sketch has now matched **8,736/8,736** reference outputs on an ESP32-S3, including the optional batched instructions on the tested shapes. See the [physical report, CSV and schedule recommendations](../../benchmarks/pair_schedule_esp32s3_report.md) and [host experiments](../../benchmarks/pair_schedule_report.md).

## Performance Lab: 99-profile variant

Generate with `python tools/prepare_multitask_board.py --performance-lab --out build/performance`. Use the same S3 compiler flags as the 63-profile variant above, with `B="$PWD/build/performance"`. Run host checks before upload; expect **13,728/13,728** exact final INT8 comparisons across 99 profiles. Pair compact/head/wide variants preserve the trained weights. Controls include the original optimized dense32 and near-budget INT8, a smaller INT8 reference matched to compact Pair data, and portable packed INT4 dense models. The latter use a scalar C exporter, not an ESP-NN s8 optimized kernel.

After flashing and collecting, verify the returned file:

```bash
python tools/audit_board.py results.csv "$S/metadata.json" --board metadata.txt
```

For one-model linked flash footprints (same SDK/test harness), use:

```bash
python tools/measure_performance_footprint.py --source "$S" --out build/standalone --xtensa-bin /path/to/xtensa-toolchain/bin
```

Add `--cli` and `--config` if using a nondefault Arduino CLI configuration. The optional energy-only mode and instrument trace analyzer are in [the energy guide](../../docs/energy.md). Do not select a GPIO before checking the exact board. All 99 physical profiles subsequently matched **13,728/13,728** final INT8 references on ESP32-S3. See [the physical report and raw data](../../benchmarks/performance_lab_esp32s3_report.md). Energy remains unmeasured. [Performance Lab report](../../benchmarks/performance_lab_report.md).
