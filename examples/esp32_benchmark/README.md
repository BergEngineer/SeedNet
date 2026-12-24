# SeedNet physical ESP32 benchmark (Linux)

This Arduino sketch runs seven trained integer classifiers on **exactly the same 192 deterministic test windows** (32 equally spaced test examples per class) of the official subject-disjoint UCI HAR split. It measures actual device wall time (`esp_timer_get_time`, batch medians), reference-logit parity, classification, and FreeRTOS task stack high-water observations. The dense baselines use SeedNet's portable C dense kernel on ESP32; **they are not ESP-NN or CMSIS-NN**. Cortex-M DSP instructions are not available on Xtensa ESP32 or RISC-V ESP32-C3. For the separate optimized vendor-kernel comparisons see [specialized Pair32](../espnn_compact/README.md) and [multi-task benchmark](../multitask_benchmark/README.md). This portable benchmark must not be interpreted as a comparison against every optimized ESP32 library.

## Run (Ubuntu/Linux x86_64)

From the SeedNet repository:

```bash
python3 tools/run_esp32.py
```

The script uses Arduino CLI if installed, otherwise downloads a pinned official Linux binary into `~/.cache/seednet-esp32` (verified SHA-256). Reuses a detected Arduino ESP32 core installation or installs the pinned Espressif 3.3.5 core in the cache (large download, may take minutes). It lists USB serial devices, detects the chip with bundled esptool and chooses its generic board FQBN, compiles, asks for a typed YES before **replacing the existing application**, uploads and automatically captures serial output. It does not erase the entire flash chip, use sudo, or modify other firmware intentionally. Back up any existing sketch or important data before uploading; flash settings/bootloader may be updated by Arduino upload.

### Troubleshooting download timeouts

The isolated Arduino CLI config now sets `network.connection_timeout: 1200s` and retries a failed installation once, preserving cached downloads. If a previous install stopped with `context deadline exceeded`, update the repository and rerun. Alternatively:

```bash
CLI="$HOME/.cache/seednet-esp32/bin/arduino-cli"
CFG="$HOME/.cache/seednet-esp32/arduino-cli.yaml"
"$CLI" --config-file "$CFG" config set network.connection_timeout 1200s
"$CLI" --config-file "$CFG" core install esp32:esp32@3.3.5
python3 tools/run_esp32.py
```

Five generic board configurations (classic ESP32, S3 and C3 each with native USB or UART) have been compiled with core 3.3.5; successful compilation does not establish physical-device results. The separate offline bundle can be used without Arduino CLI or the core installer, through `tools/flash_prebuilt.py` in the bundle; the utility requires the corresponding firmware manifest, binary segments and esptool, not included in the Git source tree. No flash is written if an unsupported chip is detected.

Useful explicit options:

```bash
python3 tools/run_esp32.py --port /dev/ttyUSB0 --fqbn esp32:esp32:esp32
python3 tools/run_esp32.py --compile-only --fqbn esp32:esp32:esp32
python3 tools/run_esp32.py --monitor-only --port /dev/ttyUSB0
```

Some USB-to-UART bridges enumerate as ttyACM rather than ttyUSB. If upload succeeds but no output arrives, use the default UART FQBN for S3/C3 (e.g. `--fqbn esp32:esp32:esp32s3`), or `--serial uart` with the offline bundle. If automatic detection fails, use the exact FQBN for your chip/board (Espressif [board settings](https://docs.espressif.com/projects/arduino-esp32/en/latest/guides/tools_menu.html)). For a native USB S3/C3, ensure CDC on boot is enabled, e.g. `esp32:esp32:esp32s3:CDCOnBoot=cdc,USBMode=hwcdc` or `esp32:esp32:esp32c3:CDCOnBoot=cdc`. If USB disappears temporarily on reset, reconnect and rerun monitor-only with the current port. Close Arduino IDE Serial Monitor before detection/upload. If port permissions fail, on Ubuntu check the `dialout` group (log out/in after any group change). If board upload asks bootloader mode, follow the board's documented BOOT/RESET procedure rather than connecting pins blindly.

Alternatively open `esp32_benchmark.ino` in Arduino IDE, select your board and USB port, compile, upload, open Serial Monitor 115200 baud. Send `S` to run a fresh benchmark; the sketch also repeats automatically. The firmware runs classification only, not motors or other actuators.

## Results

The output directory `build/esp32-results/<timestamp>/` contains `results.csv`, `metadata.txt`, `serial.txt`, `toolchain.txt`, and compile output. Share the CSV and metadata after a successful run. `exact` should be 192/192 for each model, or a numerical/porting error must be investigated before comparing speed. `correct` is accuracy on the class-balanced subset, not a population-wide accuracy estimate. `metadata.json` records per-seed accuracy over the entire 2,947 holdout windows and sample indices.

- `param_bytes`: theoretical model data (parameters, scales/seeds as defined in the report); actual full firmware flash is measured only for the combined sketch and includes all models, reference vectors, core/runtime etc. Do not equate this to per-model firmware flash.
- `activation_bytes`, `tile_array_bytes`, `route_scalar_bytes`: generated kernel bookkeeping, not complete SRAM. `task_stack_before_free` / `task_stack_after_free`: ESP-IDF FreeRTOS high-water free-stack observations for a newly created identical benchmark task, including task wrapper and scheduler use; the difference is **not** a precise per-kernel peak. The separate ARM emulation measurements in the research report measure kernel stack. Heap/energy and whole-system SRAM require board-specific measurements.
- `median_ns`, `min_ns`, `max_ns`: normalized batch elapsed nanoseconds per inference, seven batches, 24 repeats of the same 192 sample inputs rotated per batch, no serial writes during the timed batch; volatile checksum prevents optimizing the calls away. These are elapsed-time observations with normal scheduling/flash effects, not interrupt-free cycles. The metadata prints chip and CPU frequency. Repeat at a fixed clock with the same build and several runs. Physical energy requires an external current/power meter and is not inferred from latency.

## Reproducibility and attribution

`python -m benchmarks.board_pack` regenerates weights, the 192 test windows and exact references from the official dataset, with fixed seed 11 and 40+8 epochs matching v1.3. Native host parity verified for 7×192=1,344 samples with `g++ -std=c++11 -O3 *.cpp host_test/check.cpp` from this folder. All five generic firmware configurations have been compiled with core 3.3.5. The first actual ESP32-S3 device benchmark has completed with seven exact models (1,344/1,344 samples); see the [physical report and raw measurements](../../benchmarks/esp32s3_report.md).

`benchmark_data.h` includes transformed, quantized test windows from Reyes-Ortiz et al. (2013), [UCI Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data were mean-pooled, clipped, divided by 4 and integer quantized per v1.3 methodology. The sample data remain CC BY 4.0; original source code is MIT. No subject identifiers or full raw dataset are redistributed.
