# ESP-NN direct comparison (ESP32-S3)

This adds Espressif's official, unmodified `esp_nn_fully_connected_s8_esp32s3` optimized fully connected API from [ESP-NN v1.6.0](https://github.com/espressif/esp-nn/tree/v1.6.0) to the original seven-model UCI HAR device benchmark. It also introduces two exact SIMD SeedNet variants using the vendor's aligned 8-bit dot kernel. The source generator checks the upstream archive's SHA-256, preserves its Apache-2.0 license, and builds only the necessary FC and dot product source files. The SeedNet files remain MIT.

**Fair boundary:** all ten profiles run the same 192 class-balanced holdout windows and produce symmetric INT8 final logits with a common, fixed real-valued LSB of 0.125 (not tuned from held-out samples). The dense control uses the same original trained weights and hidden scale (Q24 multiplier ×128 represents it exactly in Q31), and the S3 FC dispatcher executes its aligned-input, zero-weight-offset path. The Q31 output multiplier adds 4 data bytes per model. The two SeedNet SIMD variants use the exact same fast-model weights and original hidden arithmetic as the portable fast model. There is no retraining for hardware-specific variants.

- `fast_simd`: eight SIMD tile dots, 128-byte materialized hidden vector, six SIMD output-head dots; compile-time route specialization (unrolled code encodes routing; its code-space cost is not zero).
- `fast_simd_lut`: same computation, storing the 128 packed 16-bit route entries (256 extra model data bytes) and signed tile lookup table instead of unrolled routing code.
- `espnn_dense32`: actual ESP-NN vectorized FC, on the dense32 INT8 control (not the older portable C kernel). S3 has its own SIMD instructions; this code must not be flashed onto other chips.

All ten variants passed 192/192 host comparisons, including the official ANSI FC for the optimized vendor baseline. The firmware compiled with Arduino core 3.3.5 and all required vendor SIMD symbols were confirmed in the linked ELF. The physical run now passed 1,920/1,920 comparisons. SeedNet fast SIMD measured 22.029 µs versus the official ESP-NN dense32 at 23.497 µs, both 159/192 correct. See the [physical report, CSV and accounting caveats](../../benchmarks/espnn_esp32s3_report.md).

## Build and run

From the repository root, on Linux with Arduino CLI and ESP32 core 3.3.5 installed:

```bash
python3 tools/prepare_espnn.py
B="$PWD/build/espnn"
S="$B/espnn_benchmark"
I="$B/compiled/sketch/src/espnn"
arduino-cli compile --fqbn esp32:esp32:esp32s3 \
  --build-path "$B/compiled" \
  --build-property "compiler.c.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I$I" \
  --build-property "compiler.cpp.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I$I" "$S"
```

The include directory points to the Arduino build copy of the exact vendored ESP-NN version, **not** to the different ESP-NN bundled in the platform SDK. To verify that the optimized code was linked, inspect the ELF with the Xtensa toolchain's nm: look for `esp_nn_fc_fused_s8_esp32s3`, `esp_nn_fully_connected_s8_esp32s3`, and `esp_nn_dot_s8_aligned_esp32s3`. Use the link map to verify those symbols are from the generated sketch's vendor object files.

After backing up any important firmware or data, upload to the correct ESP32-S3 port using the same FQBN. Example for a USB-UART dev board (replace the port with yours):

```bash
arduino-cli upload --fqbn esp32:esp32:esp32s3 --port /dev/ttyACM0 --input-dir "$B/compiled" "$S"
python3 tools/run_esp32.py --monitor-only --port /dev/ttyACM0 --metadata "$S/metadata.json"
```

For native USB CDC boards, use the matching `esp32:esp32:esp32s3:CDCOnBoot=cdc,USBMode=hwcdc` for both commands. The upload replaces the application, bootloader and partition table. The monitor records all ten models.

## Host exactness check

After generation:

```bash
L="$S/src/espnn"
cc -O3 -ffunction-sections -fdata-sections -I"$L" -c "$L/fully_connected/esp_nn_fully_connected_ansi.c" -o "$B/ansi.o"
g++ -std=c++11 -O3 -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$L" -I"$S" "$S"/*.cpp examples/espnn_benchmark/host_test.cpp "$B/ansi.o" -o "$B/check"
"$B/check"
```

Measurements are seven normalized 24×192-input batches, with normal scheduler/flash effects, no serial output during timed batches. Compare stored model data, latency, accuracy and the cost of executable route specialization separately. No power or standalone firmware footprint is inferred. Actual SIMD parity and latency have now been recorded; further independent runs are required to establish robustness. This comparison targets one 192-feature, six-class classification task; it is not an exhaustive library or energy comparison.
