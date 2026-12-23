# Compact SIMD optimization

The first physical ESP-NN benchmark established a small speed advantage for `fast_simd` but specialized route instructions enlarged the prediction routine. This follow-up compares the existing control and five exact variants.

1. `fast_simd32`: replace the signed 64-bit ReLU requantization with a clamp-before-multiply 32-bit equivalent.
2. `fast_lut32`: same exact requantization, compact packed route words.
3. `fast_pair32`, `fast_pair32_u4`, `fast_pair32_u8`: canonicalize signed pairs of tile products (including cancellation), build just 21 and 24 distinct pair sums for the two input blocks, combine two indexed sums per hidden neuron, and vary compiler loop unrolling. Stored route words cost 256 bytes; pair tables and base tiles together occupy 212 temporary bytes. Duplicate codegen is possible under size optimization and must not be interpreted as algorithmic improvement.

For multiplier 14,136 and ReLU saturation at 127, the first saturated accumulator is 150,136. Clamping to [0,150136] makes the rounded product fit in unsigned 32 bits and yields exactly the same integer output for every signed 32-bit accumulator. The 64-bit original is not needed for this specific multiplier and boundary. All 15 profiles matched their reference logits on 192 windows; additionally the five new profiles matched the old fast profile on 4,096 random/extreme inputs (20,480 sample comparisons). The boundary check covers every accumulator through saturation, negative and positive integer limits.

**Measured outcome:** Fast Pair32 U8 reaches 20.310 µs vs 23.495 µs for ESP-NN on ESP32-S3, with equal subset accuracy and 6,816 fewer complete application bytes. All 2,880 reference comparisons matched on-device. [Raw measurements and interpretation](../../benchmarks/espnn_compact_report.md).

## Generate and compile

```bash
python3 tools/prepare_espnn_compact.py
B="$PWD/build/espnn_compact"
S="$B/espnn_benchmark"
I="$B/compiled/sketch/src/espnn"
arduino-cli compile --fqbn esp32:esp32:esp32s3 \
    --build-path "$B/compiled" \
    --build-property "compiler.c.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I$I" \
    --build-property "compiler.cpp.extra_flags=-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I$I" "$S"
```

Upload using the same S3 FQBN after backing up existing firmware and checking the correct port. The [ESP-NN comparison directions](../espnn_benchmark/README.md) detail flashing and serial modes. Monitor with `python3 tools/run_esp32.py --monitor-only --port /dev/ttyACM0 --metadata "$S/metadata.json"`, substituting your actual port.

## Host exactness

Use the host test commands from the ESP-NN comparison, substituting the generated compact directory and additionally compiling with `examples/espnn_compact/host_test.cpp` in place of its original host test. This checks randomized/extreme values and the ReLU clamp equivalence as well as (in the original host test) all fixed-window references.

## Standalone footprint

Run `python3 tools/measure_espnn_footprint.py --source "$S" --out "$PWD/build/espnn_footprint" --xtensa-bin /path/to/esp-x32/bin` (optional `--cli` and `--config` for isolated CLI). The helper generates single-profile applications with the same timing harness, inputs, and equal-size reference array, then records application binary bytes and ELF sections. Linker GC removes unused models and the helper verifies only the selected prediction symbol remains. Firmware includes the SDK/runtime and test data and is not the minimal inference-only firmware; compare absolute sizes and deltas within this controlled build. Report parameters, prediction symbol size, and app size separately; code specialization and runtime buffers are not free. 
