# Run SeedNet on a board (Arduino IDE / ESP32 / Cortex-M)

**Status:** native C/C++ parity and linked ARM Thumb functional emulation have been verified. In addition, the [multi-task benchmark](../benchmarks/multitask_esp32s3_report.md) ran 27 profiles on one physical ESP32-S3 at 240 MHz with 3,744/3,744 exact sample outputs. This does not certify every Arduino example, target or exported model. Use the procedure below to test your own hardware.

## 1. Start with the committed model

1. Install the Arduino IDE and install the board package for your actual board using its manufacturer's installation instructions. Choose a 32-bit board if possible (ESP32, ARM Cortex-M series). AVR requires additional work for flash placement and available SRAM; it is not the first target.
2. Clone/download the repository. Open `examples/arduino_affine/arduino_affine.ino` in Arduino IDE; `brain.h` and `samples.h` must be next to the `.ino` file (the sketch folder name matches the `.ino`).
3. Connect the board using USB, select the exact board and port, then Verify/Compile. If the board cannot fit the example, use the direct kernel (`--cache-rows 0`) or a smaller model instead.
4. Upload, open Serial Monitor at 115200 baud. The sample prints model data, hidden activation/cache arrays, prediction/expected class and average inference time in microseconds (50 calls per input). **Matching host / 10** should equal 10 for this committed model. The number of correct labels is an accuracy sanity check, not a full test set.
5. Save your actual compile size, run time, chip model, frequency and compiler settings. Repeat with a dense control and the same feature inputs before drawing comparisons. The Arduino sketch uses a compiler memory barrier and volatile read in the timing loop to prevent trivial removal of repeated inference.

## 2. Deploy your own trained model

Train using [the CLI](usage.md) and copy only `build/robot/brain.h` next to your C or Arduino sketch. The `samples.h` in the example belongs to the bundled digit classifier; do not use it with a different input shape. Use your actual sensor readouts instead.

```cpp
#include "brain.h"
#include <math.h>
#include <stdint.h>
#ifndef SEEDNET_INPUT_QMAX
#define SEEDNET_INPUT_QMAX 127
#endif

int8_t input[SEEDNET_INPUTS];
int32_t logits[SEEDNET_OUTPUTS];

// Pass a preprocessed feature value, already divided/normalized as in training.
int8_t to_q8(float v) {
  float scaled = v / SEEDNET_INPUT_SCALE;
  if (scaled > SEEDNET_INPUT_QMAX) return SEEDNET_INPUT_QMAX;
  if (scaled < -SEEDNET_INPUT_QMAX) return -SEEDNET_INPUT_QMAX;
  return (int8_t)lrintf(scaled); // nearest integer, default ties-to-even
}

unsigned predict_class(const float *features) {
  for (unsigned i=0; i<SEEDNET_INPUTS; ++i) input[i]=to_q8(features[i]);
  seednet_predict_int8(input, logits);
  unsigned best=0;
  for (unsigned j=1; j<SEEDNET_OUTPUTS; ++j)
    if (logits[j]>logits[best]) best=j;
  return best;
}
```

`to_q8` is outside the integer-only kernel. Supply finite normalized features; do not pass NaN or infinity. If your sensors already give a suitable integer representation you can perform preprocessing with fixed-point arithmetic and avoid float conversions. Input/output buffers must not alias. `SEEDNET_OUTPUT_SCALE` can rescale logits for logging but is unnecessary for argmax. Test the exact sensor preprocessing on the host first.

## 3. Pick flash/RAM tradeoff

- Model header `SEEDNET_MODEL_DATA_BYTES`: theoretical stored learned model/seed/bias/multiplier data, not a binary size measurement.
- `SEEDNET_ACTIVATION_BYTES`: declared intermediate activation arrays.
- `SEEDNET_TILE_SCRATCH_BYTES`: additional temporary tile cache arrays, zero in direct mode (not the entire stack).
- Arduino build summary: flash/RAM figures depend on target and core; stack high-water and dynamic allocations require target-specific measurement.
- Use `--cache-rows 0` to minimize scratch, then test `32`, `64`, `128` on the same board. Larger cache chunks usually reduce repeated work but may exceed SRAM. Set `--arm-dsp` for little-endian ARM with DSP extensions; unsupported platforms compile scalar fallbacks. ESP32 is not an ARM target, so it uses the portable code, not Cortex-M DSP instructions.

The [HAR sketch](../examples/arduino_har/) offers a second pretrained sensor demo with official subject-disjoint test data. The stationary scheduler uses a complete compact table instead of all output accumulators; `--fuse-width 4` or another chunk can reduce SRAM further. Measure your configuration: not every layer shape makes stationary mode optimal.

The ARM benchmark is a standalone linked kernel executed in a functional emulator, not a complete hardware-specific firmware image. Physical timing exists for the [ESP32-S3 experiments](../benchmarks/multitask_esp32s3_report.md); see the separate [app footprint report](../benchmarks/espnn_compact_footprint.md). Energy, whole-system peak SRAM, and measurements on other devices remain open. No microcontroller family is claimed to be fully certified.
