# SeedNet wearable/activity classifier (UCI HAR)

This bundled, pre-trained integer model classifies six activity classes from pre-windowed inertial signals: walking, walking upstairs, walking downstairs, sitting, standing, laying (class IDs 0–5 in this order). The default balanced mixed INT4/INT8 profile has 1,568 B parameter data, a 16 B proven-safe LUT, and 4 B declared hidden activation chunk. Kernel stack and whole application SRAM are separate measurements.

Open `arduino_har.ino` with both generated headers in the same folder, select your 32-bit board and upload. Serial monitor at 115200 baud reports the ten fixed holdout windows, predictions, host parity and measured device inference time. The example has not been flashed on physical hardware by the project; the example checks a classifier, not a complete sensor acquisition system.

C host smoke test from repository root:

```sh
cc -std=c99 -O3 examples/har_demo.c -o har-demo && ./har-demo
```

To regenerate from the official dataset: `python -m benchmarks.har_demo`; add `--profile fast` for 8-bit or `--profile tiny` for fully packed INT4. Use `--out another_directory` to keep multiple generated models. Default model uses seed 11; experiment accuracy in the report is mean across seeds, not the demo score.

For actual sensor integration: obtain 128 pre-windowed, appropriately filtered 50 Hz readings of each channel, in order total acceleration XYZ then body gyroscope XYZ. Average groups of four consecutive samples per channel, concatenate 32 means per channel (192 features), clip [-4,4], divide by 4, quantize using `SEEDNET_INPUT_SCALE` into `[-SEEDNET_INPUT_QMAX,SEEDNET_INPUT_QMAX]`. Replicate the dataset's units, filtering, orientation and mounting conditions; a different physical sensor setup requires independent validation and probably new training. Call `seednet_predict_int8` and use the argmax. Do not equate time spent on filtering, signalling and window collection with inference timing.

**Data attribution:** `samples.h` contains ten transformed and quantized test windows from Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013), *Human Activity Recognition Using Smartphones*, [UCI Machine Learning Repository](https://doi.org/10.24432/C54S4K), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformation is documented above. The sample data remain under that license; source code uses the repository MIT license. No full dataset or subject identifiers are redistributed. See [v1.3 report](../../benchmarks/v13_report.md).
