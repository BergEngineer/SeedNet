# Controlled single-model application sizes (ESP32-S3)

Compiled with Arduino CLI 1.3.1, Arduino ESP32 core 3.3.5, Xtensa GCC 14.2.0, generic UART ESP32-S3 target. Each build uses the same Arduino/FreeRTOS runtime, benchmark sketch, 192 input windows, one 192×6 int32 reference array and timing harness. Only the selected profile's prediction symbol remains in the link after section garbage collection. These are **complete app binaries** (not just weight sizes); they include SDK and benchmark data. App binaries exclude the identical separate bootloader/partition files.

| Profile | App bytes | Prediction symbol bytes | Flash text + rodata (B) | App savings vs ESP-NN (B) |
|---|---:|---:|---:|---:|
| ESP-NN dense32 | 337,600 | 155 | 262,604 | 0 |
| Fast SIMD | 332,176 | 2,756 | 257,188 | 5,424 |
| Fast SIMD LUT | 330,528 | 375 | 255,532 | 7,072 |
| Fast SIMD32 | 332,160 | 2,756 | 257,160 | 5,440 |
| Fast LUT32 | 330,480 | 335 | 255,480 | 7,120 |
| Fast Pair32 | 330,768 | 627 | 255,772 | 6,832 |
| Fast Pair32 U4 | 330,784 | 627 | 255,788 | 6,816 |
| Fast Pair32 U8 | 330,784 | 627 | 255,788 | 6,816 |

The original winning fast SIMD profile already saves 5,424 bytes in the complete single-model application versus official ESP-NN, even after its unrolled route code is counted. Fast LUT32 reduces its prediction symbol by 2,421 bytes (87.84%) and its complete app by 1,696 bytes compared with fast SIMD. It saves 7,120 total app bytes (2.11%) versus the vendor control. The common runtime/test vectors dominate absolute app size. The prediction symbol omits callees and literal pools, so the complete app comparison is the stronger flash metric. All static DRAM section sizes match in this controlled build; peak dynamic RAM and energy are not determined by the ELF.

The [physical compact benchmark](espnn_compact_report.md) now measures 20.310 µs for Fast Pair32 U8 versus 23.495 µs for the optimized vendor baseline, while its standalone app is 6,816 bytes smaller. These results establish a simultaneous latency/app-size improvement for this tested case; they do not establish energy or complete SRAM savings.

[Raw footprint CSV](espnn_compact_footprint.csv) · [Reproduction and host tests](../examples/espnn_compact/README.md).
