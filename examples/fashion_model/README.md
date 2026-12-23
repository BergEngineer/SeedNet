# Pretrained Fashion-MNIST profiles

Each subfolder contains a C `brain.h` and metadata for a real trained, seed-11 model, using 196 average-pooled image features, ten INT32 output logits and INT8 activation arithmetic. No image dataset is redistributed.

| Folder | Precision | Model bytes | Recommended use |
|---|---|---:|---|
| `block32` | 4/8 | 2,352 | Accuracy-oriented packed profile |
| `block64` | 4/8 | 2,352 | Balanced packed speed/storage profile |
| `block128_2terms` | 8/8 | 2,864 | Fast cache/DSP profile with two tile terms |

Preprocess a 28×28 grayscale Fashion-MNIST image by averaging each nonoverlapping 2×2 pixel square, flatten the resulting 14×14 grid in row-major order, divide by 255, quantize using the header's `SEEDNET_INPUT_SCALE`. The labels are the official dataset class IDs: 0 t-shirt/top, 1 trouser, 2 pullover, 3 dress, 4 coat, 5 sandal, 6 shirt, 7 sneaker, 8 bag, 9 ankle boot. Include only one model header per translation unit.

The `model_info.json` files give individual seed-11 heldout accuracy; the [research report](../../benchmarks/v12_report.md) reports averages over all three seeds. These headers are generated with `cache_rows=128`, so ensure sufficient SRAM, or regenerate with smaller cache/direct mode from the same training protocol. ARM DSP is used on compatible targets; scalar fallback on others. No board flash or actual physical latency is asserted.

Regenerate (downloads verified dataset files if not cached): `python -m benchmarks.export_fashion`.
