# Changelog

## 1.5.0 — research development milestone

- Generalized exact paired-tile C99 exporter and `--schedule pair`, including optional aligned ESP32-S3 dot acceleration.
- Full UCI HAR holdout verification of the deployed models using the same final INT8 scales.
- Multi-seed HAR, Digits and Fashion-MNIST evaluation with near-budget dense controls and validation-only architecture selection.
- 100-configuration randomized C export stress check with sanitizers; stronger input/quantization validation and inactive calibration fix.
- Improved package/CLI installation, quick start, documentation and contribution templates.

Hardware findings remain documented in the benchmark reports; this is a source milestone, not a package-index publication.

## 1.4.0

- Official CMSIS-NN 8.0.0 comparison in Cortex-M4 functional emulation.
- First physical ESP32-S3 measurements, official ESP-NN direct comparison and compact paired-route acceleration.
- Offline flashing workflows and reproducible reports.

See [research history](RESEARCH.md) for previous experimental versions.
