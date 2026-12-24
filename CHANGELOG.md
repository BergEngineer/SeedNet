# Changelog

## 1.6.0 — Speed Lab (source development milestone)

- Exact table, tile-stream and compiled-direct Pair schedules; explicit fixed-width loop unrolling.
- Experimental alignment-guarded S3 dictionary-dot batching, cross-compiled but not yet silicon-validated.
- 63-profile reproducible hardware comparison, exact host checks, sanitizer tests, and object-section accounting.
- Bilingual onboarding, benchmark audit and chart, citation and documentation improvements.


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
