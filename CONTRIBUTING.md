# Contributing to SeedNet

Independent reproductions, correctness bugs, documentation improvements and alternative baselines are particularly valuable.

## Development

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -v
python -m benchmarks.fuzz_export --cases 20 --samples 32 --sanitize --out /tmp/seednet-fuzz.json
```

A C compiler is required for exported-kernel tests. The sanitizer check is intended for Linux with GCC. Leak detection can be unavailable in container instrumentation; address and undefined-behavior checks stay active.

Before proposing changes, add a reproducible regression test for new kernel or routing behavior. Preserve exact integer reference logits unless a deliberately changed numerical interface is explicitly documented. Do not mix physical measurements, host timings and functional-emulator instruction counts.

## Benchmark reports

Include the exact commit, model config, data source/split, training seeds, input/output precision, compiler and flags, device/clock, raw data, and whether numbers include parameter storage, executable code, stack, working buffers or SDK overhead. For speed comparisons use matched interfaces and optimized competitor kernels when available. Report unfavorable results and limitations as well.

## Issues and pull requests

Use the relevant issue template. Keep pull requests small enough to reproduce, add tests and update documentation if public behavior changes. For device-specific performance, attach raw CSV and metadata but remove any unique device identifiers or personal information. For security-sensitive bugs avoid posting secrets or exploit details; see [SECURITY.md](SECURITY.md).
