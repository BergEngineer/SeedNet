# Speed Lab: exact execution schedules (1.6.0 development)

**Same neural network, different execution.** No accuracy tradeoff is introduced by these schedule transformations. All 200,955 native full-holdout comparisons match integer logits exactly, plus 8,736/8,736 host comparisons of the 63-profile board image. **Physical follow-up:** all 8,736 on-device comparisons passed; see the [63-profile S3 measurement and deployment recommendations](pair_schedule_esp32s3_report.md).

## What changed

- **Table:** original canonical pair lookup; still the default. `unroll=8` explicitly expands the loop body with a safe tail rather than relying on a compiler pragma at `-Os`.
- **Stream:** compute one input tile and accumulate into all hidden rows, reuse the pair and dot arrays. Explicit accumulator storage is charged. Best suited to many input tiles; it can cost more memory for few tiles.
- **Direct:** generate the fixed signed route expressions as C instructions, with no route table and no pair arrays. Exact zero/cancelled routes are omitted. The compiler can reuse common sums. Routes are not free: generated executable code increases; measure linked flash separately.
- **Batch:** ESP32-S3 experimental alignment-guarded dictionary dot batching. Reuses loaded input Q registers across dictionary rows for 16, 32 and 64 byte widths. Whole, aligned tile loads only; no reads beyond the live tile. Unsupported widths (including 128), partial widths and unaligned inputs fall back to the existing dot implementation or scalar C. The host tests only its fallback, not the physical SIMD implementation.

## Quantitative observations

Three independently trained seeds (11, 22, 33) on the same nine Pair models from the [physical baseline](multitask_esp32s3_report.md), unchanged training and final INT8 boundary. Host latency is **x86-64, GCC 14.2.0, -O3**; mean ± sample standard deviation of per-seed medians from nine interleaved randomized timing batches of 128 repeats, at most 450 holdout inputs per batch. Relative change is the mean of per-seed ratios versus `table`; negative is faster. S3 object bytes are mean sums of `.text`, `.literal`, `.rodata`, `.data` sections of actual Arduino ESP32 3.3.5 relocatable compiler outputs; **not** per-model linked image sizes, nor measured latency. Model data include the common 4-byte final output multiplier; direct routing is encoded in code, not counted as model data. Working arrays exclude hidden activations and other stack state.

| Dataset | Schedule | Host latency (µs) | Host change | Model data (B) | Working arrays (B) | S3 relocatable sections (B) |
|---|---|---:|---:|---:|---:|---:|
| har | table | 0.402 ± 0.057 | +0.0% | 2084 | 205 | 2865 |
| har | table_u8 | 0.368 ± 0.022 | -6.9% | 2084 | 205 | 3173 |
| har | stream_u4 | 0.401 ± 0.059 | +0.8% | 2084 | 636 | 3030 |
| har | direct | 0.276 ± 0.023 | -30.0% | 1828 | 32 | 5129 |
| har | batch_u8 | 0.319 ± 0.018 | -19.8% | 2084 | 205 | 3243 |
| digits | table | 0.248 ± 0.034 | +0.0% | 1332 | 293 | 2258 |
| digits | table_u8 | 0.198 ± 0.012 | -19.3% | 1332 | 293 | 2558 |
| digits | stream_u4 | 0.166 ± 0.021 | -32.5% | 1332 | 427 | 2438 |
| digits | direct | 0.164 ± 0.015 | -33.2% | 1204 | 64 | 3392 |
| digits | batch_u8 | 0.208 ± 0.022 | -15.2% | 1332 | 293 | 2574 |
| fashion | table | 0.673 ± 0.131 | +0.0% | 1908 | 1427 | 5619 |
| fashion | table_u8 | 0.763 ± 0.085 | +17.6% | 1908 | 1427 | 6421 |
| fashion | stream_u4 | 0.656 ± 0.048 | -1.0% | 1908 | 539 | 6132 |
| fashion | direct | 0.535 ± 0.032 | -19.0% | 1460 | 448 | 8151 |
| fashion | batch_u8 | 0.733 ± 0.057 | +10.6% | 1908 | 1427 | 6457 |

Direct reduces host latency by 30.0% on HAR, 33.2% on Digits and 19.0% on Fashion versus the original table in this run. The large Fashion temporary arrays reduce from 1,412–1,448 B to 448 B, with identical per-sample integer outputs. At the cost of more S3 object code, direct stores fewer model bytes. Stream reduces Fashion temporary arrays to 532–544 B without removing the stored routes. Host timings vary with machine and load and do not predict target timings. The batch host result is its scalar fallback (unrolled); it cannot establish a SIMD advantage. Physical measurements confirm that the host speed rankings do not reliably transfer to silicon; see the linked S3 report.

## Verification

- 32/32 unit tests, including all-cancelled and partial-tile shapes, different activation precisions, exact output comparisons and report audit.
- 100 cases × 128 samples (12,800) randomized exports under native AddressSanitizer and UndefinedBehaviorSanitizer ([raw result](fuzz_pair_schedule.json)); includes randomized direct, stream and table layouts, batch fallback, and other existing exporters.
- 200,955 exact full-holdout samples for 45 schedule/profile combinations. [Raw host measurements](pair_schedule.csv) · [Protocol](pair_schedule.json).
- 63-profile Arduino ESP32-S3 sketch (45 Pair schedules + 18 vendor controls), 8,736 exact host sample comparisons; 744,143 B reported program usage and 744,288 B app binary including SDK, harness and all profiles. Linked ELF contains official ESP-NN s8 optimized FC and aligned dot symbols; actual S3 object disassembly contains the batched ACCX SIMD instructions. This verifies build/link, not execution on hardware.
- [S3 object-size CSV](pair_schedule_s3_objects.csv) · [Board profile metadata](pair_schedule_board_metadata.json) · [Generate firmware and reproduce](../examples/multitask_benchmark/README.md#speed-lab-63-profile-variant).

The physical A/B run is now complete: [8,736/8,736 exact outputs and all 63 measured profiles](pair_schedule_esp32s3_report.md). Keep table as the portable default; physical evidence favors batching only for Fashion among these workloads. No energy or universal SRAM claim.
