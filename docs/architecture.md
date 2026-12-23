# How SeedNet works

## 1. Conventional dense layer

For an input vector `x` of length N and M output neurons, a conventional fully connected layer stores `M × N` weights, plus M biases. Each inference evaluates `y[j] = bias[j] + sum(W[j,k] * x[k])`. A standard 196→128→10 network has 26,368 scalar weights. With FP32 these weights alone take 105,472 bytes; INT8 stores one byte per weight before biases/scales. This is the meaningful baseline, not a fully connected floating-point network alone.

## 2. Learned shared pools, not a random model compressed into a seed

SeedNet trains a smaller set of parameters. A deterministic seed/hash specifies which parameter(s) each connection reuses and its sign. The independent trained quantities are the pool entries and biases. The seed contains no learned weights and cannot reconstruct arbitrary dense weights. Tied connections share gradients during training. Training materializes matrices in NumPy for convenience; generated C inference does not.

SeedNet's models are fully connected classification examples. Nothing in this project establishes comparable savings on a large language model, attention layers, convolutional networks or arbitrary pretrained weights.

## 3. Tile dictionaries (v1.1)

Split each output row into B-wide adjacent input tiles. A deterministic counter hash selects a learned tile of B contiguous weights and one sign. An incomplete final tile only reads its actual width. Dot products can be reused across output rows, so there is no need to evaluate every weight separately if sufficient SRAM is available.

The `Network(..., tile=True)` API uses the v1.1 independently hashed tile schedule. `Network(..., tile=False)` is the original generator. Both use `export_integer`, which is intentionally incompatible with v1.2 affine/packed models (wrong mapping is rejected).

## 4. Group-permutation tiles (v1.2)

`AffineNetwork` generates a codebook index and sign for an entire group of 32 output neurons from two counter hashes rather than hashing every output/tile pair. Let `g=j//32`, `a=j%32`, `K=pool_size/B` (a power of two), and `L=ceil(N/B)`. For each tile `k` and term `t`, compute:

```
index = (g*L + k)*terms + t
r = hash(seed, index)
signmask = hash(seed XOR 0xa511e9b3, index)
step = (r >> 16) | 1
code = (r + step*a) & (K-1)
sign = +1 if ((signmask >> a)&1) == 0 else -1
y[j] += sign * dot(pool[code*B : code*B+width], x[k*B : k*B+width])
```

Odd affine steps permute power-of-two dictionary indices before repetition. The group schedule is not arbitrary routing and must be learned against; there is no per-output routing table. Multiple terms sum independently routed tiles from the same learned pool, allowing additional representational flexibility without extra independent stored weights (at additional summation cost). In cache mode one input tile's dictionary dot products are calculated once for each output chunk, and output rows walk their affine code sequence using incremental integer addition and a shifted sign mask. The same trained model is evaluated exactly in direct and cache modes.

## 5. Integer representation and storage accounting

The integer runtime uses symmetric INT8 inputs and hidden activations. INT8 weights occupy one byte each. Signed INT4 weights in `[-7,7]` occupy half a byte each, two nibbles per byte (low nibble first). Mixed precision lets a sensitive output layer remain INT8 while the procedural pool is INT4. Biases and accumulators are 32-bit signed, hidden-layer requantization uses a fixed Q24 multiplier and a 64-bit intermediate. Output is INT32 logits; argmax does not require conversion to float. Input/output scale constants are interface metadata, not used in the kernel. Calibration uses training features only. The optional STE fine-tuning simulates quantized weights during training; the activation quantization is calibrated afterwards, not full activation-aware QAT.

Parameter-data accounting includes packed weights/pools, biases, procedural seeds, and requant multipliers. Generated C code adds flash instructions, and embedded firmware includes many other sections. The separately measured linked kernel `.text` + `.rodata` is actual code and constant data for a standalone test, not a whole firmware. SRAM must be budgeted separately: hidden arrays, cache, stack frames, I/O, framework, interrupts. The model-data macros are not whole-chip memory usage.

## 6. Execution modes

- `export_affine(..., cache_rows=0)`: direct tile reconstruction and dot product, lowest scratch. Recommended initial choice for very small SRAM budgets.
- `cache_rows=32,64,128`: precompute dictionary-tile dots and accumulate a chunk of outputs. The array cost at a layer is `4*(min(outputs,cache_rows)+K)` bytes. Smaller chunks use less SRAM but recompute dots more often. Measure on your board.
- `arm_dsp=True`: optional ARM little-endian DSP acceleration via sign extension and paired signed multiply-accumulate. INT4 DSP expands packed nibbles without a stored full-weight array. Non-ARM or non-DSP builds use scalar C. The optimized dense controls use the same DSP helper, which prevents an unfair comparison.

No universal best configuration exists: the choice depends on flash, stack, latency, accuracy, compiler and board. Use the benchmark report and verify deployment measurements before selecting one. The architecture is related to existing weight sharing and codebook compression research; it is a reproducible experimental method, not a claim of unprecedented novelty.

## 7. v1.3 stationary lookup and exact layer fusion

A complete input-tile/dictionary table has `N_tiles × K` entries, giving a memory-efficient alternative to M output accumulators when this is small. A proof using the trained tile's absolute weight sum and calibrated symmetric input bound determines whether entries fit in signed INT16; otherwise INT32 is used. Each output group then streams its route through this table. The indexed representation needs two state words per route rather than counted code/step/sign; actual register spills depend on compiler. For one affine hidden layer plus a dense output layer, `fuse_width=1,4,8,16,32` consumes hidden neuron chunks immediately into final logits instead of materializing a hidden vector. The scalar mode transposes the dense output weights without adding parameters. Same learned weights and integer logits, different execution schedule. See the [v1.3 report](../benchmarks/v13_report.md) for formulas, prior research and tradeoffs.
