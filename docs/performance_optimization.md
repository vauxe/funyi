# Performance Optimization

Use when adding, reviewing, or removing an optimization.

## Active Stack

Library/offline optimizations are opt-in. `realtime_server.py` defaults to the
validated single-user service profile.

| kwarg | Flag | Effect |
|---|---|---|
| `cuda_graph=True` | `--cuda-graph` | captured single-token decode |
| `audio_cuda_graph=True` | `--audio-cuda-graph` | captured fixed-shape audio encoder core |
| `flashinfer=True` | `--flashinfer` | decode attention |
| `fused_rmsnorm=True` | `--fused-rmsnorm` | `F.rms_norm` |
| `fused_linears=True` | `--fused-linears` | fused qkv and gate/up |
| `quantized_linears=True` | `--quantized-linears` in tools, `--w8a16` for service ASR | W8A16 qkv/gate_up |

Rules:

- This table is for ASR model-load flags. HY-MT translation has separate
  service flags (`--translation-w8a16`, `--translation-fused-rmsnorm`).
- FlashInfer only uses a custom kernel for single-token text decode. Text
  prefill and audio-encoder attention still enter the same attention dispatcher,
  then fall back to SDPA; keep this route because direct SDPA/FA2 dispatch was
  slower on the live profile.
- W8A16 requires `fused_linears=True`.
- `lm_head` stays BF16.
- Keep HND StaticCache layout.

## Numbers

discrete GPU, bf16, 60s CN median wall: base `~5s`, graph `1.89s`, FlashInfer
`1.44s`, fused RMSNorm `1.25s`, fused linears `1.18s`, W8A16 qkv/gate_up
`0.894s`.

Offline remains decode-bound. Streaming remains repeated-prefill bound until it
gets stateful reuse.

For the fixed-0.5s live20 service path, `audio_cuda_graph` keeps variable-shape
audio packing and convolution eager, then replays the fixed-shape Transformer
encoder layers and final projections. On a discrete GPU (bf16), the 20s audio core fell
from `12.8373ms` to `4.9007ms` (`2.62x`). A same-model interleaved 60s streaming
A/B fell from `5.6450s` to `5.2526s` median wall (`1.075x`, `6.95%` reduction),
with the same 274-character output hash and CER `0.07114625`. The production
WebSocket gate completed the same 60s fixture in `9.379s` (`6.397x` realtime),
CER `0.071146`, with all 24 stable segments aligned and no event/repetition or
resource validation issue. The service captures the live20 shape during startup
prewarm; shorter ramp-up shapes stay eager. This optimization does not change
the 0.5s inference interval, rolling window, rollback, or transcript semantics.

ASR W8A16 remains offline-only. ASR streaming is prefill-bound (decode is ~14%
of a live20 step), and the W8A16 Triton GEMM (fp32 `tl.dot`) makes multi-token
prefill ~3x slower. live20 per-update steady-state: W8A16 on `~162ms` vs off
`~52ms` (flashinfer); the 80-window live20 CER gate is equal (cer_mean `0.0961`
off vs `0.0965` on, `recheck_w8a16_{on,off}.json`). The ASR streaming service
defaults W8A16 off; a fast tensor-core (not fp32 Triton) prefill GEMM is the
only way quantization helps the streaming path.

Roofline rule (validated on three paths): **decode-bound → W8A16 helps; prefill/
compute-bound → W8A16 hurts** (fp32 Triton GEMM). (1) ASR offline = decode-bound
→ W8A16 helps (opt-in). (2) ASR streaming = prefill-bound → W8A16 hurts, off. (3)
Hy-MT3-1.8B defaults to BF16 weights with `fixed_mask` decode and fused
RMSNorm on CUDA. The optimized SM120 profile fuses QKV and gate/up and
captures likely prompt shapes. The optional W8A16 profile uses INT8 for
decoder linears and the output head and dequantizes for tensor-core prefill.
The decode graph captures the model forward, repetition
penalty, and argmax. The decode attention kernel rotates and normalizes Q/K,
writes the new K/V, and uses BF16 tensor cores to compute attention for the
four query heads that share each K/V cache. The single-token gate/up projection
applies SwiGLU in the same kernel, and the
output-head projection reduces each vocabulary tile with the repetition
penalty applied. The service caps translations at 256 generated tokens.
See `@docs/realtime_translation_design.md` for the stock-model golden and quality gate.

The checkpoint has about 3.58 GB of BF16 weights. The earlier gate/up-only
W8A16 profile reads about 2.78 GB of weights per decode step. Quantizing all
decoder projections and the output head lowers that to about 1.79 GB. The
input embedding keeps its BF16 weights and reads one row per token. A 1.8 GB
read-only device scan measured 1.70 TB/s, which puts a weight-only reference
at about 1.05 ms per token, or 950 token/s. Reading the checkpoint's matrices
in projection order with a separate CUDA kernel per matrix took 1.19 ms.
Both scans exclude attention, activation traffic, and the host end-token check.

On the 1,200-case OPUS-100 gate with a 512-token budget, end-to-end throughput
rose from 165 to 564 token/s after fusing the decode kernels, and to 580 token/s
with grouped-query attention. Median request latency fell from 103.1 to 26.5 ms.
Peak CUDA tensor allocation fell from 2,781 to 2,280 MiB. The measurements use
warm model-only requests.
On 110 matched prompts with the service's 256-token budget, median
first-token latency fell from 30.7 to 4.9 ms and request p95 fell from 219
to 78 ms. Steady decode rose from about 259 to 637 token/s.
With grouped-query attention, an interleaved run of the same 110 prompts
measured 630 to 648 steady decode token/s and 77.2 to 76.5 ms p95.
Profiling measured 1.51 ms per decode step on the GPU, down from 1.57 ms
before grouping the query heads. Attention fell from 199 to 144 µs per step.
The INT8 projections and their fused epilogues account for 1.27 ms. The decode
step runs 237 kernels, down from 357 before decode fusion.
Packed INT6 and INT8 Tensor Core trials with quantized activations took longer
than the W8A16 projections. Native INT4 reduced projection latency, but the
tested mixed-precision profiles exceeded the chrF2 drop threshold, including
the variant that scaled only the middle layers' gate/up weights.
Fusing residual addition and RMSNorm into the projections ran slower than
grouped-query attention alone in the interleaved benchmark. A low-rank
vocabulary shortlist with INT8 rescoring hit the decode budget on the
profiling prompt, so the output head still scores the full vocabulary.

The default unquantized BF16 profile uses CUDA Graphs and
grouped-query attention. Single-token projections use tiled BF16 matrix-vector
multiplication with FP32 accumulation. The fused epilogues apply SwiGLU and
reduce the full vocabulary after the repetition penalty. Longer prefill
buckets use BF16 PyTorch matmul. A read-only scan of the 3.58 GB of BF16
matrices took 2.35 ms with separate projections and 2.24 ms in fused projection
order. On the 1,200-case quality gate the optimized BF16 path reached 369
token/s end to end and 41.4 ms median request latency.
On the 110 matched prompts with a 256-token budget, the unquantized path
increased steady decode from 241 to 392 token/s and reduced request p95 from
219 to 122 ms. With CUDA Graphs and cuBLAS projections a decode step took
2.80 ms on the GPU. The tiled projections and fused epilogues reduced it to
2.55 ms and reduced the kernel count from 301 to 237.

The forced aligner is a single prefill forward (no decode) →
prefill-bound → do **not** apply W8A16.
Its real win is **fused RMSNorm** (same patch as the ASR path),
default-on via `--timestamp-fused`: **~1.4x** on the per-segment align forward
(interleaved A/B 34.7→25.0ms; ~1.39x on short realtime-length segments).
**Linear fusion is NOT applied to the aligner.** A 3-trial interleaved A/B +
isolated-GEMM sweep (2026-05-30, discrete GPU) decomposed the win: `fused_rmsnorm`
alone is **1.39x** on short segments and carries essentially all of it;
`fused_linears` adds only ~4% on short segments and is
**net-neutral-to-negative on long windows** (0.98x). Root cause: linear
fusion's only benefit is kernel-LAUNCH-count amortization (3→1 qkv, 2→1
gate/up) — the `.split` into strided views is free (fused-matmul ms ≈
fused-matmul+split ms across all seq), so once the GEMMs are compute-bound
(large seq) the larger fused matmul is a wash and occasionally a slight cuBLAS
kernel-selection loss; in the attention-dominated long forward the linear is a
sub-1% slice. fused_linears was also the larger argmax-drift source (0.32s
alone vs 0.08s for rmsnorm), so dropping it is quality-neutral-to-better. W8A16
needs fused linears, but the aligner never uses W8A16, so the aligner's
`from_pretrained` now rejects a `fused_linears=` kwarg. Not bit-identical —
bf16 argmax flips shift `<=~1%` of timestamps by `<=0.16s` (1-2 segment-time
units) with **no word-count change** (validation: fused_rmsnorm 99.7% per-word
byte-identical vs the official golden, max drift 0.08s) — so it diverges from the exact `_assert_same` parity golden
(an *implementation*-parity gate) but is well inside perceptual timestamp
tolerance, the same trade the ASR fused stack already makes vs CER. FA2 and a
hand-written block-local encoder attention were measured **flat** (encoder cost
is window-independent: 6s vs 30s window both ~31-34ms), so don't pursue them.
Measure the aligner forward with an **interleaved A/B** (both models resident,
alternating per call) — a sequential all-A-then-all-B run is confounded by GPU
thermal throttling and falsely reported ~1.0x.

Known-language prompts are opt-in; auto language stays default.

### BF16 translation operator profile

The request starts with prompt rendering and tokenization, which took 0.23 ms
in the warmed 36-token example. The Transformers generation setup added about
2.1 ms before the first token in that example. The native path accepts only the
supported greedy options and standard checkpoint generation settings. It
checks padding before replay, while custom generation settings and padded
inputs go through Transformers. The native path copies just the generated
token IDs back to the CPU for tokenizer decode.

The measured prompt lengths in the 1,200-case set were at most 96 tokens.
There were 639 prompts through length 32, 386 from 33 through 48, and 175
longer prompts. Intermediate buckets such as 48 and 96 reduce padded GEMM work.
Bucket padding copies an existing token, so the padding adds no member to the
repetition set. Causal prefill prevents it influencing the selected last prompt
position. Subsequent attention reads only positions through the current token.

The original 64-token prefill replay launched 923 GPU operations. The profile
included 128 decoder GEMMs at 2.84 ms, 32 SDPA calls at 0.22 ms, 129 RMSNorm
operations at 0.29 ms, and 417 generic elementwise launches at 0.65 ms. It
also included 68 indexed operations, 65 concatenations, and 77 vectorized
elementwise launches. The vocabulary projection works on the single last
prompt row and took 0.28 ms. The fused
QKV preparation kernel reads a projected head, applies RoPE and RMSNorm, then
writes either a Q row or its K/V cache slot. It removes the separate rotation
temporaries and indexed cache copies. Its generated PTX uses one warp per
head and token, with local shuffles and zero shared-memory barriers. With
this fusion and the 48-token bucket, the same input used 443 GPU operations
in the interleaved probe.
Compiling the entire prefill lowered the warmed latency further in the probe
and cost 43 s for the first uncached compile.

The decode trace below averages five replays of the original BF16 graph for
the 36-token example. Projection bytes are the exact BF16 matrix sizes. They
describe logical traffic, which can be served from cache or device memory.

| Stage | Calls per token | Weight bytes | GPU time |
| --- | ---: | ---: | ---: |
| QKV | 32 | 403 MB | 264 µs |
| Attention and KV update | 32 | | 94 µs |
| Attention output | 32 | 268 MB | 189 µs |
| Gate/up and SwiGLU | 32 | 1,611 MB | 942 µs |
| MLP down | 32 | 805 MB | 500 µs |
| Vocabulary and local maxima | 1 | 495 MB | 278 µs |
| Residual, RMSNorm, and embedding | 65 | | 89 µs |
| Rotary phases | 9 | | 9 µs |
| Final argmax and token state | 1 | | 3 µs |
| Copy | 1 | | 0.6 µs |

Projected weights make up about 92% of the summed kernel time. The generated
PTX uses vectorized global loads, FP32 multiply-adds, and warp shuffles for
the BF16 projections. QKV and O use four output rows and 256 input columns
per tile. The down projection uses eight rows and 2,048 columns. Gate/up
processes four pairs across 1,024 columns per iteration, and the output head
uses 16 rows across all 2,048 columns. Each projection rounds its FP32
accumulator back to BF16 at the output boundary.
Explicit Gluon warp layouts reduced the three projection microbenchmarks by
about 1 µs per layer in total. In the interleaved test they moved steady
decode from 410 to 415 token/s and p95 from 115.1 to 113.4 ms. The deployed
implementation uses the existing Triton compiler path to avoid an opaque
custom operator for this gain.

The attention kernel uses tensor-core dot products and online softmax. Its
first tile initializes the softmax directly. Subsequent
tiles update its running maximum, denominator, and weighted value sum. The
64-token tile kept identical outputs in the synthetic comparison through
position 1,023. Increasing the tile to 128 helped at long contexts and was
slower at the shorter positions common in the translation set.

The output head applies the repetition penalty before reducing each tile.
The final argmax updates the result slot, the decode position, and the seen
token bitmap. Copying EOS to pinned host memory and synchronizing the stream
took about the same time per step as reading the token directly. Returning
only the generated slice avoids a separate GPU concatenation for each request.

On the same 110 warmed BF16 prompts, the new request path reduced median
first-token latency from 6.21 to 4.03 ms and request p95 from 122 to 115 ms.
Steady decode went from 392 to 402 token/s, and end-to-end throughput went
from 364 to 390 token/s. The full 1,200-case gate measured 392 token/s end to
end and a median request wall time of 38.4 ms. Peak CUDA tensor allocation
on that gate rose from 3,513 to 3,521 MiB with the additional prompt buckets.

### Decode startup and translation scheduling

The default RoPE path captures the decode loop directly. It precomputes the
cosine and sine tables once per cache capacity. The tables cost 256 KiB at
512 positions and 512 KiB at 1,024 positions. Each layer combines the BF16
residual addition and RMSNorm in a vector kernel, with the existing QKV,
attention, MLP, and vocabulary kernels. A final reduction writes the chosen
token, position, results, and repetition state in one launch. The profiled
step used 230 GPU operations and took about 2.51 ms. With an empty
TorchInductor cache and a shared Triton cache, the first BF16 request after
model load fell from 18.3 s to 1.5 s. The service’s three-prompt BF16 prewarm
in the WebSocket fixture fell from 4.21 s to 1.37 s.

With the same 110 warm BF16 prompts, steady decode rose from 402 to 410
token/s and request p95 fell from 115 to 111 ms. In a separate actor test
using the real BF16 translator, an ASR event finalized a preview 50 ms into
its 700 ms debounce. The median time from that event to stable translation
fell from 667 ms to 17 ms with identical text. The worker wakes when the
preview is cancelled. Two simultaneous requests for the same prewarm key now
submit one model warmup. The actor still gives any active preview priority
and runs only one model call at a time.

Prompt-cache and vocabulary experiments tested ways to reuse weights at the
same precision. Across the OPUS set, the median common prefix by target was
18 tokens at a median prompt length of 32, with zero duplicate full prompts.
In the prefill shape probe, 16 tokens took 3.92 ms and 32 took 3.47 ms. The
smaller GEMM shape alone failed to show a gain for prefix reuse. An exact
score-bound screen for the vocabulary retained effectively 100% of candidates
on 272 held-out decode states across the tested column splits. The weight-packing
trial also favored the current fused-linear initialization. The proposed
concatenation took 3.32 ms for the full set against 3.06 ms for the current
copy loop.

### Prefill work and BF16 weight traffic

The captured prefill and decode share the same layer loop and residual
normalization kernel for the default RoPE profile. Prefill uses all rows for
K/V and normalizes just the last real prompt row before projecting to the
vocabulary. This reduced GPU operations in the representative prefill replay
from 443 to 370. In an interleaved test of 110 prompts with identical buckets,
prefill plus first-token selection fell from 3.86 to 3.73 ms at the median.

Single-request tokenization keeps the IDs on the CPU until the CUDA graph
copies them into its prompt buffer. The padding check runs on the original
IDs. The interleaved first-token dispatch test measured 3.86 to 3.68 ms
including the ID transfer. A single row with an explicit all-ones mask also
qualifies for the direct graph. The test measured 4.91 ms through Transformers
and 3.80 ms through direct dispatch for that case.

The final three-way comparison interleaved 110 warmed prompts three times
in one process. It included tokenizer work and host transfer. The previous
path, fused prefill with GPU inputs, and fused prefill with CPU inputs had
first-token medians of 4.260, 4.151, and 4.031 ms. The previous and final
request p95 were both 113.5 ms. End-to-end throughput was 391 to 392 token/s.
The paired GPU-only decode step measured 2.488 ms before and 2.494 ms after.
The separate 1,200-case runs had higher timing variation, so the paired
measurements provide the speed comparison.

The GPU granted transparent CUDA memory compression, but the scan of the
same 3.58 GB of weights took 2.34 ms with compression and 2.29 ms in the
ordinary allocation. A separate lossless BF16 format packed the sign and
mantissa plus a four-bit exponent delta. It kept full BF16 blocks for the
exceptions. It reconstructed the sampled matrices bit for bit and consumed
about 77% of the original bytes including metadata. The unpacking cost made
the output and MLP down projections slower. The packed vocabulary prototype
reduced the complete decode step from 2.496 to 2.421 ms. Its warm runtime
needed about 364 MiB of extra device memory alongside the original weights
for embeddings and fallback generation.

An L2 policy for the beginning of the vocabulary weights improved the paired
decode microbenchmark by 6 to 12 µs per step. Reserving L2 also affects the
cache available to other work in the process, so the prototype results apply
to the isolated translator. The production path uses the default L2 policy.
See the CUDA descriptions of [compressible memory](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/virtual-memory-management.html)
and [L2 cache policies](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/04-special-topics/l2-cache-control.html).

### Single-request BF16 decode overlap

A single greedy decode step reads 3,581,878,272 bytes of BF16 projection
weights, including the vocabulary head. At a rated bandwidth of 1,792 GB/s,
that is 2.00 ms per token, or about 500 token/s for a dense decode that
streams those weights from device memory. A read-only CUDA Graph on the
same matrices and in projection order took 2.26 ms, or 442 weight scans/s.
These estimates exclude attention, normalization, and token selection.

The single-request BF16 decode graph now uses CUDA programmatic dependent
launch. Projection kernels can load their first weight tile before waiting
for the previous kernel. Each consumer waits before reading activations,
KV state, or token state written by earlier kernels. The overlap requires
no extra weight allocation and applies to the native fixed-RoPE graph.
See [CUDA programmatic dependent launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html).

In the 32-, 48-, and 64-token prefill buckets, one BF16 tensor-core kernel
computes gate/up and SwiGLU. It loads the activation tile once for both
projections, accumulates in FP32, and writes the BF16 SwiGLU result.
The QKV, attention output, and MLP down projections split the input
dimension across thread blocks to give the GPU more work in parallel.
A reduction sums their FP32 partials before rounding to BF16. Across the
32 layers, gate/up and SwiGLU took 0.15 to 0.20 ms less. At 48 tokens the
MLP down projections alone fell from 1.04 to 0.59 ms.

In three interleaved passes over 110 OPUS prompts, warmed steady decode
rose from 416 to 438 token/s, complete request p95 went from 112.0 to
106.6 ms, and median first-token latency went from 3.95 to 3.37 ms.
The representative 48-token prefill graph fell from 3.92 to 3.05 ms.
Across all 1,200 prompts in one interleaved run, end-to-end throughput
rose from 391 to 414 token/s and request p95 fell from 121.0 to 114.5 ms.
In the separate read-only comparison, alternating the scan and the two
decode graphs took 2.26 ms for the scan, 2.49 ms for the previous graph,
and 2.37 ms for the new graph. The full decode step reached about 96% of
the measured scan rate. Overlap limited to projections reached 419 token/s
in a separate 37-prompt A/B. With an empty Triton cache, the first 36-token
request after model load took 4.29 s including graph capture and kernel
compilation, compared with 3.28 s previously.

The 1,200-case BF16 gate passed with zero new errors and two new warnings
against the official Transformers golden. Mean chrF2 improved in every
direction. Compared with the previous runtime, 1,065 translations were
identical. Splitting the dot products changes the FP32 reduction order.

Embedding and RoPE fusion and fused prefill vocabulary selection gave
no consistent benefit in the request benchmarks. The existing gate/up
and MLP down tiles were among the fastest in the nine-variant sweep.

### Translation graph startup

The short BF16 prefill graph passes the row count to the projection and
reduction kernels at runtime. The 32-, 48-, and 64-token buckets share those
binaries. Gate/up shares a binary between 48 and 64 tokens. The first short
prefill compiles independent projection variants on three host threads.
It uses the same vocabulary projection and argmax kernels for the first
generated token and subsequent decode steps.

In two pairs with reversed execution order, each with an empty Triton cache and
weights already on the GPU, the first token in the 48-token bucket went
from 4.20 to 3.61 s. The total time to return one token from each of the
48-, 32-, and 64-token buckets went from 5.38 to 3.96 s.
Warm first-token median was 3.39 ms and steady decode was 432 token/s in
the paired test. All 1,200 BF16 translations matched the previous runtime.

Graph capture orders the warmup and replay with events between the capture
and caller streams. A separate stream running a roughly 160 ms synthetic
GPU workload no longer delays capture of a trivial test graph. The old
capture waited for that stream to complete in all four trials, while the
new capture returned with work still pending in all four.
With Triton binaries already cached, forcing the real model to recapture
a 48-token prefill graph and generate two tokens under a roughly 320 ms
independent stream workload took 331 ms before the change and 38 ms after
it at the median of four trials. The generated tokens matched.

### Lossless BF16 vocabulary rows

The first packed single-request BF16 graph stored a compact copy of
vocabulary rows whose exponents fit in one fixed 16-value interval. Each packed weight keeps
the sign, all seven mantissa bits, and a four-bit exponent offset. The
vocabulary kernel reconstructs those values in FP32 and reads the original
BF16 weights for the other rows. Embeddings and other generation paths use
the original matrix.

On Hy-MT3-1.8B, 83.6% of the rows qualify. The logical weight and row-map
traffic per output projection fell from 495 MB to 392 MB. The compact copy
adds 296 MiB of resident data shared by both single-request context sizes.
The runtime discards the compact copy and retries with dense BF16 if a
single-request CUDA allocation fails.

On the 110-prompt interleaved A/B, GPU decode took 2.41 ms per step before
the change and 2.35 ms after it. Steady decode rose from 438 to 448 token/s,
and complete request p95 fell from 105.8 to 103.5 ms. All 1,200 BF16
translations matched the preceding runtime. With weights already loaded
and an empty Triton cache, the first token averaged 4.09 s rather than
3.69 s in two pairs with reversed execution order.

### Lossless BF16 gate/up decode

The single-request fixed-RoPE decoder also uses packed rows for each
gate/up projection. It loads the first tile of weights before waiting for
the preceding layer's activations. It reconstructs the BF16 values,
accumulates the projections in FP32, and computes SwiGLU in the same kernel.
Prefill and other model calls use the dense gate/up
weights. A prototype that stored only the compact representation saved
about 249 MiB but raised representative prefill GPU time from 2.99 ms to
4.41 ms. Repacking the dense weights into adjacent gate/up pairs gave no
consistent request-level speedup in the separate A/B.

The fixed-interval gate/up copies added about 782 MiB of CUDA allocator
usage, shared by the two single-request context sizes. Logical gate/up
weight and row-map reads fell from 1,536 MiB to about 1,279 MiB per decode step.
The encoder classifies all 32
layers before copying their compact row counts to the host in one transfer.
With compiled kernels, preparing the copies took 12 ms on the SM120 test GPU.
If a single-request CUDA allocation fails, the runtime releases the
gate/up copies before retrying. A second failure releases the packed
vocabulary as well.

In three interleaved runs over 110 prompts, warmed steady decode rose
from 445 to 460 token/s. GPU decode steps fell from 2.35 to 2.28 ms.
Median first-token latency was 3.38 and 3.35 ms. Request p95 fell from
104.1 to 100.9 ms. All 32 packed projections reconstructed bit-for-bit.
The FP32 reduction order changed, and 1,083 of the 1,200 gate translations
matched the previous runtime. The official chrF2 gate passed with no new
errors, one new warning, and a worst-direction mean drop of 0.108 points.
With weights already loaded and an empty Triton cache, first-token
latency averaged 3.92 s before the change and 4.03 s after it over two
pairs with reversed execution order.

### Row-local BF16 exponents

The encoder chooses a separate exponent base for each row whose largest
and smallest exponents differ by at most 15. One 32-bit metadata word
holds the compact row index and its exponent base. The kernel restores
the original BF16 values and uses the original matrix for wider rows.

Gate/up coverage rose from 265,115 to 346,424 rows across 32 layers
(67.4% to 88.1%). The vocabulary gained another 1,506 packed rows.
The adaptive layout saves another 80.9 MiB of logical reads per decode
step and adds 242.6 MiB of encoded data relative to the fixed-interval
layout. Live CUDA tensor allocations increased by about 261 MiB on the
SM120 test GPU. All 33 matrices reconstructed their original bits.

In three interleaved runs over 110 prompts, steady decode increased
from 463 to 475 token/s and complete request p95 fell from 100.9 to
98.3 ms. The representative GPU decode step fell from 2.274 to 2.230 ms.
Warm first-token medians were 3.55 and 3.59 ms.
With an empty Triton cache and weights already loaded, the first token
averaged 4.09 s before the change and 4.29 s after it in two pairs with
reversed execution order.

### Lossless BF16 attention and MLP down projections

The single-request fixed-RoPE decoder packs QKV and attention output
weights with one exponent base per row. MLP down rows are split into six
groups of 1,024 weights so a wide exponent range affects only its own
group. One packed GEMV handles both compressed and dense groups. It
accumulates in FP32 and rounds the result to BF16. The encoder retains
the original weights for prefill and dense fallback.
The packed projection kernels mark streamed weight loads for early L1
eviction so shared activations can stay cached. In the measured variants,
bypassing L1 or splitting the shorter QKV and attention output rows
increased total decode time.

Across 32 layers, grouping the down projection cuts its logical weight
and metadata reads by 188.1 MB, compared with 130.4 MB for whole rows.
The three projection caches add 969 MiB of live CUDA tensor allocations
on the SM120 test GPU. With compiled kernels they take about 18 ms to prepare
and are shared by both single-request graph capacities. On CUDA allocation
failure, the runtime drops these caches before retrying, then drops the
gate/up and vocabulary caches on subsequent failures.

In three interleaved runs over the same 110 prompts, warmed single-request
decode sustained 480 token/s with the preceding runtime, 511 with the
new projection copies, and 526 with early weight eviction. Representative
GPU decode steps took 2.226, 2.080, and 2.011 ms, respectively. Request p95
fell from 96.2 to 87.6 ms and median first-token latency stayed at 3.21 ms.
All 129 packed matrices reconstructed their original BF16 bits. A changed
FP32 summation order can change the chosen token. The 1,200-case
stock-model chrF2 gate passed with no new errors, two new warnings, and a
largest directional mean drop of 0.076 points. Against the preceding
BF16 runtime, 1,089 of the 1,200 translations matched exactly.
With weights already loaded and an empty Triton cache, the first token
averaged 3.96 s before the change and 4.27 s after it in two pairs with
reversed execution order.

The projection weights and row maps account for 2.792 GB of logical reads
per decode step. If they all go to DRAM at the card's rated 1,792 GB/s,
those reads alone take 1.558 ms. In a representative GPU-only A/B with the
same layout and matrix order, a read-only checksum graph took 1.883 ms and
the complete decode graph took 1.994 ms. That leaves 0.111 ms between the
two graphs.
The rated-bandwidth calculation assumes peak throughput and excludes KV,
activation, and output traffic.

### Earlier overlap between BF16 decode projections

Attention and residual RMSNorm now signal their dependents before waiting
for their inputs. Projections with programmatic dependent launch can load
weight tiles while the preceding work finishes. RMSNorm also reads its
scale before waiting for the residual and update. The graph synchronizes
before consuming any result from an upstream kernel.

On the SM120 test GPU, three interleaved runs over 110 prompts sustained 508
then 541 token/s. Request p95 fell from 92.8 to 86.9 ms and the warm
first-token medians were 3.32 and 3.31 ms. The representative GPU step
fell from 2.006 to 1.893 ms. All 330 paired translations matched, as did
all 1,200 outputs in the stock-model quality gate compared with the
preceding runtime.
With loaded weights and an empty Triton cache, first-token latency was
4.44 to 5.20 s before the change and 4.22 to 4.41 s after it across two
pairs with reversed execution order.

A separate read-only experiment scanned 2.792 GB of contiguous data in
1.64 ms. Splitting the same buffer into 129 launches matching the weight
sizes raised that time to 1.80 ms. A serial scan of the actual mixed
weight layout took 1.90 ms, and the complete overlapped decode graph
took 1.86 ms on the same prompt. The serial scan measures that launch
schedule and layout. The ideal 1.558 ms from the rated bandwidth
still excludes kernel scheduling, KV traffic, and computation.

### Device-side token loop and full gate/up prefetch

The packed single-request graph can run its existing decode step inside a
CUDA conditional loop. The GPU checks EOS and the absolute position limit
before the first decode step and after every step. The host reads the
final position once and copies the valid output slice. The one-token
path still returns directly from prefill. The host loop is the fallback
when the CUDA bindings, the NVRTC library, or conditional graphs are
unavailable. Captures with memory operations also use the host loop.
A device-to-device copy node crashed the tested driver during conditional
graph instantiation.

The packed gate/up kernel loads all four weight tiles before waiting
for its input activation. It accumulates the same tiles in the original
FP32 order. Prefetching additional MLP down tiles increased decode time
in the full-graph experiment.

On the SM120 test GPU, three interleaved runs over 110 prompts sustained 549
then 574 token/s. Request p95 fell from 84.8 to 80.9 ms and warm
first-token medians were 3.27 and 3.28 ms. The representative GPU
step fell from 1.900 to 1.869 ms. A separate controlled replay measured
1.896 ms with queued graph launches, 1.935 ms with a host stop check
after every launch, and 1.905 ms with the CUDA conditional loop.
The complete GPU graph took 1.830 ms in the separate weight-traffic
comparison. The rated-bandwidth calculation for the same 2.792 GB per
step remains 1.558 ms.

All 1,200 gate translations matched the preceding runtime. The
stock-model quality gate, single-request WebSocket path, and
low-memory BF16 retry passed.
With the model already loaded and an empty Triton cache, the first
token took 4.43 s before and 4.51 s after the change on average in two
pairs with reversed execution order.

### Short exponent groups and paired gate/up prefetch

The packed vocabulary and gate/up projections use an independent
exponent base for each group of 512 consecutive BF16 weights. A group
whose exponents span more than 15 still uses the original weights.
This reduces logical reads by 45.7 MB per step and adds 154.3 MiB to the
packed weight and row-map caches.

Gate/up restores each pair to a single 32-bit word during prefetch. It
expands the two BF16 values to FP32 after the activation becomes
available and accumulates in the original order. In the corresponding
four-group prototype, this lowered the allocated registers per thread
from 181 to 144. Both reconstruction routines reproduced the original
BF16 bits across all 129 projection matrices.

In three interleaved passes over 110 prompts, steady single-request
decode rose from 586 to 605 token/s. Request p95 fell from 80.6 to
78.4 ms, and median warm first-token latency was about 3.1 ms. All
1,200 translations matched the previous runtime and passed the
stock-model quality gate. The WebSocket translation path and
low-memory fallback passed as well.
With the model already loaded and an empty Triton cache, first-token
latency averaged 4.47 s before and 4.37 s after the change across
two pairs with reversed execution order.

The separate weight-traffic experiment measured 2.746 GB per token and
a complete GPU decode step of 1.751 ms. At the test GPU's rated memory
bandwidth, the weight and row-map traffic alone accounts for 1.532 ms
per step.

### Pipelined down projection and short-prefill QKV reduction

The single-request down projection issues the first group's weight
loads before waiting for the input activation. It holds one additional
group of BF16 pairs while accumulating the preceding group. The dot
product visits the groups in their original order.

In the 32-, 48-, and 64-token prefill buckets, the QKV preparation kernel
reduces the split-K partials before applying RoPE and writing the KV
cache. It uses the standalone reduction's pairwise FP32 addition order
and rounds to BF16 before RoPE. The rotated half comes from the result
it already loaded. This removes a separate QKV reduction launch and
the intermediate BF16 matrix in each layer.

In five interleaved passes over 110 prompts, steady single-request
decode rose from 599 to 603 token/s and request p95 fell from 78.84
to 78.12 ms. Warm first-token medians were 3.195 and 3.168 ms. GPU
prefill time fell by 55, 40, and 38 microseconds for the 32-, 48-,
and 64-token buckets. All 550 paired translations matched. The complete
GPU graph took 1.763 ms in the separate weight-traffic comparison,
with a rated-bandwidth estimate of 1.532 ms for 2.746 GB per step.

All 1,200 quality-gate translations matched the preceding runtime.
The CUDA regression covers the split-K addition order with partials
that cancel. The WebSocket and limited-memory fallbacks passed.
With weights loaded and an empty Triton cache, the first token took
4.46 s before and 4.54 s after the change on average in two pairs with
reversed execution order.

In an independent synthetic test, an L2 eviction priority shortened
rereads of 8–16 MiB buffers after a 2.746 GB intervening scan on the
SM120 test GPU. The best selective policy in the complete model saved about
4 microseconds per decode step. Other layouts for adjacent mantissas
and exponent offsets gave mixed timings across context lengths.

### Gate/up weight loads and FP32 reduction layout

The single-request BF16 gate/up kernel assigns a warp to consecutive
weight pairs during prefetch and accumulation. It then changes layouts
for the FP32 row reduction, preserving the previous addition order
before rounding to BF16. The compiled kernel uses 96 registers per
thread, down from 144, with 9 block barriers in the generated PTX,
down from 33. This raises the register-limited residency from three to
five blocks per SM.

For 2,048-wide inputs, the QKV and attention output projections use a
compiler register budget of 88 per thread and the vocabulary projection
uses 96. In an interleaved test against the new gate/up kernel alone, the
combined limits moved the GPU step from 1.760 to 1.751 ms and steady
decode from 596.5 to 598.9 token/s. All 550 paired translations matched.

On the SM120 test GPU, five interleaved passes over 110 prompts with both
changes raised steady decode from 594.5 to 602.3 token/s and lowered
request p95 from 79.17 to 77.45 ms. All 550 paired translations matched.
The representative GPU step fell from 1.790 to 1.756 ms. A separate
weight-traffic comparison measured 1.771 ms for complete decode.
The 2.746 GB of logical weight and row-map reads account for 1.532 ms
per token at the rated bandwidth.
All 1,200 stock-model gate cases matched the preceding runtime with the
same quality warnings. The WebSocket and low-memory retry passed.
With the model loaded and an empty Triton cache, the first token averaged
5.13 s before the changes and 4.85 s after them in two pairs with reversed
execution order.

A vocabulary prototype with three exponent bits and a sparse bitmap
reconstructed every BF16 weight exactly. It reduced exponent and
metadata reads by 13.85 MiB per step and increased complete decode time
by about 93 microseconds. Persistent gate/up blocks also increased
complete decode time across the tested grid sizes. A faster load layout
with its own summation order changed five of 110 translations.

### Separate packed and dense attention output rows

For the single-request 2,048-wide attention output projection, each
thread block reads either packed weights or a contiguous copy of the
dense BF16 rows. The original row index is used when storing results.
The reduction retains the mixed-row kernel's FP32 addition order.
Packing uses the existing inclusive row rank to build both lists.
Across 32 layers the dense copies add 36.5 MiB of CUDA allocations.
Allocation failure for the extra copy keeps the mixed-row kernel.

Five interleaved runs over 110 prompts moved steady decode from
601.4 to 608.4 token/s and request p95 from 77.50 to 76.62 ms.
The representative GPU step went from 1.748 to 1.728 ms in this test.
All 550 paired translations matched.

With 48 decode steps per replay and initial prompts of 25 to 187 tokens,
the conditional GPU loop took 1.736–1.750 ms per step. A contiguous
scan of the same 2.746 GB of bytes took 1.613 ms, or 1,703 GB/s. The
rated-bandwidth calculation gives 1.532 ms for that traffic.
All 1,200 stock-model quality gate outputs matched the preceding
runtime. The WebSocket and low-memory retry passed.
With the model loaded and an empty Triton cache, the first token
averaged 4.55 s before the change and 4.74 s after it across two pairs
with reversed execution order.

A four-step trace of the preceding conditional decode graph measured
about 5 microseconds per step with no active kernel. Fusing the initial
token and rotary table lookups and the projection residual adds saved
about 12 microseconds in a separate GPU replay. The corresponding
request throughput gain was about 0.2%.

A lossless exponent escape code raised packing coverage from about 85%
to 97% in sampled attention output rows. The fastest tested complete
decode graph using that code was about 31 microseconds slower per step.

### Gate/up blocks with fully packed pairs

The single-request gate/up encoder puts pairs with all eight lossless
weight groups packed together. These pairs account for 80.1% of the
model's gate/up outputs. Complete blocks of these pairs can compute
weight addresses from the row and group indices. Blocks that need the
mixed-row loader get the lowest block IDs. The kernel writes activated
values at the original pair indices and preserves the FP32 reduction
order. The permutation adds 0.75 MiB across 32 layers. If preparation
of the permutation runs out of memory, packing uses the mixed-row layout.

Five interleaved passes over 110 prompts raised steady decode from
603.1 to 610.2 token/s and reduced request p95 from 79.98 to 78.95 ms.
The representative GPU step went from 1.729 to 1.709 ms. All 550
paired translations and 1,200 stock-model quality gate outputs matched.

For 48 decode steps per replay with initial prompts of 25 to 187 tokens,
the conditional GPU loop took 1.713–1.736 ms per step. Matched baseline
medians were 1.727–1.759 ms. The weight and index traffic is about
2.747 GB per step, or 1.533 ms at the test GPU's rated bandwidth.
A contiguous scan of the same byte count took 1.612 ms. The WebSocket
and low-memory retry passed. With the model loaded and an empty Triton
cache, the first token averaged 5.12 s before the change and 5.80 s
after it across two pairs with reversed execution order.

After grouping gate/up pairs, the byte-permute encoding prototype
added about 2 microseconds to the representative GPU step. Grouping
MLP down rows saved about 20 microseconds in a separate GPU replay
and improved warmed request throughput by about 0.3%.

### Joint decode and startup pass

MLP down uses the same row ordering as gate/up. Fully packed rows use
direct addresses, mixed blocks receive the lowest block IDs, and both
paths use the same one-group lookahead and FP32 accumulation order.
The MLP down row indices add 0.25 MiB across 32 layers.

The single-token graph gathers the embedding and both rotary rows in
the first RMSNorm kernel. Short prefill merges the attention output
and MLP down split-K reductions into residual RMSNorm. The final
short-prefill normalization reads the last prompt row directly. The
split-K reductions keep the prior FP32 order and BF16 rounding points.

Four interleaved passes over 110 prompts tested the individual changes
and the combination. The combined prototype moved steady decode from
616.8 to 623.4 token/s, with exact matching translations. Five passes
with the integrated runtime moved steady decode from 579.7 to
584.5 token/s, request p95 from 80.13 to 79.59 ms, and median warmed
first-token latency from 3.329 to 3.292 ms. All 550 paired translations
matched. Resampling prompts as groups gave a 95% bootstrap interval
of 0.47% to 1.16% for the throughput improvement in that run.

The conditional GPU loop took 1.696–1.724 ms per step across prompts
of 25 to 187 tokens. A contiguous scan of the same 2.747 GB took
1.599 ms. Across sampled gate/up, MLP down, and vocabulary weights,
32-weight groups with three-bit codes and a four-byte index would
require about 12.22–12.27 bits per weight even before storing their
exponent dictionaries. This estimate includes the dense fallback.

The 1,200-case stock-model gate matched the preceding runtime on every
translation. The row-order tests, WebSocket path, and low-memory
retry passed. Starting prefill compilation during decode graph setup
saved 144 ms in one empty-cache pair and cost 20 ms in the reversed
pair. The integrated runtime compiles prefill after the decode graph.
With model weights loaded and an empty Triton cache, the first token
averaged 5.09 s for the preceding runtime and 5.53 s for the selected
combination in two pairs with reversed execution order.

### Separate QKV rows and paired FP32 accumulation

The single-request QKV projection uses the separated-row kernel. It
reads packed rows at direct addresses and gathers the exceptional rows
from the original BF16 matrix. The row map stores each result in its
original position. MLP down keeps its even and odd FP32 accumulators in
a register pair through the grouped loop and updates both with
`fma.rn.f32x2`. The column reduction and BF16 rounding follow the same
order.

Five interleaved passes over 110 prompts raised steady decode from
621.4 to 635.7 token/s and reduced request p95 from 74.43 to 72.84 ms.
The representative GPU step fell from 1.691 to 1.654 ms. All 550 paired
translations matched, as did all 1,200 stock-model quality gate outputs.
The device-side conditional loop measured 1.659–1.687 ms per step
across the four context lengths, compared with 1.696–1.710 ms for the
baseline. A contiguous scan of the same 2.747 GB took 1.612 ms.
The WebSocket and low-memory retry passed.
With model weights loaded and an empty Triton cache, the first token
averaged 6.14 s before and 6.12 s after the changes in two pairs with
reversed execution order. The two pairs moved in opposite directions.
Combining vocabulary tile maxima and indices, changing the QKV
register budget from 88 to 80, and trying both together all stayed
within 1 microsecond of the selected GPU step in a separate paired
test over 110 prompts.

### Token-axis tiling for single-request BF16 prefill

The fused gate/up projection uses 32 prompt rows per thread block and
tiles the prompt and output dimensions independently. A 96-token
prefill launches 288 blocks across those two dimensions, with 64
output columns per block. The 32-, 48-, 64-, and 96-token buckets
share the gate/up binary. The 96-token bucket also uses the existing
split-K projections and fuses their reductions into the attention
and residual kernels.

In five interleaved passes over 58 prompts of 65 to 96 tokens, warmed
first-token latency fell from 4.776 to 3.979 ms at the median, with
the same first token in all 290 comparisons. The 96-token GPU
prefill replay fell from 4.449 to 3.699 ms. The 48- and 64-token
replays fell from 2.970 to 2.902 ms and from 3.189 to 3.113 ms.
Over 550 complete requests on the broader prompt sample, p95 fell
from 78.17 to 77.43 ms. The paired 95% bootstrap interval for steady
decode throughput was -0.23% to +0.52%.

The 96-token branch changes the FP32 accumulation order. It changed
14 of 1,200 translations relative to the previous runtime, all in
that bucket. The official Transformers quality gate passed with
the same error and warning flags. The worst directional mean chrF2
drop against the golden was 0.0713 points, below the 0.5-point
threshold.

The device-side decode loop took 1.731–1.760 ms per step across
four prompt lengths. Interleaved contiguous scans of the same
2.747 GB took 1.610–1.712 ms. The matched step-to-scan latency gaps
were 2.8% to 8.8%. Gate/up and MLP down warp-local layouts and
alternative final vocabulary reductions did not improve full-request
performance in the paired tests.

With the weights loaded and an empty Triton cache, the first token
for a 69-token prompt averaged 5.31 s before and 5.25 s after the
change in two pairs with reversed execution order. The WebSocket and
limited-memory fallback passed.

## Single-request BF16 translation optimization

1. Freeze the model, prompt sample, generation options, and baseline runtime.
   Interleave the baseline and candidate in one process. Record warmed
   first-token latency, steady decode, request p95, and separate cold starts
   with model weights loaded and an empty Triton cache.
2. Time the actual conditional GPU loop across short and long contexts.
   Compare it with a contiguous scan of the same byte count and the rated
   bandwidth estimate. Use those measurements to prioritize weight traffic
   and the time between prefill and the first generated token.
3. Estimate the bytes of any proposed weight encoding before prototyping,
   including metadata and dense fallback. Check decoded BF16 bits and FP32
   accumulation order. Measure candidate kernels alone to diagnose their
   costs, then measure the baselines, individual changes, and combined
   runtime under the same request workload.
4. Qualify the combined implementation with paired token and latency
   measurements, the 1,200-case stock-model chrF2 gate, WebSocket requests,
   allocation failure retries, and the test suite. Record cold-start and peak
   memory tradeoffs alongside throughput. Repeat the contiguous and decode
   measurements after changing the layout.

With the present weight representation, the difference between the CUDA
conditional loop and contiguous reads is roughly 0.1 ms per step. A larger
speedup would require reducing weight bytes or serving more exact greedy
output tokens per weight read. The continuous scan provides a measured
reference for the current byte count. The bandwidth-derived number accounts
only for weight and index traffic.

## Workflow

1. Profile the real path with `tools/profile_transcribe.py`,
   `tools/profile_decode_named.py`, or `tools/profile_streaming.py`.
2. Continue only if the target is at least 3% of 60s `wall_mean`, or clearly
   improves live active-update p95.
3. Micro-benchmark the exact shape under `/tmp/`; normally require at least
   1.2x speedup.
4. Add an explicit `from_pretrained(..., flag=True)` kwarg and CLI flag.
5. Run CER gates from `@docs/validation_and_regression.md`; stop if
   `delta_abs_mean > 0.3%` or `delta_abs_max > 2%` unless accepted.
6. Keep only if end-to-end median improves at least 3%.
7. Record only publishable aggregate metrics; keep raw audio-derived outputs in
   `local_goldens/` or `/tmp`.

## Dead Ends

Do not reopen without new evidence:

- FlashInfer prefill, FlashInfer BF16 GEMM, tensor-core decode
- Direct SDPA or FlashAttention 2 varlen dispatch for the audio encoder in the
  FlashInfer live profile; older 60s live checks measured no stable win and a
  same-run regression (`~10.6s` direct SDPA, `~10.35s` FA2, `~9.4s` dispatcher
  fallback)
- Audio-feature block caching/reuse under the older sliding live window; hit rate was
  low, assembled features drifted from full recompute, and audio-tower-only
  speedup was only `~1.06x`
- `torch.compile`, HF `StaticCache`, auto `max_new_tokens`
- FlashInfer/Triton `silu_and_mul`, `fused_add_rmsnorm`, RMSNorm replacement
- naive W8A16 prefill GEMM, FP8 KV/cache, FP8 or fused `lm_head`
- folding final RMSNorm into `lm_head`
- HY-MT translation decode via `torch.compile(mode="reduce-overhead")` (inductor
  CUDA graphs around the decode *forward*): **no reliable win** (2026-05-30).
  Measured `0.95x`–`1.09x` across setups; the cleanest isolated thermal-corrected
  sandwich was `0.954x` (a slight regression), and a single naive sequential run
  that first looked like `1.09x` did not survive multi-trial / co-residence
  controls. Root cause: the decode forward is already inductor-fused and
  GPU-bound (per-step kernel launches overlap), so graphing only the forward saves
  nothing while the cudagraph static-input copies + replay sync cost as much as
  they save; the residual `~26%` step overhead is the *Python sampling loop*
  (argmax over the 120818 vocab, repetition-penalty processor, stopping criteria,
  fp32 logits copy), which `reduce-overhead` does not capture. Cudagraph memory
  was fine (0 MB growth over 14 distinct sentence lengths). Reopen only as a
  *full* manual decode-step capture (forward + sampling + EOS handling, like the
  ASR `decode_runtime.py`), which is the only variant that could reclaim that host
  loop — and even that must clear the 1.2x micro-bench bar first.
- `dynamic=True` compile / marking HY-MT prompt length dynamic to cut first-token
  latency: **unnecessary** (2026-05-30). The service prewarms 3 varied-length
  texts for each startup target language (default `Chinese,English`, configurable
  with repeated/comma-separated `--translation-prewarm-target-language`);
  torch.compile automatic-dynamic then generalizes, so subsequent *unseen*
  prompt lengths do NOT recompile (6 distinct unseen lengths measured
  `0.04`–`0.38s` first-call, no 45s stall). Targets outside the startup set are
  prewarmed once before first use, so compile cost does not land in audio ingest
  or final translation drain.
- ASR fused W8A16 `gate_up + silu * up`
- ASR W8A16 on `o_proj`/`down_proj` (out=2048 → Triton GEMV under-occupies, ~50% of
  SMs; no decode speedup) and W8A16 on `lm_head` (~4-5% but CER `delta_abs_mean`
  ~0.315pp, over the 0.3pp gate). Reopen only with a higher-occupancy INT8 GEMV
  kernel / finer-grained lm_head quant.
- Draft-model speculative decode with Qwen3-ASR-0.6B drafting for 1.7B: text CER
  agreement is high (~98%) but **token**-level longest-common-prefix is only
  4.5-16% (0.6B and 1.7B reach the same text via different token splits), so the
  accept rate is too low to help. Reopen only with a token-aligned draft.
- Shrinking the live20 `max_window_sec`: latency is flat (~46ms) because the
  prewarmed graph is fixed-size; <=10s also wrecks CER (>20%). No win.
- Streaming incremental-prefill / cross-step KV reuse: the mechanism is proven
  CORRECT (within-step byte-exact, cross-step CER-viable `+0.25pp`; mrope
  positions are sequential so `rope_deltas=0`; FlashInfer mishandles a
  partial-query-against-cache prefill, so the increment must use SDPA). But it
  delivered **no net latency win** (76 vs 71ms, slightly slower). Root cause,
  now measured: at a steady-state 20s window the prefill sequence is **90% audio
  embeddings, only ~10% text** (260 audio vs 28 text tokens of 288). Cross-step
  KV reuse can only reuse the *text* prefix (the audio slides 0.5s/step), so it
  saves at most ~4ms of the ~42ms prefill — swamped by the `inputs_embeds` rebuild
  + SDPA-increment overhead. Audio feature reuse is its own dead-end (feature
  caching drifts, ~1.06x); this does not apply to the fixed-shape CUDA graph,
  which recomputes the encoder exactly while removing launch overhead. So the
  earlier "~1.4x combined" ceiling was optimistic; the
  reusable fraction is tiny. Do not reopen for single-user; only multi-user /
  much longer text contexts would change the 90/10 split.
- First-decode-token via graph replay instead of the eager warmup forward: the
  per-step warmup runs eager with a *sliced* attention mask (variable shape, not
  graphable); on graph-hit steps it can be replaced by a full-mask graph replay.
  Proven **byte-exact** (sha256-identical transcripts), but only **~2.7% median**
  (best ~4.9%), **below the 3% keep bar**. The profiler's per-section
  `cuda.synchronize()` inflated the eager-warmup estimate (22ms) that made it look
  like ~1.3x; un-profiled the warmup overlaps and is cheap. Reverted.
