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
  service flags (`--translation-w8a16`, `--translation-fused-rmsnorm`) and
  quantizes gate/up projections only.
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
Translation HY-MT = decode-bound. The default Hy-MT2 service profile is
`fixed_mask` decode + W8A16 (gate/up) + `fused_rmsnorm`.

Hy-MT2 validation on 1200 opus cases (discrete GPU, batch-1 single-user decode,
2026-05-31):

- stock Transformers golden: `644.07s`;
- runtime `generate`: `232.44s`, no new errors, mean chrF drop `0.164`;
- runtime full stack: `161.45s`, no new errors, one new length warning, mean chrF
  drop `0.0279`;
- steady-state ablation: `fixed_mask` **~1.19x** vs `generate`, W8A16 **~1.12x**
  vs `fixed_mask`, `fused_rmsnorm` **~1.13x** vs `fixed_mask`, full stack
  **~1.51x** vs `generate`.

The service's 256-token translation limit is a runaway/latency safety bound, **not** a
speedup: it never binds on subtitle-length text (max 75 tok over 240 cases), so
512→256 changes nothing on real workloads.
See `@docs/realtime_translation_design.md` for the translation golden/gate
workflow.
Only HY-MT gate/up are quantized; q/k/v/o/down under-occupy the int8 GEMV and
were rejected. The forced aligner is a single prefill forward (no decode) →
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
- fused W8A16 `gate_up + silu * up`
- W8A16 on `o_proj`/`down_proj` (out=2048 → Triton GEMV under-occupies, ~50% of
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
