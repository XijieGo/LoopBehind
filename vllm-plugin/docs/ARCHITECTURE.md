# Architecture & Systems Design

## 1. Generalized Loop-Behind (`LB-K`)

Dory-4B partitions its layers into three regions:
- **Prelude** ($L_{\text{pre}} = 16$ sublayers: 2 full + 6 SWA attention, 8 MLP)
- **Recurrent block** ($L_{\text{rec}} = 40$ sublayers: 5 full + 15 SWA attention, 20 MLP), executed $K$ times per token
- **Coda** ($L_{\text{coda}} = 16$ sublayers: 2 full + 6 SWA attention, 8 MLP)

In standard `Loop=K` decoding, each decode step executes the recurrent block $K$ times sequentially, loading recurrent weights $K\times$ and scanning the recurrent KV cache $K\times$ from HBM.

In **Loop-Behind (`LB-K`)**, each request pipelines $K-1$ in-flight pending tokens alongside 1 newly admitted token in a single wavefront batch of width $K$:

```text
Step t (LB-4, K=4):
  Row 0: token t-3  (pass 4 -> finalizes recurrent KV, exits pipeline)
  Row 1: token t-2  (pass 3 -> writes pass-3 KV, saves state for pass 4)
  Row 2: token t-1  (pass 2 -> writes pass-2 KV, saves state for pass 3)
  Row 3: token t    (prelude -> pass 1 -> writes pass-1 KV, saves state for pass 2 -> coda -> sample t+1)
```

### Why `LB-K` Approaches `Loop=1` Speed When Memory-Bandwidth Bound
1. **Recurrent weights**: loaded **once** per decode step regardless of $K$ (vs. $K\times$ for ordinary `Loop=K`).
2. **Recurrent KV cache**: with native causal FlashAttention-3 (`q_len = K`, `VLLM_BATCH_INVARIANT=0` enabling Split-KV), all $K$ query rows of a request share a single HBM KV scan inside SRAM — **1× KV reads** instead of $K\times$.
3. **Zero-padding sparse prelude & coda (`lb_sparse = "full_attn"`)**: only the single new row per request needs prelude/coda computation and KV updates. `GPUModelRunner._lb_override_pc_sparse_attn` installs a dedicated `q_len = 1` `FlashAttentionMetadata` and compacted `slot_mapping` (in persistent GPU buffers) for prelude and coda layers. Prelude, coda, and `lm_head` therefore run on exact shape `[B, H]` — **100% identical to `Loop=1`** with zero wasted FlashAttention queries and ~30% faster prefill than dense `LB-K`.
4. **KV footprint**: uses `last_loop` KV semantics (**`1.00×` Loop=1 KV pool**), plus a small context-independent double-buffered compact `ENTRY2` state pool (~60–525 MiB depending on batch & $K$).

## 2. `torch.compile(mode=3)` + `FULL` CUDA Graphs + Multi-vLLM Compatibility

- **Stock-vLLM overlay without modifying `site-packages`**: `loop_behind` auto-detects the installed `vllm` package via `importlib.util.find_spec("vllm")`, applies 5 regex-resilient structural patches (`output.py`, `scheduler.py`, `cudagraph_dispatcher.py`, `gpu_model_runner.py`, `dory.py` — zero edits to `request.py`), compiles every patched file to check syntax, and caches a lightweight symlink overlay at `~/.cache/loop-behind/overlay_<sha256>/`.
- **Automatic vLLM upgrade invalidation**: the overlay fingerprint hashes both `loop_behind`'s patch sources and all 5 target files from the installed `vllm`, so upgrading `vllm` automatically generates a fresh matching overlay.
- **Version diagnostics (`loop-behind doctor`)**: dry-runs all 5 patches in memory against the installed `vllm` and reports exact per-file PASS/FAIL status.
- **Opaque TorchDynamo custom ops** (`dory_lb_ops.py`): `torch.ops.vllm.dory_lb_begin`, `dory_lb_finish`, `dory_lb_begin_sparse`, `dory_lb_finish_sparse` isolate all persistent `lb_state` buffer accesses behind `direct_register_custom_op`, enabling full `torch.compile(mode=3)` + Inductor kernel fusion + `FULL_DECODE_ONLY` CUDA graphs.

## 3. Prefill Modes: Normal `Loop=K` Prefill (Default) vs. Wavefront Prefill

`LOOP_BEHIND_PREFILL_MODE` controls how prompt prefill executes before entering steady-state `LB-K` decode:

- **`"normal"` (default — Normal `Loop=K` Prefill, `LB-K` Decode Only)**:
  - Prompt chunks run through standard `Loop=K` (`last_loop`) via `DoryBackbone.forward_normal_loop` (using cuBLAS, FlashAttention-3, and fused Triton `justnorm`/`slerp_alpha`), completely bypassing the compiled `LB-K` decode graph (`TorchCompileWithNoGuardsWrapper`).
  - **Benefits**:
    1. **Prefill speed matches ordinary `Loop=K`** at full `max_num_batched_tokens` (no 128-token chunk cap, no pending prompt rows, zero `ENTRY2` I/O during prefill).
    2. **Exact `Loop=K` prompt KV & first generated token** (prompt positions $0 \dots P-1$ all finish with final pass-$K$ KV before decode starts).
    3. **~10× smaller `ENTRY2` state buffer** (e.g., ~50 MiB instead of 525 MiB at `batch=64, K=4`), since pending rows only exist during decode ($\le (K-1) B$ rows).
    4. **Clean phase separation in `Scheduler.schedule`**: normal-prefill steps (`lb_step_active=False`) and `LB-K` decode steps (`lb_step_active=True`) never mix in a single forward pass, preserving paused decode entries in `ENTRY2` untouched across online continuous-batching arrivals.
  - Decode ramps from `lb_pending = 0 → 1 → ... → K-1` in $K-1$ steps and enters **100% FULL CUDA Graph** steady-state `LB-K` decode immediately afterward.

- **`"wavefront"` (End-to-End Loop-Behind Prefill & Decode)**:
  - Each request maintains `lb_stages = (s_K, s_{K-1}, ..., s_2)` during prefill with chunk cap `LOOP_BEHIND_PREFILL_CHUNK` (`1` = strict token-by-token wavefront matching `GeneralizedLoopBehindReference.run_sequence`; `128` = chunked wavefront prefill).

## 4. Self-Speculative Decoding (`Spec-self`)

- **KV semantics**: parallel draft verification requires `per_loop` KV (every recurrent loop keeps its own KV cache), so Loop=4 target + Loop=1 draft consumes `3.68×` Loop=1 KV at 8K/b32 (and exceeds 80 GB VRAM at 8K/b64).
- **Weight sharing** (`weight_sharing.py`): verifies bit-exact equality across all 399 Dory parameters and aliases draft parameters to target GPU tensors.
- **Hybrid KV proposer** (`hybrid_proposer.py`): subclasses `(Step3p5MTPProposer, DraftModelProposer)` so Dory's full-attention and SWA draft layers preserve separate KV cache groups during speculative verification/rejection.
