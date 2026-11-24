# Fair Benchmark Protocol & Roofline Accounting

## 1. Strict Fairness Rules

Every comparison table produced by `loop-behind report` runs an automatic fairness audit checking:
1. **Identical compilation & kernel stack**: all compared methods share the same `compile_mode` (`mode=3`, Inductor fusion), `VLLM_BATCH_INVARIANT=0` (FA3 Split-KV enabled), BF16 weights, and `async_scheduling` setting (sync and async runs are never compared under a shared denominator).
2. **Exclusive GPU allocation**: `nvidia-smi` is queried before each run; runs with `memory.used > 512 MiB` or `utilization.gpu > 0%` are rejected unless explicitly flagged `--allow-contended`.
3. **Host jitter isolation**: `gc.disable()` during the measured decode window, per-GPU CPU core pinning (`taskset`), capped `OMP_NUM_THREADS=4`, and locked per-`(batch, method)` Inductor cache reuse.
4. **Identical real-token inputs & synchronized decode start**: all requests read disjoint slices from a frozen real corpus (`corpus.npy`) and wait at a prefill barrier so steady-state decode begins at the exact same context length.
5. **Verified CUDA graph execution**: every measured step logs `CudagraphDispatcher.dispatch`; `full_graph_ratio < 1.0` triggers an audit warning.
6. **Verified speculative execution**: `spec` runs fail loudly if `step_draft` is empty or acceptance statistics are absent.
7. **Transparent semantic disclosure**: `last_loop`, `per_loop`, and `LB-K` wavefront have distinct KV/recurrent semantics and are always reported alongside throughput and physical KV footprint.

## 2. Metrics & Roofline Equations

- **Median & Mean Throughput**: reported both from median step time (`Med Tok/s`, immune to OS/scheduler outliers) and aggregate wall time (`Mean Tok/s = sum(N_out) / sum(dt)` across repeats `mean ± sd`).
- **Relative Time vs. Loop=1** (lower is better): $\text{Med Tok/s}(\text{Loop=1}) / \text{Med Tok/s}(\text{method})$.
- **Physical Used KV Memory**: $(\text{num\_blocks} - \text{free\_blocks}) \times \text{page\_bytes}$ directly from vLLM's `block_pool` and deduplicated `kv_caches` storages.
- **MFU & MBU** (H100 SXM5 BF16 peak = `989.4 TFLOP/s`, HBM3 peak = `3.35 TB/s`):
  - Useful model FLOPs per token credit target depth $K$ linear + attention FLOPs (wasted dense pending-row compute is never credited). Because `LB-K` delivers full Loop=$K$ compute in ~Loop=1 wall time, its useful MFU naturally scales up to `~2.5–3.0×` higher than `Loop=1`/`Loop=K`.
  - HBM bytes per step sum weight reads + KV reads (separating full-attention and 1024-token SWA layers) + compact `ENTRY2` I/O.
