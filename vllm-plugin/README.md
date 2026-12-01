# `loop-behind` — vLLM Plugin for Loop-Behind (`LB-K`) & Self-Speculative Decoding

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://xijiegong.com/loopbehind.pdf)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

Official vLLM deployment plugin for **[Loop Behind: Rethinking Where Extra Loops Pay Off in Looped Language Models](https://xijiegong.com/loopbehind.pdf)** (*Xijie Gong, Tonghan Wang*).

**Loop-Behind (`LB-K`)** accelerates recurrent / looped Transformers (e.g., [Dory-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)) on **vLLM** by pipelining $K-1$ in-flight pending tokens with 1 newly admitted token in a single wavefront pass.

In memory-bandwidth-bound decoding (long context or large batch), **LB-2, LB-3, and LB-4 match `Loop=1` decode latency (`1.000×–1.050×`)** while executing full $K$-loop recurrent depth, achieving **`2.50×–2.56×` speedup over standard `Loop=4`** at **`1.00×` KV cache memory** (vs. `3.68×` KV for self-speculative decoding).

---

## Key Highlights

- **One-command `pip install` & isolated vLLM overlay**: never modifies `site-packages/vllm`. Automatically detects your installed `vllm`, applies 5 regex-resilient structural patches, and caches an isolated symlink overlay in `~/.cache/loop-behind/`.
- **Multi-vLLM-version safety**: built-in `loop-behind doctor` dry-runs and syntax-checks all patch anchors against your installed vLLM; cache fingerprints automatically invalidate if you upgrade vLLM.
- **Full `torch.compile(mode=3)` + `FULL_DECODE_ONLY` CUDA Graphs**: opaque custom ops (`torch.ops.vllm.dory_lb_*`) + persistent GPU buffers + zero-padding sparse prelude/coda FlashAttention-3 (`sparse="full_attn"`).
- **Decode-only Loop-Behind (`prefill_mode="normal"`, default) + optional end-to-end wavefront (`prefill_mode="wavefront"`)**: runs standard `Loop=K` prefill at full token budget (exact `Loop=K` prompt KV & first-token logits, ~10× smaller state buffer, `Loop=K`-speed prefill) and switches seamlessly to compiled `FULL` CUDA Graph `LB-K` execution during decode.
- **Generalized $K \in \{2, 3, 4\}$** (`LB-2`, `LB-3`, `LB-4`), **async scheduling**, and **self-speculative decoding** (`Loop=1` draft / `Loop=4` verify with weight sharing & hybrid SWA+Full KV proposer) in a single fair benchmarking framework.
- **Strict GPU Correctness Gate**: verified **5/5 PASS (`0/6` argmax mismatches)** against strict IEEE FP32 (TF32 disabled) reference oracles across `LB-2`, `LB-3`, and `LB-4` (`full_attn`, `rows`, `none`) under `torch.compile(mode=3)`.

---

## Quickstart

### 1. Install

Use a vLLM installation with Dory support. If your vLLM build does not include Dory, install the pinned wheel and apply the patch as shown in the [Dory setup instructions](../dory-interventions/README.md#install).

```bash
# Install into your existing vLLM Python environment (does NOT overwrite vLLM)
pip install loop-behind

# Or directly from GitHub
pip install "git+https://github.com/XijieGo/LoopBehind.git#subdirectory=vllm-plugin"

# Or from a local clone
cd vllm-plugin && pip install -e .
```

### 2. Verify compatibility with your installed vLLM

```bash
loop-behind doctor
```

Expected output:
```text
vLLM version : 0.26.0
vLLM path    : /path/to/site-packages/vllm
Loop-Behind (LB-K) overlay checks:
  [PASS] v1/core/sched/output.py
  [PASS] v1/core/sched/scheduler.py
  [PASS] v1/cudagraph_dispatcher.py
  [PASS] v1/worker/gpu_model_runner.py
  [PASS] model_executor/models/dory.py
Self-Speculative (spec-self) checks:
  [PASS] v1/spec_decode/draft_model.py
  [PASS] v1/spec_decode/llm_base_proposer.py
  [PASS] v1/spec_decode/step3p5.py
  [PASS] v1/spec_decode/utils.py
Overall      : LB-K=COMPATIBLE, spec-self=COMPATIBLE
```

### 3. Option A — Loop-Behind (`LB-2` / `LB-3` / `LB-4`)

**Two-Line Python Usage:**

```python
import loop_behind

# Call BEFORE `import vllm` — automatically builds/reuses ~/.cache/loop-behind/
# prefill_mode="normal" uses standard Loop=K prefill and Loop-Behind (LB-4) during decode
loop_behind.activate(mode="lb4", prefill_mode="normal", sparse="full_attn", allow_async=True)

from vllm import LLM, SamplingParams

llm = LLM(
    model="/path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
    dtype="bfloat16",
    hf_overrides={"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "last_loop"},
    enable_prefix_caching=False,
    async_scheduling=True,
    long_prefill_token_threshold=0,
)
outputs = llm.generate(["The future of looped transformers is"], SamplingParams(max_tokens=128))
print(outputs[0].outputs[0].text)
```

**One-Liner `vllm serve` Launch (`LB-4`):**

```bash
PYTHONPATH="$(loop-behind overlay-path):$PYTHONPATH" \
LOOP_BEHIND_MODE=lb4 \
LOOP_BEHIND_PREFILL_MODE=normal \
LOOP_BEHIND_SPARSE_MODE=full_attn \
LOOP_BEHIND_ALLOW_ASYNC=1 \
VLLM_USE_V2_MODEL_RUNNER=0 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 \
vllm serve /path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --dtype bfloat16 \
  --no-enable-prefix-caching \
  --async-scheduling \
  --long-prefill-token-threshold 0 \
  --hf-overrides '{"n_recurrent_loops":4,"recurrent_kv_cache_mode":"last_loop"}'
```

### 4. Option B — Self-Speculative Decoding (`spec-self`, `Loop=1` Draft → `Loop=4` Verify)

`loop-behind` ships a complete, open-source vLLM implementation of Dory self-speculative decoding featuring **zero-copy GPU weight sharing** (all 399 tensors aliased between target & draft) and a **multi-group hybrid SWA + Full Attention KV proposer**, registered cleanly via vLLM's `vllm.general_plugins` entrypoint (100% no-op unless `LOOP_BEHIND_MODE=spec_self` is set).

**Two-Line Python Usage:**

```python
import loop_behind

# Auto-prepares Loop=1 symlink draft dir, enables weight sharing & hybrid SWA+Full KV proposer
spec_kwargs = loop_behind.activate_spec_self(
    model="/path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
    target_loops=4,
    num_spec_tokens=4,
    share_weights=True,
)

from vllm import LLM, SamplingParams

llm = LLM(
    model="/path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
    dtype="bfloat16",
    **spec_kwargs,
)
outputs = llm.generate(["The future of looped transformers is"], SamplingParams(max_tokens=128))
print(outputs[0].outputs[0].text)
```

**One-Liner `vllm serve` Launch (`spec-self` via auto-plugin):**

```bash
DRAFT_DIR="$(loop-behind prepare-draft --model /path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)"
LOOP_BEHIND_MODE=spec_self \
VLLM_USE_V2_MODEL_RUNNER=0 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 \
vllm serve /path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --dtype bfloat16 \
  --no-enable-prefix-caching \
  --hf-overrides '{"n_recurrent_loops":4,"recurrent_kv_cache_mode":"per_loop"}' \
  --speculative-config "{\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":4,\"method\":\"draft_model\"}"
```

---

## Verified H100 80GB Benchmark Results

All numbers below were measured on exclusive **NVIDIA H100 80GB HBM3** GPUs with real `NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` weights, frozen real corpus slices (`corpus.npy`), **`torch.compile(mode=3)`**, **`VLLM_BATCH_INVARIANT=0`** (FA3 Split-KV enabled), **100% FULL CUDA graph** steady-state decode, prefill synchronization barrier, and 2 independent repeats per point.

### 1. High-MBU Memory-Bandwidth-Bound Sweep (`async=True`, MBU 73–77%)

> At `8K / batch=64`, self-speculative decoding (`3.68×` KV) would require ~93 GiB KV alone and OOMs an 80 GB H100. Loop-Behind uses **`1.00×` KV** and matches `Loop=1` latency within **0.0–5.0%**.

#### Context = 8,192, Batch = 64 (Used KV = 25.2 GiB, Fairness Audit: PASS)

| Method | Med Tok/s | Mean Tok/s (mean±sd) | Rel Time vs L1 ↓ | Speedup vs L4 ↑ | Step ms | Used KV (GiB) | Rel KV ↓ | MFU% | MBU% | Prefill s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Loop=1` (`last_loop`) | 4820.3 | 4836.9 ± 12.2 | 1.000× | — | 13.28 | 25.17 | 1.00× | 4.4% | 76.8% | 7.9 |
| `Loop=2` (`last_loop`) | 3128.2 | 3140.9 ± 42.2 | 1.541× | — | 20.46 | 25.17 | 1.00× | 4.3% | 77.0% | 12.9 |
| `Loop=3` (`last_loop`) | 2321.8 | 2333.9 ± 16.9 | 2.076× | — | 27.57 | 25.17 | 1.00× | 4.3% | 77.4% | 16.6 |
| `Loop=4` (`last_loop`) | 1834.0 | 1840.9 ± 1.8 | 2.628× | 1.00× | 34.90 | 25.17 | 1.00× | 4.2% | 76.9% | 22.1 |
| **`LB-2`** (`full_attn`) | **4685.2** | 4699.5 ± 59.3 | **1.029×** | — | 13.66 | 25.17 | **1.00×** | 6.4% | 74.6% | 13.6 |
| **`LB-3`** (`full_attn`) | **4633.8** | 4653.2 ± 0.8 | **1.040×** | — | 13.81 | 25.18 | **1.00×** | 8.5% | 73.9% | 19.2 |
| **`LB-4`** (`full_attn`) | **4588.9** | 4607.7 ± 14.8 | **1.050×** | **2.50×** | 13.95 | 25.22 | **1.00×** | **10.6%** | 73.2% | 23.1 |

#### Context = 16,384, Batch = 32 (Used KV = 21.6 GiB, Fairness Audit: PASS)

| Method | Med Tok/s | Mean Tok/s (mean±sd) | Rel Time vs L1 ↓ | Speedup vs L4 ↑ | Step ms | Used KV (GiB) | Rel KV ↓ | MFU% | MBU% | Prefill s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Loop=1` (`last_loop`) | 2658.1 | 2668.9 ± 12.2 | 1.000× | — | 12.04 | 21.59 | 1.00× | 2.7% | 75.5% | 8.8 |
| `Loop=2` (`last_loop`) | 1736.5 | 1745.7 ± 5.3 | 1.531× | — | 18.43 | 21.59 | 1.00× | 2.7% | 76.2% | 13.5 |
| `Loop=3` (`last_loop`) | 1290.3 | 1297.3 ± 16.3 | 2.060× | — | 24.80 | 21.59 | 1.00× | 2.7% | 76.5% | 17.6 |
| `Loop=4` (`last_loop`) | 1028.1 | 1033.0 ± 12.6 | 2.585× | 1.00× | 31.13 | 21.59 | 1.00× | 2.7% | 76.8% | 23.2 |
| **`LB-2`** (`full_attn`) | **2658.3** | 2669.9 ± 27.0 | **1.000×** | — | 12.04 | 21.59 | **1.00×** | 4.2% | 75.5% | 14.1 |
| **`LB-3`** (`full_attn`) | **2606.1** | 2619.1 ± 5.3 | **1.020×** | — | 12.28 | 21.59 | **1.00×** | 5.5% | 74.1% | 21.7 |
| **`LB-4`** (`full_attn`) | **2633.8** | 2645.6 ± 0.6 | **1.009×** | **2.56×** | 12.15 | 21.60 | **1.00×** | **6.9%** | 74.8% | 24.8 |

#### Context = 32,768, Batch = 16 (Used KV = 19.8 GiB, Fairness Audit: PASS)

| Method | Med Tok/s | Mean Tok/s (mean±sd) | Rel Time vs L1 ↓ | Speedup vs L4 ↑ | Step ms | Used KV (GiB) | Rel KV ↓ | MFU% | MBU% | Prefill s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Loop=1` (`last_loop`) | 1412.1 | 1417.9 ± 1.9 | 1.000× | — | 11.33 | 19.79 | 1.00× | 1.8% | 75.3% | 9.2 |
| `Loop=2` (`last_loop`) | 929.4 | 934.0 ± 5.7 | 1.519× | — | 17.22 | 19.79 | 1.00× | 1.8% | 76.5% | 15.1 |
| `Loop=3` (`last_loop`) | 679.5 | 683.3 ± 2.4 | 2.078× | — | 23.55 | 19.79 | 1.00× | 1.8% | 75.6% | 20.6 |
| `Loop=4` (`last_loop`) | 548.0 | 550.5 ± 0.4 | 2.577× | 1.00× | 29.20 | 19.79 | 1.00× | 1.8% | 76.8% | 24.7 |
| **`LB-2`** (`full_attn`) | **1412.1** | 1417.8 ± 2.7 | **1.000×** | — | 11.33 | 19.79 | **1.00×** | 2.7% | 75.3% | 15.4 |
| **`LB-3`** (`full_attn`) | **1395.1** | 1401.1 ± 13.1 | **1.012×** | — | 11.47 | 19.80 | **1.00×** | 3.7% | 74.4% | 25.4 |
| **`LB-4`** (`full_attn`) | **1388.5** | 1396.4 ± 29.0 | **1.017×** | **2.53×** | 11.53 | 19.80 | **1.00×** | **4.6%** | 74.2% | 29.0 |

---

### 2. Full Fair Comparison Including Self-Speculative Decoding (8K / Batch = 32, `sync`, Fairness Audit: PASS)

| Method | Stack | Med Tok/s | Rel Time vs L1 ↓ | Step ms | Used KV (GiB) | Rel KV ↓ | Prefill s (Rel ↓) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `l1_last` | `c3/F/sync/last_loop` | 2977.4 | 1.000× | 10.75 | 12.59 | 1.00× | 4.05 (1.00×) | — |
| `l2_last` | `c3/F/sync/last_loop` | 2066.4 | 1.441× | 15.49 | 12.59 | 1.00× | 6.24 (1.54×) | — |
| `l2_per` | `c3/F/sync/per_loop` | 2056.2 | 1.448× | 15.56 | 19.58 | 1.56× | 6.35 (1.57×) | — |
| **`lb2`** (`normal` pf) | `c3/F/sync/full_attn` | **2867.9** | **1.038×** | 11.16 | 12.59 | **1.00×** | **6.26 (1.55×)** | state=23MiB |
| `l3_last` | `c3/F/sync/last_loop` | 1572.5 | 1.893× | 20.35 | 12.59 | 1.00× | 8.64 (2.13×) | — |
| `l3_per` | `c3/F/sync/per_loop` | 1554.3 | 1.916× | 20.59 | 26.57 | 2.11× | 8.50 (2.10×) | — |
| **`lb3`** (`normal` pf) | `c3/F/sync/full_attn` | **2808.0** | **1.060×** | 11.40 | 12.59 | **1.00×** | **8.48 (2.09×)** | state=46MiB |
| `spec_l1_l4` | `c3/F+P/sync/per_loop` | 1911.6 | 1.558× | 67.52 | 46.31 | 3.68× | 19.32 (4.77×) | acc=75.8% |
| `l4_last` | `c3/F/sync/last_loop` | 1279.1 | 2.328× | 25.02 | 12.59 | 1.00× | 11.01 (2.72×) | — |
| `l4_per` | `c3/F/sync/per_loop` | 1294.6 | 2.300× | 24.72 | 33.56 | 2.67× | 10.70 (2.64×) | — |
| **`lb4`** (`normal` pf) | `c3/F/sync/full_attn` | **2870.5** | **1.037×** | 11.15 | 12.59 | **1.00×** | **10.65 (2.63×)** | state=47MiB |

### 3. Prefill Mode & `LB-4` Optimization Summary

- **Whole-model compiled normal `Loop=K` prefill (`prefill_mode="normal"`, default)**: compiles the entire `Loop=K` prefill backbone into a single dynamic TorchInductor graph during engine init (zero per-layer Python overhead), strictly matching native `Loop=K` prefill latency (`LB-2`: `6.26s` vs `6.24s`; `LB-3`: `8.48s` vs `8.64s`; `LB-4`: `10.65s` vs `11.01s`) while delivering exact `Loop=K` prompt representations and shrinking auxiliary state memory from 285 MiB down to **23–47 MiB**.
- **Zero-padding sparse prelude/coda (`full_attn` vs. `dense`)**: cuts `LB-4` wavefront prefill time by **~28–29%** (`16.3s → 11.4s` at 8K/b32, `36.5s → 25.8s` at 16K/b32).
- **Async scheduling (`async=True` vs. `sync`)**: lifts `LB-4` decode throughput by **+25%** at 8K/b32 (`2815.9 → 3532.4 tok/s`, **`1.012×` Loop=1**) and **+18%** at 16K/b32 (`2213.2 → 2606.3 tok/s`, **`1.020×` Loop=1**).

---

## Reproducing Benchmarks & Tests

```bash
# 1. Unit tests (CPU, zero GPU needed)
python -m unittest discover -s tests -v

# 2. Check vLLM compatibility
loop-behind doctor

# 3. Inspect logical KV & Loop-Behind state footprint
loop-behind kv-account --context 8192 --batch 64

# 4. Run a multi-GPU benchmark suite (auto-builds cached overlay + draft symlink)
loop-behind suite \
  --config configs/bandwidth_bound_sweep.json \
  --model /path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --corpus /path/to/corpus.npy \
  --run-dir runs/bandwidth_bound_sweep \
  --gpus 0,1,2,3

# 5. Generate fairness-audited Markdown + CSV report
loop-behind report runs/bandwidth_bound_sweep \
  --markdown-out runs/bandwidth_bound_sweep/REPORT.md \
  --csv-out runs/bandwidth_bound_sweep/summary.csv
```

---

## Documentation

- [Architecture & Systems Design](docs/ARCHITECTURE.md)
- [Fair Benchmark Protocol & Roofline Accounting](docs/BENCHMARK_PROTOCOL.md)
- Archived benchmark summaries: [`results/`](results/)
