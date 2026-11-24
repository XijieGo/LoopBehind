# Loop Behind: Rethinking Where Extra Loops Pay Off in Looped Language Models

Official repository for **Loop Behind: Rethinking Where Extra Loops Pay Off in Looped Language Models** (*Xijie Gong, Tonghan Wang — College of AI, Tsinghua University*).

## Repository Layout

- [`vllm-plugin/`](vllm-plugin/) — Production-ready, `pip`-installable **vLLM** package (`loop-behind`) implementing:
  - **Loop-Behind (`LB-2` / `LB-3` / `LB-4`)** wavefront execution on **stock vLLM** (`>= 0.26.0`, zero modification to `site-packages/vllm`), with whole-model compiled native `Loop=K` prefill (`prefill_mode="normal"`), zero-padding sparse prelude/coda FlashAttention-3, `torch.compile(mode=3)`, `100% FULL` CUDA graphs, and `async_scheduling`.
  - **Self-Speculative Decoding (`spec-self`)** baseline (`Loop=1` draft → `Loop=4` verify) with zero-copy 399-parameter GPU weight sharing, multi-group hybrid SWA+Full KV proposer, and a zero-side-effect `vllm.general_plugins` entrypoint.
  - **Fair H100 Benchmarking Suite & Roofline Analytics** (`loop-behind suite`, `loop-behind report`, `loop-behind doctor`).

## Quickstart (`vllm-plugin/`)

```bash
# Install directly from GitHub subdirectory (does NOT overwrite your existing vLLM)
pip install "git+https://github.com/XijieGo/LoopBehind.git#subdirectory=vllm-plugin"

# Or from a local clone
git clone https://github.com/XijieGo/LoopBehind.git
pip install -e LoopBehind/vllm-plugin

# Check compatibility with your installed vLLM
loop-behind doctor
```

Two-line Python usage:

```python
import loop_behind
loop_behind.activate(mode="lb4", prefill_mode="normal", sparse="full_attn", allow_async=True)

from vllm import LLM
llm = LLM(
    model="/path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
    dtype="bfloat16",
    hf_overrides={"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "last_loop"},
    enable_prefix_caching=False,
    async_scheduling=True,
    long_prefill_token_threshold=0,
)
```

For full Python / `vllm serve` instructions (both `LB-K` and `spec-self`) and verified H100 80GB benchmark tables, see [`vllm-plugin/README.md`](vllm-plugin/README.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
