<div align="center">

# Loop Behind: Rethinking Where Extra Loops Pay Off in Looped Language Models

**Xijie Gong**<sup>\*</sup>, **Tonghan Wang**<sup>†</sup>

*College of AI, Tsinghua University*

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://xijiegong.com/loopbehind.pdf)
[![vLLM Plugin](https://img.shields.io/badge/vLLM-Deployment%20Plugin-1f6feb.svg)](vllm-plugin/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

</div>

> **Code Release Status**
> - ✅ **Available now ([`vllm-plugin/`](vllm-plugin/))**: Ready-to-deploy vLLM plugin for **Loop-Behind (`LB`) Decoding** ($L \in \{2, 3, 4\}$), our **Self-Speculative Decoding (`spec-self`)** baseline, and the single-H100 speed benchmarking suite.
> - 🚧 **Coming within 2–3 days**: We are cleaning up and organizing the remaining research code—including decoupled intervention experiments ($\mathrm{L}_1[\mathrm{KV}_2]$ / $\mathrm{L}_2[\mathrm{KV}_1]$), 12-benchmark Dory-4B evaluation pipelines, and Huginn-0125 / Ouro-1.4B analysis scripts—and will release the full codebase shortly.

---

<p align="center">
  <img src="assets/figure1.png" alt="Where do extra loops pay off?" width="100%">
</p>

## Overview

Looped language models (LoopLMs) scale computation by repeatedly applying shared Transformer layers, with performance gains commonly attributed to extra latent computation refining the **current token's** next-token prediction. Yet every loop also writes key-value states (**Loop KV**) attended to by later tokens—so native multi-loop decoding couples both effects.

By independently varying (1) how many loops the current token executes before readout and (2) the depth of the Loop KV it reads from preceding tokens, we uncover a striking asymmetry:

- On **Dory-4B** across 12 coding, agentic, math, science, and logic benchmarks, running just **1 loop** while reading Loop KV from loop 2 ($\mathrm{L}_1[\mathrm{KV}_2]$) reaches **47.3%** accuracy—recovering **6.8 of the 7.2** percentage points gained by native 2-loop decoding ($\mathrm{L}_2$, **47.7%**).
- Conversely, running **2 loops** at the current token while reading Loop KV from loop 1 ($\mathrm{L}_2[\mathrm{KV}_1]$) reaches only **41.3%**, recovering just **0.8** points over $\mathrm{L}_1$ (**40.5%**).
- **Takeaway**: *A token's extra loops pay off primarily by providing deeper Loop KV for later tokens, rather than by refining its own next-token prediction.*

## Method: Loop-Behind (LB) Decoding

<p align="center">
  <img src="assets/figure3.png" alt="Native vs. Loop-Behind Decoding" width="72%">
</p>

Since extra loops contribute mainly through the Loop KV consumed by future tokens, **Loop-Behind (LB) Decoding** reads out each token after its first loop and defers its remaining loops to run **in parallel with subsequent tokens** in the same forward pass.

- **Converts serial depth into parallel width**: every decoding step traverses only a single recurrent pass ($D_{\text{LB}}(L) = n_{\mathcal{P}} + n_{\mathcal{R}} + n_{\mathcal{C}}$), independent of $L$.
- **Drop-in, training-free**: requires **no retraining** and **no architectural changes**.
- **One-loop KV cache & native prefill**: overwrites each token's recurrent KV slot in place (`1.00×` $\mathrm{L}_1$ KV footprint) and uses standard native $\mathrm{L}_L$ prefill before entering LB decoding.

## Main Results

### Dory-4B (12 Benchmarks + Single-H100 Efficiency at 8K Context, Batch 32)

| Method | 12-Bench Avg. (%) ↑ | KV Memory (×) ↓ | Decode Time (×) ↓ | Prefill Time (×) ↓ |
|---|---:|---:|---:|---:|
| $\mathrm{L}_1$ | 40.5 | 1.00 | 1.000 | 1.00 |
| $\mathrm{L}_2$ (per-loop) | 47.7 (+7.2) | 1.56 | 1.448 | 1.57 |
| $\mathrm{L}_2$ (last-loop) | 47.8 (+7.3) | 1.00 | 1.441 | **1.54** |
| **LB ($L=2$)** | **47.2 (+6.7)** | **1.00** | **1.038** | 1.55 |
| $\mathrm{L}_3$ (per-loop) | 47.6 (+7.1) | 2.11 | 1.916 | 2.10 |
| $\mathrm{L}_3$ (last-loop) | 47.7 (+7.2) | 1.00 | 1.893 | 2.13 |
| **LB ($L=3$)** | **47.0 (+6.5)** | **1.00** | **1.060** | **2.09** |
| Self-spec ($L=1 \to 4$) | 48.6 (+8.1) | 3.68 | 1.558 | 4.77 |
| $\mathrm{L}_4$ (per-loop) | 49.3 (+8.7) | 2.67 | 2.300 | 2.64 |
| $\mathrm{L}_4$ (last-loop) | 48.5 (+7.9) | 1.00 | 2.328 | 2.72 |
| **LB ($L=4$)** | **48.3 (+7.8)** | **1.00** | **1.037** | **2.63** |

Under asynchronous scheduling and higher memory-bandwidth utilization (8K/b64, 16K/b32, 32K/b16 on one H100), LB further converges to **1.000–1.050×** $\mathrm{L}_1$ decoding time (**up to 2.56× faster than $\mathrm{L}_4$** at `1.00×` KV memory).

### Generalization to Huginn-0125 (10 Benchmarks)

The same asymmetry holds on **Huginn-0125** ($\mathrm{L}_8[\mathrm{KV}_{16}] = 56.7\%$ vs. $\mathrm{L}_{16}[\mathrm{KV}_8] = 52.9\%$, over $\mathrm{L}_8 = 52.4\%$). Without retraining, **LB** (16 loops with readout after loop 8) matches native 16-loop accuracy (**57.4%**) while decoding **1.75× faster**.

---

## Deploying Loop-Behind in vLLM

Our ready-to-use vLLM plugin (supporting stock `vllm >= 0.26.0` with zero modifications to `site-packages/vllm`) is available right now under [`vllm-plugin/`](vllm-plugin/):

```bash
pip install "git+https://github.com/XijieGo/LoopBehind.git#subdirectory=vllm-plugin"
loop-behind doctor
```

See [`vllm-plugin/README.md`](vllm-plugin/README.md) for Python API examples, `vllm serve` launch commands, self-speculative decoding setup, and complete H100 benchmark reproduction scripts.

## Repository Structure

```text
LoopBehind/
├── assets/          # Paper figures
├── vllm-plugin/     # Ready-to-deploy vLLM plugin (LB-2/3/4, Self-Spec, H100 benchmarks)
└── ...              # Decoupled intervention, evaluation & Huginn/Ouro scripts (coming in 2–3 days)
```

## Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@misc{gong2026loopbehind,
  title  = {{Loop Behind}: Rethinking Where Extra Loops Pay Off in Looped Language Models},
  author = {Xijie Gong and Tonghan Wang},
  year   = {2026},
  note   = {Preprint},
  url    = {https://xijiegong.com/loopbehind.pdf}
}
```

## License

This project is released under the [Apache-2.0 License](LICENSE).
