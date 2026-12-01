# Dory-4B Decoupled Loop Interventions

These two vLLM modes vary the current token's readout depth and the recurrent KV it reads from earlier tokens.

| Condition | Launch mode | Current-token readout | Earlier tokens' recurrent KV |
| --- | --- | --- | --- |
| L1[KV2] | `l1-kv2` | Loop 1 | Loop 2 |
| L2[KV1] | `l2-kv1` | Loop 2 | Loop 1 |

Both modes store loop-1 KV in the output block (coda) during prompt prefill. During decode, the coda stores the KV from the loop used for readout.

## Install

Use a fresh Python 3.10+ environment on Linux x86-64 with `patch`, a CUDA 13 compatible NVIDIA driver, and one GPU with FlashAttention support.

```bash
cd dory-interventions
python -m pip install 'vllm @ https://wheels.vllm.ai/ffd46bfab2128bb84146050e98b51a617c6575ab/vllm-0.26.0-cp38-abi3-manylinux_2_28_x86_64.whl'
python apply_dory_patch.py
python -m pip install .
```

## Run

Start one condition per server. The default model is [NVIDIA Dory-4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16). Set `MODEL` in both terminals to use a local copy, or `PORT` in both to change the port from `8000`.

```bash
CUDA_VISIBLE_DEVICES=0 ./serve.sh l1-kv2
# Or, after stopping the first server:
CUDA_VISIBLE_DEVICES=0 ./serve.sh l2-kv1
```

In another terminal with the same environment and directory, pass the mode you started:

```bash
python generate.py l1-kv2 'What is 6 multiplied by 7? Explain briefly.'
```

The client sends the tokenized prompt with its final token removed, forces that token as the first decode step, and discards it from the result. Reasoning and answer are generated in one request. Use the same protocol if calling `/v1/completions` directly; the server runs with eager FlashAttention, chunked prefill, and per-loop recurrent KV.
