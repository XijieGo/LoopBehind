#!/usr/bin/env python3
"""GPU end-to-end correctness gate for compiled Loop-Behind LB-K (K in {2, 3, 4}).

Compares the compiled vLLM Loop-Behind engine (``torch.compile mode=3``,
``FULL_DECODE_ONLY``, ``sparse_mode`` in ``{none, rows, full_attn}``) against
a strict IEEE FP32 (TF32 disabled) ``GeneralizedLoopBehindReference`` oracle
using the auto-cached stock-vLLM overlay via ``loop_behind.activate()``.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def _compute_fp32_oracle_gpu(
    *,
    width: int,
    prefill_mode: str,
    prefix: int,
    gpu: int,
    model_path: Path,
    dory_cpu_dir: Path,
    token_ids: list[int],
) -> torch.Tensor:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["DORY_DEVICE"] = "cuda:0"
    sys.path.insert(0, str(dory_cpu_dir))
    import dory_cpu
    from loop_behind.reference.loop_behind_ref import GeneralizedLoopBehindReference

    dory_cpu.MODEL = str(model_path)
    t0 = time.perf_counter()
    ref_model = dory_cpu.DoryCPU(dtype=torch.float32)
    lb_ref = GeneralizedLoopBehindReference(ref_model, width=width)
    if prefill_mode == "normal":
        ref_logits = lb_ref.run_normal_prefill_then_lb_decode(
            token_ids[: prefix - 1], token_ids[prefix - 1 :]
        )
    else:
        ref_logits = lb_ref.run_sequence(token_ids)
    ref_logprobs = torch.log_softmax(ref_logits.float(), dim=-1).cpu()
    print(
        f"[oracle LB-{width} prefill={prefill_mode}] strict FP32 GPU oracle done in "
        f"{time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    del lb_ref, ref_model, ref_logits
    torch.set_default_device("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    return ref_logprobs


def _run_vllm_replay(
    *,
    width: int,
    prefill_mode: str,
    sparse_mode: str,
    compile_mode: int,
    gpu: int,
    model_path: Path,
    overlay_runtime: Path | None,
    token_ids: list[int],
    prefix: int,
    ref_logprobs: torch.Tensor,
    max_argmax_mismatches: int = 1,
    min_top20_overlap: int = 17,
) -> dict:
    import loop_behind

    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        VLLM_PLUGINS="",
        VLLM_BATCH_INVARIANT="0",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    runtime = loop_behind.activate(
        mode=f"lb{width}",
        prefill_mode=prefill_mode,
        sparse=sparse_mode,
        prefill_chunk=1,
        allow_async=False,
        overlay_runtime=overlay_runtime,
    )

    from vllm import LLM, SamplingParams
    from vllm.model_executor.models import dory
    from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor

    class _ForcePrefix(LogitsProcessor):
        """Self-contained forced-prefix logits processor for exact teacher-forcing."""

        def __init__(self, vllm_config, device, is_pin_memory):
            self.sequences: dict[int, tuple[list[int], int]] = {}

        def is_argmax_invariant(self) -> bool:
            return False

        def update_state(self, batch_update: BatchUpdate | None) -> None:
            if not batch_update:
                return
            for idx in batch_update.removed:
                self.sequences.pop(idx, None)
            for idx, params, _prompt, output_ids in batch_update.added:
                seq = (params.extra_args or {}).get("force_prefix")
                if seq is not None:
                    self.sequences[idx] = (list(seq), len(output_ids))
            for a, b, direction in batch_update.moved:
                if direction.name == "SWAP":
                    va, vb = self.sequences.pop(a, None), self.sequences.pop(b, None)
                    if va is not None:
                        self.sequences[b] = va
                    if vb is not None:
                        self.sequences[a] = vb
                elif a in self.sequences:
                    self.sequences[b] = self.sequences.pop(a)

        def apply(self, logits: torch.Tensor) -> torch.Tensor:
            for idx, (seq, step) in list(self.sequences.items()):
                if idx < logits.shape[0] and step < len(seq):
                    tok = seq[step]
                    logits[idx].fill_(float("-inf"))
                    logits[idx, tok] = 0.0
                    self.sequences[idx] = (seq, step + 1)
            return logits

    expected_dory = (runtime / "vllm/model_executor/models/dory.py").resolve()
    if Path(dory.__file__).resolve() != expected_dory:
        raise RuntimeError(f"Loaded wrong dory.py: {dory.__file__}")

    force = [token_ids[prefix - 1]] + token_ids[prefix:] + [0]
    prompt = token_ids[: prefix - 1]
    llm = LLM(
        model=str(model_path),
        dtype="bfloat16",
        hf_overrides={"n_recurrent_loops": width, "recurrent_kv_cache_mode": "last_loop"},
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        async_scheduling=False,
        long_prefill_token_threshold=0,
        max_model_len=max(128, len(token_ids) + 32),
        max_num_seqs=1,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.45,
        logits_processors=[_ForcePrefix],
        logprobs_mode="raw_logprobs",
        disable_log_stats=True,
        compilation_config={
            "mode": compile_mode,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [width],
        },
    )
    out = llm.generate(
        [{"prompt_token_ids": prompt}],
        [
            SamplingParams(
                temperature=0,
                max_tokens=len(force),
                ignore_eos=True,
                detokenize=False,
                logprobs=20,
                extra_args={"force_prefix": force},
            )
        ],
        use_tqdm=False,
    )[0].outputs[0]

    if list(out.token_ids) != force:
        raise RuntimeError("Forced token sequence mismatch")

    argmax_mismatches = 0
    min_overlap = 20
    abs_errors: list[float] = []
    points = []
    start_pos = prefix - 2 if prefill_mode == "normal" else prefix - 1
    lp_offset = 0 if prefill_mode == "normal" else 1
    for i, pos in enumerate(range(start_pos, len(token_ids))):
        obs = out.logprobs[i + lp_offset]
        got = {
            int(k): float(v.logprob)
            for k, v in obs.items()
            if v.rank is not None and v.rank <= 20
        }
        topv, topi = torch.topk(ref_logprobs[pos], 20)
        ref = {int(t.item()): float(v.item()) for t, v in zip(topi, topv)}
        shared = set(got) & set(ref)
        err = [abs(got[x] - ref[x]) for x in shared]
        abs_errors.extend(err)
        got_top = max(got, key=got.get)
        ref_top = max(ref, key=ref.get)
        match = got_top == ref_top
        if not match:
            argmax_mismatches += 1
        min_overlap = min(min_overlap, len(shared))
        points.append(
            {
                "position": pos,
                "overlap": len(shared),
                "argmax_match": match,
                "mean_abs_err": float(np.mean(err)) if err else None,
            }
        )

    passed = argmax_mismatches <= max_argmax_mismatches and min_overlap >= min_top20_overlap
    return {
        "width": width,
        "prefill_mode": prefill_mode,
        "sparse_mode": sparse_mode,
        "compile_mode": compile_mode,
        "overlay_runtime": str(runtime),
        "passed": passed,
        "argmax_mismatches": argmax_mismatches,
        "min_top20_overlap": min_overlap,
        "mean_abs_logprob_err": float(np.mean(abs_errors)),
        "points": points,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("oracle", "replay"), required=True)
    ap.add_argument("--width", type=int, choices=(2, 3, 4), required=True)
    ap.add_argument("--prefill-mode", choices=("normal", "wavefront"), default="normal")
    ap.add_argument("--sparse-mode", choices=("none", "rows", "full_attn"), default="full_attn")
    ap.add_argument("--compile-mode", type=int, default=3)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--overlay-runtime", type=Path, default=None)
    ap.add_argument("--dory-cpu-dir", type=Path, default=None)
    ap.add_argument("--oracle-pt", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    token_ids = [1, 512, 1024, 2048, 300, 777, 1500, 42, 888, 999]
    prefix = 5
    if args.stage == "oracle":
        lp = _compute_fp32_oracle_gpu(
            width=args.width,
            prefill_mode=args.prefill_mode,
            prefix=prefix,
            gpu=args.gpu,
            model_path=args.model,
            dory_cpu_dir=args.dory_cpu_dir,
            token_ids=token_ids,
        )
        args.oracle_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(lp, args.oracle_pt)
        return 0

    ref_lp = torch.load(args.oracle_pt, map_location="cpu", weights_only=True)
    rep = _run_vllm_replay(
        width=args.width,
        prefill_mode=args.prefill_mode,
        sparse_mode=args.sparse_mode,
        compile_mode=args.compile_mode,
        gpu=args.gpu,
        model_path=args.model,
        overlay_runtime=args.overlay_runtime,
        token_ids=token_ids,
        prefix=prefix,
        ref_logprobs=ref_lp,
    )
    print(json.dumps(rep, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
