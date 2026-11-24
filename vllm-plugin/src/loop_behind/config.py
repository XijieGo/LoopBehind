"""Typed configuration schemas for models, hardware, methods, and benchmarks."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Literal

MethodKind = Literal["loop", "lb", "spec"]
KVPolicy = Literal["last_loop", "per_loop"]
LBSparseMode = Literal["none", "rows", "full_attn"]
LBPrefillMode = Literal["normal", "wavefront"]
GraphMode = Literal["NONE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"]


@dataclass(frozen=True)
class HardwareSpec:
    """Peak compute and memory bandwidth specifications for roofline accounting."""

    name: str = "NVIDIA H100 80GB HBM3"
    peak_bf16_tflops: float = 989.4
    peak_hbm_tb_s: float = 3.35
    vram_gib: float = 80.0


@dataclass(frozen=True)
class DoryModelSpec:
    """Architectural parameters of a Dory looped-transformer checkpoint."""

    hidden_size: int = 2560
    intermediate_size: int = 7168
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    vocab_size: int = 131072
    sliding_window: int = 1024
    n_input_layers: int = 16
    n_recurrent_layers: int = 40
    n_output_layers: int = 16
    full_pre: int = 2
    swa_pre: int = 6
    full_rec: int = 5
    swa_rec: int = 15
    full_coda: int = 2
    swa_coda: int = 6
    dtype_bytes: int = 2

    @classmethod
    def from_config_json(cls, path: Path, dtype_bytes: int = 2) -> "DoryModelSpec":
        c = json.loads(path.read_text(encoding="utf-8"))
        types = c["layer_types"]
        n_in = int(c["n_input_layers"])
        n_rec = int(c["n_recurrent_layers"])
        n_out = len(types) - n_in - n_rec
        pre = types[:n_in]
        rec = types[n_in : n_in + n_rec]
        coda = types[n_in + n_rec :]
        return cls(
            hidden_size=int(c["hidden_size"]),
            intermediate_size=int(c["intermediate_size"]),
            num_attention_heads=int(c["num_attention_heads"]),
            num_key_value_heads=int(c["num_key_value_heads"]),
            head_dim=int(c["head_dim"]),
            vocab_size=int(c["vocab_size"]),
            sliding_window=int(c["sliding_window"]),
            n_input_layers=n_in,
            n_recurrent_layers=n_rec,
            n_output_layers=n_out,
            full_pre=sum(t == "full_attention" for t in pre),
            swa_pre=sum(t == "sliding_attention" for t in pre),
            full_rec=sum(t == "full_attention" for t in rec),
            swa_rec=sum(t == "sliding_attention" for t in rec),
            full_coda=sum(t == "full_attention" for t in coda),
            swa_coda=sum(t == "sliding_attention" for t in coda),
            dtype_bytes=dtype_bytes,
        )

    @property
    def attn_params_per_layer(self) -> int:
        d = self.hidden_size
        q = self.num_attention_heads * self.head_dim
        kv = self.num_key_value_heads * self.head_dim
        return d * (q + 2 * kv) + d * q + q * d

    @property
    def mlp_params_per_layer(self) -> int:
        return 3 * self.hidden_size * self.intermediate_size

    @property
    def pair_params(self) -> int:
        return self.attn_params_per_layer + self.mlp_params_per_layer

    @property
    def lm_head_params(self) -> int:
        return self.hidden_size * self.vocab_size

    @property
    def pre_pairs(self) -> int:
        return self.full_pre + self.swa_pre

    @property
    def rec_pairs(self) -> int:
        return self.full_rec + self.swa_rec

    @property
    def coda_pairs(self) -> int:
        return self.full_coda + self.swa_coda


@dataclass(frozen=True)
class MethodSpec:
    """Orthogonal specification of an evaluated inference method."""

    name: str
    kind: MethodKind
    loops: int
    kv_policy: KVPolicy = "last_loop"
    compile_mode: int = 3
    graph_mode: GraphMode = "FULL_DECODE_ONLY"
    fused_norms: bool = False
    async_scheduling: bool = False
    batch_invariant: bool = False
    lb_sparse: LBSparseMode = "full_attn"
    lb_prefill_mode: LBPrefillMode = "normal"
    lb_prefill_chunk: int = 128
    num_spec_tokens: int = 4
    share_weights: bool = True
    hybrid_cache: bool = True

    def validate(self) -> None:
        if self.loops < 1:
            raise ValueError(f"loops must be >= 1, got {self.loops}")
        if self.kind == "lb":
            if self.loops not in (2, 3, 4):
                raise ValueError(f"Loop-Behind supports loops in (2, 3, 4), got {self.loops}")
            if self.kv_policy != "last_loop":
                raise ValueError("Loop-Behind requires kv_policy='last_loop'")
            if self.lb_prefill_mode not in ("normal", "wavefront"):
                raise ValueError(
                    f"lb_prefill_mode must be 'normal' or 'wavefront', got {self.lb_prefill_mode!r}"
                )
            if self.lb_prefill_chunk < 1:
                raise ValueError("lb_prefill_chunk must be >= 1")
        elif self.kind == "spec":
            if self.loops < 2:
                raise ValueError("spec-self requires target loops >= 2")
            if self.kv_policy != "per_loop":
                raise ValueError("parallel spec-self verification requires kv_policy='per_loop'")
            if not self.hybrid_cache:
                raise ValueError("uniform draft KV is unvalidated on long contexts; use hybrid_cache=True")
            if self.num_spec_tokens < 1:
                raise ValueError("num_spec_tokens must be >= 1")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BenchConfig:
    """Single-run benchmark configuration."""

    method: MethodSpec
    model_path: Path
    output_path: Path
    overlay_runtime: Path | None = None
    corpus_path: Path | None = None
    draft_model_path: Path | None = None
    gpu: int = 0
    context: int = 8192
    batch: int = 32
    warmup: int = 12
    steps: int = 120
    gpu_memory_utilization: float = 0.90
    max_num_batched_tokens: int | None = None
    prefill_barrier: bool = True
    allow_contended: bool = False
    logprobs: int = 0
    trace_drafts: bool = False
    hardware: HardwareSpec = field(default_factory=HardwareSpec)
