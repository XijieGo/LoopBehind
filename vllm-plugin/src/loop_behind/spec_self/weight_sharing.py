"""Process-local vLLM patch sharing identical Dory draft and target weights."""
from __future__ import annotations

from typing import Any

_SHARED_REGISTRY: dict[str, Any] = {}


def install_weight_sharing() -> dict[str, Any]:
    """Install idempotent zero-copy weight sharing between Dory target & Loop=1 draft."""
    import torch
    from vllm.v1.spec_decode.draft_model import DraftModelProposer

    if getattr(DraftModelProposer.load_model, "_lb_weight_sharing", False):
        return _SHARED_REGISTRY

    original_load = DraftModelProposer.load_model

    def _load_with_shared_weights(self, target_model) -> None:
        original_load(self, target_model)
        draft = self.model
        target_params = dict(target_model.named_parameters())
        draft_params = dict(draft.named_parameters())
        if set(target_params) != set(draft_params):
            raise RuntimeError("Draft and target parameter names differ; cannot share weights")

        for name, old_param in draft_params.items():
            ref = target_params[name]
            if (
                old_param.shape != ref.shape
                or old_param.dtype != ref.dtype
                or not torch.equal(old_param, ref)
            ):
                raise RuntimeError(f"Draft/target parameter mismatch: {name}")
            parent_name, _, attr = name.rpartition(".")
            module = draft.get_submodule(parent_name) if parent_name else draft
            setattr(module, attr, ref)

        draft_params.clear()
        del old_param
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        verify = dict(draft.named_parameters())
        if any(verify[k].data_ptr() != target_params[k].data_ptr() for k in target_params):
            raise RuntimeError("Weight sharing verification failed")

        _SHARED_REGISTRY.clear()
        _SHARED_REGISTRY.update(
            parameters=len(target_params),
            bytes=sum(p.numel() * p.element_size() for p in target_params.values()),
        )

    _load_with_shared_weights._lb_weight_sharing = True  # type: ignore[attr-defined]
    DraftModelProposer.load_model = _load_with_shared_weights
    return _SHARED_REGISTRY
