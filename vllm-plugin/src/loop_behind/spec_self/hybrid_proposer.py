"""Multi-group hybrid KV DraftModelProposer for Dory self-speculative decoding."""
from __future__ import annotations

from copy import copy


def install_hybrid_dory_proposer():
    """Install idempotent hybrid SWA + Full Attention DraftModelProposer for Dory."""
    from vllm.v1.spec_decode.draft_model import DraftModelProposer
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
    from vllm.v1.spec_decode.step3p5 import Step3p5MTPProposer
    from vllm.v1.spec_decode.utils import compute_new_slot_mapping
    from vllm.v1.worker import gpu_model_runner

    if getattr(gpu_model_runner.DraftModelProposer, "_lb_hybrid_dory", False):
        return gpu_model_runner.DraftModelProposer

    class HybridDoryProposer(Step3p5MTPProposer, DraftModelProposer):
        _lb_hybrid_dory = True

        def __init__(self, vllm_config, device, runner=None):
            DraftModelProposer.__init__(self, vllm_config, device, runner)
            self._per_group_block_tables = {}
            self._per_group_slot_mappings = {}
            self._per_group_slot_mapping_buffers = {}

        propose = SpecDecodeBaseProposer.propose
        _create_draft_vllm_config = DraftModelProposer._create_draft_vllm_config
        _get_model = DraftModelProposer._get_model
        _maybe_share_embeddings = DraftModelProposer._maybe_share_embeddings
        _maybe_share_lm_head = DraftModelProposer._maybe_share_lm_head

        def set_inputs_first_pass(self, *args, **kwargs):
            original = kwargs.get("cad")
            if original is None:
                raise RuntimeError("Expected named common attention metadata (`cad`)")
            count, indices, result = super().set_inputs_first_pass(*args, **kwargs)
            if self.needs_extra_input_slots:
                for gid in {g.kv_cache_group_id for g in self.draft_attn_groups}:
                    table = self._per_group_block_tables.get(gid)
                    if table is None:
                        raise RuntimeError(f"Missing draft block table for KV group {gid}")
                    if gid == self.kv_cache_gid:
                        slots = result.slot_mapping
                    else:
                        cm = copy(original)
                        cm.block_table_tensor = table[: original.num_reqs]
                        slots = compute_new_slot_mapping(
                            cad=cm,
                            new_positions=self.positions[:count],
                            is_rejected_token_mask=self.is_rejected_token_mask[:count],
                            block_size=self.block_size,
                            num_new_tokens=self.net_num_new_slots_per_request,
                            max_model_len=self.max_model_len,
                        )
                    self._per_group_slot_mappings[gid] = slots
            return count, indices, result

        def initialize_attn_backend(self, kv_cache_config, kernel_block_sizes=None):
            super().initialize_attn_backend(kv_cache_config, kernel_block_sizes)
            sizes = {
                g.get_metadata_builder().kv_cache_spec.block_size
                for g in self.draft_attn_groups
            }
            if len(sizes) != 1:
                raise RuntimeError(f"Dory draft KV groups have mismatched block sizes: {sizes}")

    gpu_model_runner.DraftModelProposer = HybridDoryProposer
    return HybridDoryProposer
