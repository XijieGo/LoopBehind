"""Reader/writer interventions with self-written decode coda history.

Prompt tokens retain native loop-1 coda KV; generated tokens retain the KV
that actually produced their readout. Requires eager FlashAttention, no prefix
caching, no speculation, and a forced final prompt token as the first decode.
"""
import os


def register():
    mode = os.environ.get('DORY_SELFCACHE_MODE')
    if not mode:
        return
    if mode not in ('w1r2', 'w2r1'):
        raise ValueError(mode)
    import torch
    from vllm.model_executor.models import dory
    from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
    from vllm.utils.torch_utils import direct_register_custom_op
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
    from vllm.forward_context import get_forward_context

    if getattr(dory.DoryBackbone, '_selfcache_installed', False):
        return

    def reject_preemption(self, request, timestamp):
        raise RuntimeError(f'SELFCACHE_PREEMPTION_BLOCKED request={request.request_id}')
    Scheduler._preempt_request = reject_preemption

    def ordered_write(marker: torch.Tensor, key: torch.Tensor, value: torch.Tensor, layer_name: str) -> None:
        unified_kv_cache_update(key, value, layer_name)

    def ordered_write_fake(marker: torch.Tensor, key: torch.Tensor, value: torch.Tensor, layer_name: str) -> None:
        return None

    direct_register_custom_op(op_name='selfcache_ordered_write', op_func=ordered_write,
                              mutates_args=['marker'], fake_impl=ordered_write_fake)
    original_build = FlashAttentionMetadataBuilder.build
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        meta = original_build(self, common_prefix_len, common_attn_metadata, fast_build)
        common = common_attn_metadata
        if common.is_prefilling is None:
            raise RuntimeError('selfcache requires per-request prefill metadata')
        starts = common.query_start_loc_cpu[:common.num_reqs + 1]
        counts = starts[1:] - starts[:-1]
        flags = common.is_prefilling[:common.num_reqs]
        meta.selfcache_has_prefill = bool(flags.any())
        meta.selfcache_prefill = (torch.repeat_interleave(flags, counts).to(
                common.query_start_loc.device, non_blocking=True)
                if meta.selfcache_has_prefill else None)
        return meta
    FlashAttentionMetadataBuilder.build = build
    original_init = dory.DoryBackbone.__init__
    original_attn = dory.DoryAttention.forward
    stage = [None]
    mask = [None]
    has_prefill = [True]

    def fixed_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.num_loops = 2

    def attention(self, positions, hidden_states, loop_idx=0):
        current = stage[0]
        if current is None:
            return original_attn(self, positions, hidden_states, loop_idx)
        # Recurrent blocks have two slots, while coda blocks have one.
        if current.startswith('rec') and len(self.attn) < 2:
            raise RuntimeError('expected per-loop recurrent cache')
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        gate, _ = self.g_proj(hidden_states)
        q, k = self.rotary_emb(positions, q, k)
        n = q.shape[0]
        q = q.view(n, self.num_heads, self.head_dim)
        sqk = (self.sqk.float() * self._sqk_factor).view(1, self.num_heads, self.head_dim)
        q = (sqk.square() * dory.justnorm(q).float()).to(q.dtype).view(n, self.q_size)
        k = dory.justnorm(k.view(n, self.num_kv_heads, self.head_dim)).view(n, self.kv_size)
        if current == 'rec_reader':
            out = self.attn[1](q, k, v)
        elif current == 'rec_writer1':
            if mode == 'w1r2':
                self._selfcache_saved = (k, v)
            out = self.attn[0](q, k, v)
        elif current == 'rec_writer2':
            out = self.attn[1](q, k, v)
        elif current == 'rec_reader2':
            a = self.attn[0]
            first_k, first_v = self._selfcache_saved
            del self._selfcache_saved
            out = a(q, k, v)
            if a.attn_backend.forward_includes_kv_cache_update:
                raise RuntimeError('selfcache requires separate KV updates')
            torch.ops.vllm.selfcache_ordered_write(out,
                first_k.view(n, self.num_kv_heads, self.head_dim),
                first_v.view(n, self.num_kv_heads, self.head_dim), a.layer_name)
        elif current == 'coda_decode':
            out = self.attn[0](q, k, v)
        elif current in ('coda_first', 'coda_reader'):
            self._selfcache_saved = (k, v)
            out = self.attn[0](q, k, v)
        elif current in ('coda_second', 'coda_writer'):
            first_k, first_v = self._selfcache_saved
            del self._selfcache_saved
            # w1r2 first=loop1, second=readout; w2r1 first=readout,
            # second=loop1. For both, prefill uses loop1 and decode readout.
            prefill = mask[0]
            if prefill is None:
                prefill = torch.ones((n, 1), device=k.device, dtype=torch.bool)
            if prefill.shape[0] != n:
                raise RuntimeError('selfcache prefill mask length mismatch')
            choose_first = prefill if mode == 'w1r2' else ~prefill
            k = torch.where(choose_first, first_k, k)
            v = torch.where(choose_first, first_v, v)
            out = self.attn[0](q, k, v)
        else:
            raise RuntimeError(f'Invalid selfcache stage {current}')
        sg = (self.s_gate.float() * self._s_gate_factor).square()
        out = (out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype)
        return self.o_proj(dory.justnorm(out))[0]

    def backbone(self, input_ids, positions, inputs_embeds=None):
        n_in, n_rec = self.config.n_input_layers, self.config.n_recurrent_layers
        pre = self.layers[:n_in]
        rec = self.layers[n_in:n_in+n_rec]
        coda = self.layers[n_in+n_rec:]
        try:
            metadata = get_forward_context().attn_metadata
            if metadata:
                if not isinstance(metadata, dict):
                    raise RuntimeError('selfcache does not support microbatched metadata')
                meta = next(iter(metadata.values()))
                if not hasattr(meta, 'selfcache_prefill'):
                    raise RuntimeError('selfcache requires FlashAttention metadata')
                has_prefill[0] = meta.selfcache_has_prefill
                mask[0] = (meta.selfcache_prefill.view(-1, 1) if has_prefill[0] else None)
            else:
                has_prefill[0] = True
                mask[0] = None  # vLLM profiling only
            stage[0] = None
            h = inputs_embeds if inputs_embeds is not None else self.embeddings(input_ids)
            for layer in pre:
                h = layer(positions, h)
            inp = h
            if mode == 'w2r1':
                stage[0] = 'rec_reader'
                h = dory.justnorm(inp + inp)
                for layer in rec:
                    h = layer(positions, h, loop_idx=1)
                stage[0] = 'coda_reader' if has_prefill[0] else 'coda_decode'
                h = dory.justnorm(h)
                for layer in coda:
                    h = layer(positions, h)
                reader = h
                state = inp
                for idx in range(2):
                    stage[0] = 'rec_writer1' if idx == 0 else 'rec_writer2'
                    h = dory.justnorm(state + inp)
                    for layer in rec:
                        h = layer(positions, h, loop_idx=idx)
                    state = dory.justnorm(h)
                    if idx == 0 and has_prefill[0]:
                        stage[0] = 'coda_writer'
                        h = state
                        for layer in coda:
                            h = layer(positions, h)
                return reader
            stage[0] = 'rec_writer1'
            h = dory.justnorm(inp + inp)
            for layer in rec:
                h = layer(positions, h, loop_idx=0)
            state1 = dory.justnorm(h)
            stage[0] = 'rec_reader2'
            h = dory.justnorm(state1 + inp)
            for layer in rec:
                h = layer(positions, h, loop_idx=0)
            state2 = dory.justnorm(h)
            if has_prefill[0]:
                stage[0] = 'coda_first'
                h = state1
                for layer in coda:
                    h = layer(positions, h)
            stage[0] = 'coda_second' if has_prefill[0] else 'coda_decode'
            h = state2
            for layer in coda:
                h = layer(positions, h)
            return h
        finally:
            stage[0] = None
            mask[0] = None

    dory.DoryBackbone.__init__ = fixed_init
    dory.DoryBackbone.forward = backbone
    dory.DoryAttention.forward = attention
    dory.DoryBackbone._selfcache_installed = True
    print(f'DORY_SELFCACHE_PATCH_INSTALLED mode={mode}', flush=True)
