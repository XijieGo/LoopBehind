"""Version-resilient structural patches onto stock vLLM (>= 0.26.0 with Dory).

Design goals for multi-vLLM compatibility:
  1. Zero dependency on external forks or pre-patched vendor trees.
  2. Minimal footprint: touches only 5 stock files (``request.py`` needs zero
     edits thanks to ``getattr`` defaults on ``Request`` instances).
  3. Regex/structural anchors tolerant of upstream comment, import, and
     neighboring-parameter drift, while failing loudly if any invariant breaks.
  4. Supports both ``prefill_mode="normal"`` (standard Loop=K prefill, Loop-Behind
     LB-K decode only) and ``prefill_mode="wavefront"`` (end-to-end LB-K).
"""
from __future__ import annotations

import re


def _sub_once(
    text: str,
    pattern: str,
    repl: str,
    *,
    label: str,
    flags: int = re.MULTILINE,
    expand: bool = True,
) -> str:
    matches = list(re.finditer(pattern, text, flags))
    if len(matches) != 1:
        raise RuntimeError(
            f"Patch anchor mismatch ({label}): expected 1 match, found {len(matches)}"
        )
    m = matches[0]
    replacement = m.expand(repl) if (expand and "\\" in repl) else repl
    return text[: m.start()] + replacement + text[m.end() :]


def _ensure_import(src: str, import_stmt: str, *, after_pattern: str, label: str) -> str:
    if re.search(rf"^[ \t]*{re.escape(import_stmt)}[ \t]*$", src, re.MULTILINE):
        return src
    return _sub_once(src, after_pattern, rf"\g<0>\n{import_stmt}", label=label)


def patch_output_py(src: str) -> str:
    """Add ``lb_step_active``, ``lb_pending``, and ``lb_stages`` to ``SchedulerOutput``."""
    return _sub_once(
        src,
        r"(?P<head>^[ \t]*@classmethod\s*\n[ \t]*def make_empty\(cls\) -> \"SchedulerOutput\":)",
        "    # Loop-Behind (LB-K): per-step active flag, leading pending counts, and stage tuples.\n"
        "    lb_step_active: bool = False\n"
        "    lb_pending: dict[str, int] | None = None\n"
        "    lb_stages: dict[str, tuple[int, ...]] | None = None\n\n"
        r"\g<head>",
        label="output.py:lb_fields",
    )


def patch_cudagraph_dispatcher_py(src: str) -> str:
    """Set ``uniform_decode_query_len = lb_state.width`` when Loop-Behind is active."""
    src = _ensure_import(
        src,
        "import vllm.lb_state as lb_state",
        after_pattern=r"^from vllm\.config import .*$",
        label="cudagraph_dispatcher.py:import",
    )
    return _sub_once(
        src,
        r"^(?P<ind>[ \t]*)self\.uniform_decode_query_len\s*=\s*(?P<rhs>[^\n]+)$",
        r"\g<ind>self.uniform_decode_query_len = (\n"
        r"\g<ind>    lb_state.width if lb_state.enabled else (\g<rhs>)\n"
        r"\g<ind>)",
        label="cudagraph_dispatcher.py:uniform_decode_query_len",
    )


def patch_scheduler_py(src: str) -> str:
    """Add generalized K-stage Loop-Behind scheduling (normal or wavefront prefill)."""
    # 1. Initialize LB-K state right after cache_config assignment in Scheduler.__init__.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)self\.cache_config\s*=\s*vllm_config\.cache_config$",
        r"\g<0>\n"
        r"\g<ind>import vllm.lb_state as lb_state\n"
        r"\g<ind>self.lb_width = lb_state.width\n"
        r"\g<ind>self.lb_enabled = lb_state.enabled\n"
        r"\g<ind>self.lb_normal_prefill = lb_state.normal_prefill\n"
        r"\g<ind>self.lb_prefill_chunk = lb_state.prefill_chunk\n"
        r"\g<ind>self._lb_blocked_free_blocks = -1\n"
        r"\g<ind>if self.lb_enabled:\n"
        r'\g<ind>    if self.cache_config.enable_prefix_caching:\n'
        r'\g<ind>        raise ValueError("Loop-Behind requires prefix caching disabled")\n'
        r'\g<ind>    if self.scheduler_config.async_scheduling and not lb_state.allow_async:\n'
        r'\g<ind>        raise ValueError("Loop-Behind async scheduling requires LOOP_BEHIND_ALLOW_ASYNC=1")\n'
        r'\g<ind>    if vllm_config.speculative_config is not None:\n'
        r'\g<ind>        raise ValueError("Loop-Behind does not support speculative decoding")\n'
        r'\g<ind>    if self.scheduler_config.long_prefill_token_threshold:\n'
        r'\g<ind>        raise ValueError("Loop-Behind requires long_prefill_token_threshold=0")\n'
        r'\g<ind>    if self.scheduler_config.max_num_batched_tokens < self.lb_width:\n'
        r'\g<ind>        raise ValueError(f"LB-{self.lb_width} requires max_num_batched_tokens >= {self.lb_width}")',
        label="scheduler.py:init",
    )

    # 2. Decide normal-loop prefill vs LB-K decode phase before RUNNING loop.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)# First, schedule the RUNNING requests\.$",
        r"\g<ind>lb_step_active = self.lb_enabled\n"
        r"\g<ind>if self.lb_enabled and self.lb_normal_prefill:\n"
        r"\g<ind>    _lb_free = self.kv_cache_manager.block_pool.get_num_free_blocks()\n"
        r"\g<ind>    if _lb_free > self._lb_blocked_free_blocks:\n"
        r"\g<ind>        self._lb_blocked_free_blocks = -1\n"
        r"\g<ind>    _lb_has_run_pf = any(\n"
        r"\g<ind>        r.num_computed_tokens < r.num_prompt_tokens for r in self.running\n"
        r"\g<ind>    )\n"
        r"\g<ind>    _lb_has_wait_pf = (\n"
        r"\g<ind>        bool(self.waiting or getattr(self, 'skipped_waiting', None))\n"
        r"\g<ind>        and (len(self.running) + getattr(self, 'num_waiting_for_streaming_input', 0)) < getattr(self, 'max_num_running_reqs', self.scheduler_config.max_num_seqs)\n"
        r"\g<ind>        and _lb_free > 0\n"
        r"\g<ind>        and _lb_free != self._lb_blocked_free_blocks\n"
        r"\g<ind>    )\n"
        r"\g<ind>    if _lb_has_run_pf or _lb_has_wait_pf:\n"
        r"\g<ind>        lb_step_active = False\n\n"
        r"\g<0>",
        label="scheduler.py:phase_select",
    )

    # 3. Phase filter inside RUNNING loop so normal prefill & LB decode never mix in one step.
    src = _sub_once(
        src,
        r"(?P<block>^[ \t]*if defer_prefills and request\.is_prefill_chunk:\s*\n"
        r"(?:[ \t]*#[^\n]*\n)*"
        r"[ \t]*req_index \+= 1\s*\n"
        r"(?P<ind>[ \t]*)continue)",
        r"\g<block>\n\n"
        r"\g<ind>if self.lb_enabled and self.lb_normal_prefill:\n"
        r"\g<ind>    _is_req_pf = request.num_computed_tokens < request.num_prompt_tokens\n"
        r"\g<ind>    if lb_step_active and _is_req_pf:\n"
        r"\g<ind>        req_index += 1\n"
        r"\g<ind>        continue\n"
        r"\g<ind>    if (not lb_step_active) and (not _is_req_pf):\n"
        r"\g<ind>        req_index += 1\n"
        r"\g<ind>        continue",
        label="scheduler.py:running_phase_filter",
    )

    # 4. Cap running request prefill chunk only during wavefront prefill mode.
    src = _sub_once(
        src,
        r"(?P<block>^[ \t]*if 0 < self\.scheduler_config\.long_prefill_token_threshold < num_new_tokens:\s*\n"
        r"[ \t]*num_new_tokens = self\.scheduler_config\.long_prefill_token_threshold\s*\n"
        r"(?P<ind>[ \t]*)num_new_tokens = min\(num_new_tokens, token_budget\))",
        r"\g<block>\n"
        r"\g<ind>if lb_step_active and not self.lb_normal_prefill:\n"
        r"\g<ind>    _lb_p = getattr(request, 'lb_pending', 0)\n"
        r"\g<ind>    if request.num_computed_tokens + _lb_p < request.num_prompt_tokens:\n"
        r"\g<ind>        num_new_tokens = min(num_new_tokens, _lb_p + self.lb_prefill_chunk)",
        label="scheduler.py:running_cap",
    )

    # 5. Never schedule a partial wavefront on active LB-K steps.
    src = _sub_once(
        src,
        r"(?P<pre>^[ \t]*if self\.need_mamba_block_aligned_split:\s*\n"
        r"[ \t]*num_new_tokens = self\._mamba_block_aligned_split\(\s*\n"
        r"[ \t]*request, num_new_tokens\s*\n"
        r"[ \t]*\)\s*\n)"
        r"(?P<ind>[ \t]*)(?P<next>if num_new_tokens == 0:)",
        r"\g<pre>"
        r"\g<ind>if lb_step_active and 0 < num_new_tokens <= getattr(request, 'lb_pending', 0):\n"
        r"\g<ind>    req_index += 1\n"
        r"\g<ind>    continue\n"
        r"\g<ind>\g<next>",
        label="scheduler.py:running_guard",
    )

    # 6. Do not admit WAITING prefill requests into an active LB-K decode step in normal-prefill mode.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)if not preempted_reqs and self\._pause_state == PauseState\.UNPAUSED:$",
        r"\g<ind>if (\n"
        r"\g<ind>    not preempted_reqs\n"
        r"\g<ind>    and self._pause_state == PauseState.UNPAUSED\n"
        r"\g<ind>    and not (self.lb_enabled and self.lb_normal_prefill and lb_step_active and num_scheduled_tokens)\n"
        r"\g<ind>):",
        label="scheduler.py:waiting_gate",
    )

    # 7. Cap waiting request initial chunk (wavefront mode only) and initialize lb_stages.
    src = _sub_once(
        src,
        r"(?P<ind>[ \t]*)num_new_tokens = min\(num_new_tokens, token_budget\)\s*\n"
        r"(?P=ind)assert num_new_tokens > 0",
        r"\g<ind>num_new_tokens = min(num_new_tokens, token_budget)\n"
        r"\g<ind>if self.lb_enabled:\n"
        r"\g<ind>    if num_computed_tokens != 0:\n"
        r'\g<ind>        raise RuntimeError("Loop-Behind does not support resumed/externally cached requests")\n'
        r"\g<ind>    if not self.lb_normal_prefill:\n"
        r"\g<ind>        num_new_tokens = min(num_new_tokens, self.lb_prefill_chunk)\n"
        r"\g<ind>    if not getattr(request, 'lb_stages', ()):\n"
        r"\g<ind>        request.lb_stages = (0,) * (self.lb_width - 1)\n"
        r"\g<ind>        request.lb_pending = 0\n"
        r"\g<ind>assert num_new_tokens > 0",
        label="scheduler.py:waiting_cap",
    )

    # 8. Prevent waiting-OOM spin when normal-prefill step couldn't admit waiting requests.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)# Check if the scheduling constraints are satisfied\.$",
        r"\g<ind>if (\n"
        r"\g<ind>    self.lb_enabled\n"
        r"\g<ind>    and self.lb_normal_prefill\n"
        r"\g<ind>    and (not lb_step_active)\n"
        r"\g<ind>    and (not num_scheduled_tokens)\n"
        r"\g<ind>    and self.running\n"
        r"\g<ind>):\n"
        r"\g<ind>    self._lb_blocked_free_blocks = self.kv_cache_manager.block_pool.get_num_free_blocks()\n\n"
        r"\g<0>",
        label="scheduler.py:waiting_oom_guard",
    )

    # 9. Populate lb_step_active, lb_pending, and lb_stages on SchedulerOutput.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,\s*\n",
        r"\g<0>"
        r"\g<ind>lb_step_active=(lb_step_active and bool(num_scheduled_tokens)),\n"
        r"\g<ind>lb_pending=(\n"
        r"\g<ind>    {rid: getattr(self.requests[rid], 'lb_pending', 0) for rid in num_scheduled_tokens}\n"
        r"\g<ind>    if (lb_step_active and num_scheduled_tokens) else None\n"
        r"\g<ind>),\n"
        r"\g<ind>lb_stages=(\n"
        r"\g<ind>    {\n"
        r"\g<ind>        rid: (\n"
        r"\g<ind>            getattr(self.requests[rid], 'lb_stages', ())\n"
        r"\g<ind>            if len(getattr(self.requests[rid], 'lb_stages', ())) == self.lb_width - 1\n"
        r"\g<ind>            else (0,) * (self.lb_width - 1)\n"
        r"\g<ind>        )\n"
        r"\g<ind>        for rid in num_scheduled_tokens\n"
        r"\g<ind>    }\n"
        r"\g<ind>    if (lb_step_active and num_scheduled_tokens) else None\n"
        r"\g<ind>),\n",
        label="scheduler.py:scheduler_output",
    )

    # 10. Block preemption while Loop-Behind is active.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)assert request\.status == RequestStatus\.RUNNING, \(",
        r"\g<ind>if self.lb_enabled:\n"
        r'\g<ind>    raise RuntimeError(f"LB_PREEMPTION_BLOCKED request={request.request_id}")\n'
        r"\g<0>",
        label="scheduler.py:preempt_guard",
    )

    # 11. Generalized multi-stage advancement in _update_after_schedule (active LB steps only).
    src = _sub_once(
        src,
        r"(?P<ind>[ \t]*)request\.num_computed_tokens \+= num_scheduled_token\s*\n"
        r"(?P=ind)request\.num_in_flight_tokens \+= num_scheduled_token\s*\n"
        r"(?P<mid>(?:[ \t]*if self\.defer_block_free:[\s\S]*?request\.last_sched_seq = self\.sched_step_seq\s*\n)?)"
        r"(?P=ind)request\.is_prefill_chunk = request\.num_computed_tokens < \(",
        r"\g<ind>computed_after_forward = request.num_computed_tokens + num_scheduled_token\n"
        r"\g<ind>if self.lb_enabled and scheduler_output.lb_step_active:\n"
        r"\g<ind>    stages = getattr(request, 'lb_stages', ())\n"
        r"\g<ind>    if len(stages) != self.lb_width - 1:\n"
        r"\g<ind>        stages = (0,) * (self.lb_width - 1)\n"
        r"\g<ind>    pending = sum(stages)\n"
        r"\g<ind>    if pending != getattr(request, 'lb_pending', 0) or num_scheduled_token <= pending:\n"
        r'\g<ind>        raise RuntimeError(f"incomplete LB-{self.lb_width} wavefront for {req_id}: stages={stages}, scheduled={num_scheduled_token}")\n'
        r"\g<ind>    new_count = num_scheduled_token - pending\n"
        r"\g<ind>    request.num_computed_tokens += stages[0]\n"
        r"\g<ind>    request.lb_stages = stages[1:] + (new_count,)\n"
        r"\g<ind>    request.lb_pending = sum(request.lb_stages)\n"
        r"\g<ind>else:\n"
        r"\g<ind>    request.num_computed_tokens = computed_after_forward\n"
        r"\g<ind>request.num_in_flight_tokens += num_scheduled_token\n"
        r"\g<mid>"
        r"\g<ind>request.is_prefill_chunk = computed_after_forward < (",
        label="scheduler.py:update_after_schedule",
    )
    return src


def patch_gpu_model_runner_py(src: str) -> str:
    """Install compact LB-K buffers, slot masking, and sparse full_attn metadata hooks."""
    src = _ensure_import(
        src,
        "import os",
        after_pattern=r"^import itertools$",
        label="gpu_model_runner.py:import_os",
    )
    src = _ensure_import(
        src,
        "import vllm.lb_state as lb_state",
        after_pattern=r"^import vllm\.envs as envs$",
        label="gpu_model_runner.py:import_lb_state",
    )

    # 1. self.lb_enabled flag.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)self\.max_num_reqs\s*=\s*scheduler_config\.max_num_seqs$",
        r"\g<0>\n\g<ind>self.lb_enabled = lb_state.enabled",
        label="gpu_model_runner.py:lb_enabled",
    )

    # 2. Persistent LB-K GPU buffers right before self.input_ids.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)self\.input_ids\s*=\s*self\._make_buffer\(self\.max_num_tokens,\s*dtype=torch\.int32\)$",
        r"\g<ind>if self.lb_enabled:\n"
        r"\g<ind>    self.lb_pending_mask = self._make_buffer(self.max_num_tokens, dtype=torch.bool)\n"
        r"\g<ind>    self.lb_pending_mask.cpu.fill_(False)\n"
        r"\g<ind>    self.lb_pending_mask.gpu.zero_()\n"
        r"\g<ind>    lb_state.pending_mask = self.lb_pending_mask.gpu\n"
        r"\g<ind>    M = self.max_num_tokens\n"
        r"\g<ind>    K = lb_state.width\n"
        r"\g<ind>    hidden = int(self.model_config.hf_config.hidden_size)\n"
        r"\g<ind>    entry_width = hidden if K == 2 else 2 * hidden\n"
        r"\g<ind>    self.lb_bookkeeper = lb_state.CompactLoopBehindBookkeeper(\n"
        r"\g<ind>        M, K, max_num_reqs=self.max_num_reqs, prefill_chunk_k=(1 if lb_state.normal_prefill else lb_state.prefill_chunk)\n"
        r"\g<ind>    )\n"
        r"\g<ind>    self.lb_src = self._make_buffer(M, dtype=torch.int64)\n"
        r"\g<ind>    self.lb_dst = self._make_buffer(M, dtype=torch.int64)\n"
        r"\g<ind>    for _b in (self.lb_src, self.lb_dst):\n"
        r"\g<ind>        _b.np.fill(self.lb_bookkeeper.sink)\n"
        r"\g<ind>        _b.copy_to_gpu()\n"
        r"\g<ind>    lb_state.src_idx = self.lb_src.gpu\n"
        r"\g<ind>    lb_state.dst_idx = self.lb_dst.gpu\n"
        r"\g<ind>    lb_state.entry2 = torch.zeros(\n"
        r"\g<ind>        (2 * self.lb_bookkeeper.cap + 1, entry_width),\n"
        r"\g<ind>        dtype=self.dtype,\n"
        r"\g<ind>        device=self.device,\n"
        r"\g<ind>    )\n"
        r"\g<ind>    if K >= 3:\n"
        r"\g<ind>        lb_state.step_base = torch.zeros((M, hidden), dtype=self.dtype, device=self.device)\n"
        r'\g<ind>    logger.info("LB-%d compact ENTRY2: %d x %d (%.3f GiB), prefill=%s, sparse=%s", K, lb_state.entry2.shape[0], entry_width, lb_state.entry2.numel() * lb_state.entry2.element_size() / 1024**3, lb_state.prefill_mode, lb_state.sparse_mode)\n'
        r"\g<ind>    if lb_state.sparse:\n"
        r"\g<ind>        self.lb_new = self._make_buffer(M, dtype=torch.int64)\n"
        r"\g<ind>        self.lb_new.np[:] = np.arange(M, dtype=np.int64)\n"
        r"\g<ind>        self.lb_new.copy_to_gpu()\n"
        r"\g<ind>        lb_state.new_idx = self.lb_new.gpu\n"
        r"\g<ind>        lb_state.new_stride_idx = torch.arange(K - 1, K * M, K, dtype=torch.int64, device=self.device)[:M]\n"
        r"\g<ind>        lb_state.zero_idx = torch.zeros(1, dtype=torch.int64, device=self.device)\n"
        r"\g<ind>    if lb_state.sparse_full_attn:\n"
        r"\g<ind>        self.lb_pc_qstart = self._make_buffer(self.max_num_reqs + 1, dtype=torch.int32)\n"
        r"\g<ind>        self.lb_pc_qstart.np[:] = 0\n"
        r"\g<ind>        self.lb_pc_qstart.copy_to_gpu()\n"
        r"\g<ind>        self.lb_pc_pos = torch.zeros(M, dtype=torch.int64, device=self.device)\n"
        r"\g<ind>        self.lb_max_new_qlen = 1\n"
        r"\g<0>",
        label="gpu_model_runner.py:buffers",
    )

    # 3. Generalized uniform_decode_query_len.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)self\.uniform_decode_query_len\s*=\s*(?P<rhs>[^\n]+)$",
        r"\g<ind>self.uniform_decode_query_len = lb_state.width if self.lb_enabled else (\g<rhs>)",
        label="gpu_model_runner.py:uniform_decode_query_len",
    )

    # 4. Per-step LB-K bookkeeping in _prepare_inputs (bypassed on normal-loop prefill steps).
    src = _sub_once(
        src,
        r"(?P<head>^[ \t]*cu_num_tokens = self\._get_cumsum_and_arange\(\s*\n"
        r"[ \t]*num_scheduled_tokens, self\.query_pos\.np\s*\n"
        r"(?P<ind>[ \t]*)\))",
        r"\g<head>\n"
        r"\g<ind>if self.lb_enabled:\n"
        r"\g<ind>    lb_state.step_active = bool(scheduler_output.lb_step_active)\n"
        r"\g<ind>    if lb_state.step_active:\n"
        r"\g<ind>        if scheduler_output.lb_pending is None:\n"
        r'\g<ind>            raise RuntimeError("missing Loop-Behind scheduler metadata")\n'
        r"\g<ind>        pending = np.asarray([scheduler_output.lb_pending[rid] for rid in self.input_batch.req_ids[:num_reqs]], dtype=np.int32)\n"
        r"\g<ind>        total = int(cu_num_tokens[-1])\n"
        r"\g<ind>        self.lb_pending_mask.np[:total] = self.query_pos.np[:total] < np.repeat(pending, num_scheduled_tokens)\n"
        r"\g<ind>        self.lb_pending_mask.np[total:].fill(False)\n"
        r"\g<ind>        self.lb_pending_mask.copy_to_gpu()\n"
        r"\g<ind>        self._lb_prepare_rows(scheduler_output, pending, num_scheduled_tokens, cu_num_tokens, req_indices, num_reqs, total)\n"
        r"\g<ind>    else:\n"
        r"\g<ind>        for _rid in scheduler_output.finished_req_ids:\n"
        r"\g<ind>            self.lb_bookkeeper.loc.pop(_rid, None)",
        label="gpu_model_runner.py:prepare_inputs",
    )

    # 5. Fixed max_seq_len option for SWA graph stability.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)if for_cudagraph_capture:\s*\n(?P<next>[ \t]*# For some attention backends)",
        r"\g<ind>if for_cudagraph_capture or lb_state.fixed_maxseq:\n\g<next>",
        label="gpu_model_runner.py:fixed_maxseq",
    )

    # 6. Mask prelude/coda slot mappings in _get_slot_mappings (active LB dense / rows only).
    src = _sub_once(
        src,
        r"(?P<loop>^[ \t]*for gid, kv_cache_group in enumerate\(self\.kv_cache_config\.kv_cache_groups\):\s*\n"
        r"[ \t]*slot_mapping = slot_mappings_by_gid\[gid\]\s*\n"
        r"[ \t]*for layer_name in kv_cache_group\.layer_names:\s*\n"
        r"[ \t]*slot_mappings_by_layer\[layer_name\] = slot_mapping\s*\n)"
        r"\s*\n(?P<ind>[ \t]*)(?P<tail>if ubatch_slices is not None:)",
        r"\g<loop>\n"
        r"\g<ind>if self.lb_enabled and lb_state.step_active and not lb_state.sparse_full_attn:\n"
        r"\g<ind>    if ubatch_slices is not None:\n"
        r'\g<ind>        raise RuntimeError("Loop-Behind does not support microbatching")\n'
        r"\g<ind>    self._lb_mask_slot_mappings(slot_mappings_by_gid, slot_mappings_by_layer)\n\n"
        r"\g<ind>\g<tail>",
        label="gpu_model_runner.py:mask_slots",
    )

    # 7. Helper methods right before _is_all_reqs_chunked_prefill.
    helpers = '''    def _lb_pc_layers_by_gid(self) -> dict[int, list[str]]:
        cached = getattr(self, "_lb_pc_names", None)
        if cached is None:
            import re as _re
            cfg = self.model_config.hf_config
            lo = cfg.n_input_layers
            hi = lo + cfg.n_recurrent_layers
            cached = {}
            for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
                names = []
                for name in group.layer_names:
                    m = _re.search(r"\\.layers\\.(\\d+)\\.", name)
                    if m is None:
                        raise RuntimeError(f"Cannot parse Dory layer index from {name}")
                    idx = int(m.group(1))
                    if idx < lo or idx >= hi:
                        names.append(name)
                if names:
                    cached[gid] = names
            self._lb_pc_names = cached
            self._lb_mask_bufs = {}
            self._lb_pc_slot_bufs = {}
        return cached

    def _lb_prepare_rows(
        self,
        scheduler_output,
        pending,
        num_sched,
        cu_num_tokens,
        req_indices,
        num_reqs,
        total,
    ) -> None:
        """Compact double-buffered LB-K bookkeeping & sparse prelude/coda indices."""
        is_pend = self.lb_pending_mask.np[:total]
        if lb_state.sparse:
            new_rows = np.flatnonzero(~is_pend)
            n_new = int(len(new_rows))
            self.lb_new.np[:n_new] = new_rows
            self.lb_new.copy_to_gpu(n_new)
            lb_state.num_new = n_new
        if lb_state.sparse_full_attn:
            new_counts = (num_sched[:num_reqs] - pending[:num_reqs]).astype(np.int32)
            self.lb_max_new_qlen = int(new_counts.max()) if num_reqs > 0 else 1
            self.lb_pc_qstart.np[0] = 0
            if num_reqs > 0:
                np.cumsum(new_counts, out=self.lb_pc_qstart.np[1 : num_reqs + 1])
                self.lb_pc_qstart.np[num_reqs + 1 :].fill(self.lb_pc_qstart.np[num_reqs])
            else:
                self.lb_pc_qstart.np[1:].fill(0)
            self.lb_pc_qstart.copy_to_gpu(self.max_num_reqs + 1)

        if scheduler_output.lb_stages is None:
            raise RuntimeError("Missing lb_stages in SchedulerOutput")
        req_ids = self.input_batch.req_ids[:num_reqs]
        hi, carries = self.lb_bookkeeper.step(
            req_ids=req_ids,
            stages_by_req=scheduler_output.lb_stages,
            num_sched=num_sched,
            cu_num_tokens=cu_num_tokens,
            req_indices=req_indices,
            query_pos=self.query_pos.np,
            finished_req_ids=scheduler_output.finished_req_ids,
            src_out=self.lb_src.np,
            dst_out=self.lb_dst.np,
        )
        self.lb_src.copy_to_gpu(hi)
        self.lb_dst.copy_to_gpu(hi)
        if carries:
            ent = lb_state.entry2
            src_cat = np.concatenate(
                [np.arange(c, dtype=np.int64) + s for s, _, c in carries]
            )
            dst_cat = np.concatenate(
                [np.arange(c, dtype=np.int64) + d for _, d, c in carries]
            )
            si = torch.from_numpy(src_cat).to(self.device)
            di = torch.from_numpy(dst_cat).to(self.device)
            ent.index_copy_(0, di, ent.index_select(0, si))

    def _lb_mask_slot_mappings(self, by_gid, by_layer) -> None:
        """Mask pending rows (-1) for prelude & coda layers outside torch.compile."""
        names_by_gid = self._lb_pc_layers_by_gid()
        pending = self.lb_pending_mask.gpu
        for gid, names in names_by_gid.items():
            src = by_gid[gid]
            n = src.shape[0]
            buf = self._lb_mask_bufs.get(gid)
            if buf is None:
                buf = torch.full(
                    (self.max_num_tokens,), -1, dtype=src.dtype, device=src.device
                )
                self._lb_mask_bufs[gid] = buf
            out = buf[:n]
            out.copy_(src)
            out.masked_fill_(pending[:n], -1)
            for name in names:
                by_layer[name] = out

    def _lb_override_pc_sparse_attn(
        self,
        *,
        attn_metadata,
        slot_mappings_by_layer,
        slot_mappings_by_group,
        num_tokens: int,
        num_tokens_padded: int | None,
        num_reqs: int,
        num_reqs_padded: int | None,
        for_cudagraph_capture: bool,
        is_dummy: bool,
    ) -> None:
        """Install dedicated compact prelude/coda FlashAttentionMetadata & slot_mapping."""
        if not isinstance(attn_metadata, dict) or not attn_metadata:
            return
        if not isinstance(slot_mappings_by_layer, dict) or slot_mappings_by_group is None:
            return

        K = lb_state.width
        n_eff = num_tokens_padded if num_tokens_padded is not None else num_tokens
        r_eff = num_reqs_padded if num_reqs_padded is not None else num_reqs
        pad_attn = num_tokens_padded is not None

        if is_dummy:
            lb_state.num_new = None
            if n_eff < K:
                pc_tokens = 1
                pc_max_qlen = 1
                self.lb_pc_qstart.np[0] = 0
                self.lb_pc_qstart.np[1 : r_eff + 1] = 1
                self.lb_pc_qstart.copy_to_gpu(r_eff + 1)
                pc_idx = lb_state.zero_idx
            else:
                pc_tokens = n_eff // K
                pc_max_qlen = 1
                self.lb_pc_qstart.np[0] = 0
                self.lb_pc_qstart.np[1 : r_eff + 1] = np.minimum(
                    np.arange(1, r_eff + 1, dtype=np.int32), pc_tokens
                )
                self.lb_pc_qstart.copy_to_gpu(r_eff + 1)
                pc_idx = lb_state.new_stride_idx[:pc_tokens]
        elif pad_attn and n_eff >= K and n_eff % K == 0:
            pc_tokens = n_eff // K
            pc_max_qlen = 1
            pc_idx = lb_state.new_stride_idx[:pc_tokens]
        else:
            pc_tokens = int(lb_state.num_new or 0)
            if pc_tokens < 1:
                raise RuntimeError("LB sparse_full_attn received step with zero new rows")
            pc_max_qlen = self.lb_max_new_qlen
            pc_idx = lb_state.new_idx[:pc_tokens]

        if for_cudagraph_capture or lb_state.fixed_maxseq:
            max_seq_len = self.max_model_len
        else:
            max_seq_len = int(self.optimistic_seq_lens_cpu.numpy()[:num_reqs].max().item())

        self.lb_pc_pos[:pc_tokens].copy_(self.positions.index_select(0, pc_idx))
        names_by_gid = self._lb_pc_layers_by_gid()

        seq_lens_cpu = self.optimistic_seq_lens_cpu[:r_eff]
        num_computed_cpu = self.input_batch.num_computed_tokens_cpu_tensor[:r_eff]
        num_prompt_cpu = self.input_batch.num_prompt_tokens_cpu_tensor[:r_eff]
        is_prefilling = num_computed_cpu < num_prompt_cpu
        is_prefilling[num_reqs:] = False

        for gid, pc_names in names_by_gid.items():
            src_slots = slot_mappings_by_group[gid]
            buf = self._lb_pc_slot_bufs.get(gid)
            if buf is None:
                buf = torch.full(
                    (self.max_num_tokens,), -1, dtype=src_slots.dtype, device=src_slots.device
                )
                self._lb_pc_slot_bufs[gid] = buf
            pc_slots = buf[:pc_tokens]
            if is_dummy:
                pc_slots.fill_(-1)
            else:
                pc_slots.copy_(src_slots.index_select(0, pc_idx))

            blk_table = self.input_batch.block_table[gid].get_device_tensor(r_eff)
            blk_table[num_reqs:r_eff].fill_(NULL_BLOCK_ID)
            cm_pc = CommonAttentionMetadata(
                query_start_loc=self.lb_pc_qstart.gpu[: r_eff + 1],
                query_start_loc_cpu=self.lb_pc_qstart.cpu[: r_eff + 1],
                seq_lens=self.seq_lens[:r_eff],
                _seq_lens_cpu=seq_lens_cpu,
                _num_computed_tokens_cpu=num_computed_cpu,
                seq_lens_cpu_upper_bound=seq_lens_cpu,
                num_reqs=r_eff,
                num_actual_tokens=pc_tokens,
                max_query_len=pc_max_qlen,
                max_seq_len=max_seq_len,
                block_table_tensor=blk_table,
                slot_mapping=pc_slots,
                causal=True,
                is_prefilling=is_prefilling,
                positions=self.lb_pc_pos[:pc_tokens],
            )
            builder = self.attn_groups[gid][0].get_metadata_builder(0)
            if for_cudagraph_capture:
                meta_pc = builder.build_for_cudagraph_capture(cm_pc)
            else:
                meta_pc = builder.build(common_prefix_len=0, common_attn_metadata=cm_pc)
            for name in pc_names:
                attn_metadata[name] = meta_pc
                slot_mappings_by_layer[name] = pc_slots

'''
    src = _sub_once(
        src,
        r"^    def _is_all_reqs_chunked_prefill\(self\) -> bool:",
        helpers + "    def _is_all_reqs_chunked_prefill(self) -> bool:",
        label="gpu_model_runner.py:helpers",
        expand=False,
    )

    # 8. force_uniform_decode enforces lb_step_active AND lb_pending == K - 1.
    src = _sub_once(
        src,
        r"^(?P<ind>[ \t]*)use_cascade_attn=cascade_attn_prefix_lens is not None,\s*\n",
        r"\g<0>"
        r"\g<ind>force_uniform_decode=(\n"
        r"\g<ind>    (\n"
        r"\g<ind>        bool(lb_state.step_active)\n"
        r"\g<ind>        and bool(np.all(num_scheduled_tokens_np == lb_state.width))\n"
        r"\g<ind>        and scheduler_output.lb_pending is not None\n"
        r"\g<ind>        and all(scheduler_output.lb_pending[rid] == lb_state.width - 1 for rid in req_ids)\n"
        r"\g<ind>    )\n"
        r"\g<ind>    if self.lb_enabled else None\n"
        r"\g<ind>),\n",
        label="gpu_model_runner.py:force_uniform_decode",
    )

    # 9. Hook sparse prelude/coda metadata override in execute_model & _dummy_run.
    src = _sub_once(
        src,
        r"(?P<call>^[ \t]*cascade_attn_prefix_lens=cascade_attn_prefix_lens,\s*\n"
        r"[ \t]*slot_mappings=slot_mappings_by_group,\s*\n"
        r"[ \t]*\)\s*\n"
        r"(?P<ind>[ \t]*)\))",
        r"\g<call>\n"
        r"\g<ind>if self.lb_enabled and lb_state.step_active and lb_state.sparse_full_attn:\n"
        r"\g<ind>    self._lb_override_pc_sparse_attn(\n"
        r"\g<ind>        attn_metadata=attn_metadata,\n"
        r"\g<ind>        slot_mappings_by_layer=slot_mappings,\n"
        r"\g<ind>        slot_mappings_by_group=slot_mappings_by_group,\n"
        r"\g<ind>        num_tokens=num_tokens_unpadded,\n"
        r"\g<ind>        num_tokens_padded=num_tokens_padded if pad_attn else None,\n"
        r"\g<ind>        num_reqs=num_reqs,\n"
        r"\g<ind>        num_reqs_padded=num_reqs_padded if pad_attn else None,\n"
        r"\g<ind>        for_cudagraph_capture=False,\n"
        r"\g<ind>        is_dummy=False,\n"
        r"\g<ind>    )",
        label="gpu_model_runner.py:exec_pc_attn",
    )

    src = _sub_once(
        src,
        r"(?P<call>^[ \t]*for_cudagraph_capture=is_graph_capturing,\s*\n"
        r"[ \t]*slot_mappings=slot_mappings_by_group,\s*\n"
        r"[ \t]*use_spec_decode=self\.speculative_config is not None,\s*\n"
        r"(?P<ind>[ \t]*)\))",
        r"\g<call>\n"
        r"\g<ind>if (\n"
        r"\g<ind>    self.lb_enabled\n"
        r"\g<ind>    and lb_state.normal_prefill\n"
        r"\g<ind>    and not torch.cuda.is_current_stream_capturing()\n"
        r"\g<ind>    and attn_metadata is not None\n"
        r"\g<ind>    and not getattr(self, '_lb_pf_graph_warmed', False)\n"
        r"\g<ind>):\n"
        r"\g<ind>    self._lb_pf_graph_warmed = True\n"
        r"\g<ind>    lb_state.step_active = False\n"
        r"\g<ind>    with set_forward_context(\n"
        r"\g<ind>        attn_metadata,\n"
        r"\g<ind>        self.vllm_config,\n"
        r"\g<ind>        num_tokens=num_tokens_padded,\n"
        r"\g<ind>        num_tokens_across_dp=num_tokens_across_dp,\n"
        r"\g<ind>        cudagraph_runtime_mode=CUDAGraphMode.NONE,\n"
        r"\g<ind>        batch_descriptor=batch_desc,\n"
        r"\g<ind>        ubatch_slices=ubatch_slices_padded,\n"
        r"\g<ind>        slot_mapping=slot_mappings,\n"
        r"\g<ind>    ):\n"
        r"\g<ind>        self.model(\n"
        r"\g<ind>            input_ids=self.input_ids.gpu[:num_tokens_padded],\n"
        r"\g<ind>            positions=self.positions[:num_tokens_padded],\n"
        r"\g<ind>        )\n"
        r"\g<ind>    torch.cuda.synchronize()\n"
        r"\g<ind>if self.lb_enabled:\n"
        r"\g<ind>    lb_state.step_active = True\n"
        r"\g<ind>if self.lb_enabled and lb_state.sparse:\n"
        r"\g<ind>    lb_state.num_new = None\n"
        r"\g<ind>if self.lb_enabled and lb_state.sparse_full_attn:\n"
        r"\g<ind>    self._lb_override_pc_sparse_attn(\n"
        r"\g<ind>        attn_metadata=attn_metadata,\n"
        r"\g<ind>        slot_mappings_by_layer=slot_mappings,\n"
        r"\g<ind>        slot_mappings_by_group=slot_mappings_by_group,\n"
        r"\g<ind>        num_tokens=num_tokens_unpadded,\n"
        r"\g<ind>        num_tokens_padded=num_tokens_padded if pad_attn else None,\n"
        r"\g<ind>        num_reqs=num_reqs,\n"
        r"\g<ind>        num_reqs_padded=num_reqs_padded,\n"
        r"\g<ind>        for_cudagraph_capture=is_graph_capturing,\n"
        r"\g<ind>        is_dummy=True,\n"
        r"\g<ind>    )",
        label="gpu_model_runner.py:dummy_pc_attn",
    )
    return src


def patch_dory_py(src: str) -> str:
    """Add compiled Loop-Behind (LB-K) decode & normal Loop=K prefill to stock ``dory.py``."""
    src = _ensure_import(
        src,
        "import vllm.lb_state as lb_state",
        after_pattern=r"^from vllm\.compilation\.decorators import support_torch_compile$",
        label="dory.py:import_lb_state",
    )
    src = _ensure_import(
        src,
        "from vllm.forward_context import get_forward_context",
        after_pattern=r"^from vllm\.distributed import get_tensor_model_parallel_world_size$",
        label="dory.py:import_fwd_ctx",
    )

    # 1. Optional Triton fused norms (also active automatically during eager normal prefill).
    src = _sub_once(
        src,
        r"^EPS = 1e-6\s*\n\s*\n"
        r"def justnorm\(x: torch\.Tensor, dim: int = -1\) -> torch\.Tensor:[\s\S]*?"
        r"def slerp_alpha\(a, b, alpha, alpha_scale\):\s*\n"
        r"    return slerp_norm\(a, b, \(alpha\.float\(\) \* alpha_scale\)\.abs\(\)\)",
        """from . import dory_lb_ops

EPS = 1e-6
_FUSED_NORMS = dory_lb_ops.env_fused_norms_enabled()
if lb_state.enabled:
    dory_lb_ops.register_lb_custom_ops()


def justnorm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    \"\"\"NGPT normalization: x * rsqrt(sum(x^2) + eps), fp32 accumulation.\"\"\"
    if (_FUSED_NORMS or lb_state.in_normal_prefill) and dim in (-1, x.ndim - 1):
        out = dory_lb_ops.fused_norm(x, EPS)
        if out is not None:
            return out
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).sum(dim=dim, keepdim=True) + EPS)
    return y.to(x.dtype)


def slerp_norm(a: torch.Tensor, b: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    ya, yb = justnorm(a).float(), justnorm(b).float()
    return justnorm(ya + lr.float() * (yb - ya)).to(a.dtype)


def slerp_alpha(a, b, alpha, alpha_scale):
    if _FUSED_NORMS or lb_state.in_normal_prefill:
        out = dory_lb_ops.fused_slerp(a, b, alpha, alpha_scale, EPS)
        if out is not None:
            return out
    return slerp_norm(a, b, (alpha.float() * alpha_scale).abs())""",
        label="dory.py:norms_and_ops",
    )

    # 2. Add forward_lb_rows on DoryAttention & DoryDecoderLayer (for sparse='rows' ablation).
    src = _sub_once(
        src,
        r"(?P<tail>        out = justnorm\(out\)\s*\n        out, _ = self\.o_proj\(out\)\s*\n        return out\s*\n)(\s*\nclass DoryMLP\(nn\.Module\):)",
        r"\g<tail>"
        """
    def forward_lb_rows(self, positions_new, hidden_states, new_idx, n_all):
        \"\"\"Sparse prelude/coda projections with zero-padded attention queries.\"\"\"
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        gate, _ = self.g_proj(hidden_states)
        q, k = self.rotary_emb(positions_new, q, k)
        m = q.shape[0]
        sqk = (self.sqk.float() * self._sqk_factor).view(1, self.num_heads, self.head_dim)
        q = (
            sqk.square() * justnorm(q.reshape(m, self.num_heads, self.head_dim)).float()
        ).to(q.dtype).view(m, self.q_size)
        k = justnorm(k.reshape(m, self.num_kv_heads, self.head_dim)).view(m, self.kv_size)
        v = v.contiguous()
        q_full = q.new_zeros((n_all, self.q_size)).index_copy(0, new_idx, q)
        k_full = k.new_zeros((n_all, self.kv_size)).index_copy(0, new_idx, k)
        v_full = v.new_zeros((n_all, self.kv_size)).index_copy(0, new_idx, v)
        out = self.attn[0](q_full, k_full, v_full).index_select(0, new_idx)
        sg = (self.s_gate.float() * self._s_gate_factor).square()
        out = (out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype)
        return self.o_proj(justnorm(out))[0]
"""
        r"\g<2>",
        label="dory.py:attn_lb_rows",
    )

    src = _sub_once(
        src,
        r"(?P<tail>        out = self\.mixer\(hidden_states\)\s*\n        return slerp_alpha\(residual, out, self\.mlp_alpha, self\._alpha_scale\)\s*\n)(\s*\n@support_torch_compile)",
        r"\g<tail>"
        """
    def forward_lb_rows(self, positions_new, hidden_states, new_idx, n_all):
        residual = hidden_states
        if self.is_attention:
            out = self.mixer.forward_lb_rows(positions_new, hidden_states, new_idx, n_all)
            return slerp_alpha(residual, out, self.attn_alpha, self._alpha_scale)
        out = self.mixer(hidden_states)
        return slerp_alpha(residual, out, self.mlp_alpha, self._alpha_scale)
"""
        r"\g<2>",
        label="dory.py:layer_lb_rows",
    )

    # 3. Add LB-K init validation, normal-loop prefill method, and compiled LB forward to DoryBackbone.
    src = _sub_once(
        src,
        r"(?P<end_init>                for i in range\(config\.num_hidden_layers\)\s*\n            \]\s*\n        \)\s*\n)\s*\n"
        r"    def forward\(\s*\n"
        r"        self,\s*\n"
        r"        input_ids: torch\.Tensor \| None,\s*\n"
        r"        positions: torch\.Tensor,\s*\n"
        r"        inputs_embeds: torch\.Tensor \| None = None,\s*\n"
        r"    \) -> torch\.Tensor:",
        r"\g<end_init>"
        """        if lb_state.enabled:
            if config.recurrent_kv_cache_mode != "last_loop":
                raise ValueError("Loop-Behind requires last_loop KV cache")
            if self.num_loops != lb_state.width:
                raise ValueError(
                    f"LB-{lb_state.width} requires n_recurrent_loops={lb_state.width}, "
                    f"got {self.num_loops}"
                )
            first_full = next(
                i for i in range(n_in, n_in + n_rec)
                if config.layer_types[i] == "full_attention"
            )
            self.lb_slot_layer_name = self.layers[first_full].mixer.attn[0].layer_name
            lb_state.slot_layer_name = self.lb_slot_layer_name

    def _forward_normal_loop_raw(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        if inputs_embeds is None:
            input_ids = input_ids.clamp(0, c.vocab_size - 1)
        h = inputs_embeds if inputs_embeds is not None else self.embeddings(input_ids)
        for layer in self.layers[:n_in]:
            h = layer(positions, h)
        input_h = h
        state = input_h
        for i in range(self.num_loops):
            h = justnorm(state + input_h)
            for layer in self.layers[n_in : n_in + n_rec]:
                h = layer(positions, h, loop_idx=i)
            state = justnorm(h)
        h = state
        for layer in self.layers[n_in + n_rec :]:
            h = layer(positions, h)
        return h

    def forward_normal_loop(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        \"\"\"Whole-model compiled Loop=K prefill graph (exact parity with native Loop=K).\"\"\"
        fn = getattr(self, "_compiled_normal_loop", None)
        if fn is None:
            if getattr(self, "do_not_compile", False):
                fn = self._forward_normal_loop_raw
            else:
                fn = torch.compile(self._forward_normal_loop_raw, dynamic=True)
            self._compiled_normal_loop = fn
        return fn(input_ids, positions, inputs_embeds)

    def _lb_forward_compiled_dense(self, input_ids, positions, inputs_embeds=None):
        c = self.config
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        if inputs_embeds is None:
            input_ids = input_ids.clamp(0, c.vocab_size - 1)
        h = inputs_embeds if inputs_embeds is not None else self.embeddings(input_ids)
        for layer in self.layers[:n_in]:
            h = layer(positions, h)
        input_h = h
        h = torch.ops.vllm.dory_lb_begin(input_h)
        for layer in self.layers[n_in : n_in + n_rec]:
            h = layer(positions, h, loop_idx=0)
        h = torch.ops.vllm.dory_lb_finish(h, input_h)
        for layer in self.layers[n_in + n_rec :]:
            h = layer(positions, h)
        return h

    def _lb_forward_compiled_sparse_rows(self, input_ids, positions, new_idx, inputs_embeds=None):
        c = self.config
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        n_all = positions.shape[0]
        positions_new = positions.index_select(0, new_idx)
        if inputs_embeds is None:
            ids = input_ids.index_select(0, new_idx).clamp(0, c.vocab_size - 1)
            h = self.embeddings(ids)
        else:
            h = inputs_embeds.index_select(0, new_idx)
        for layer in self.layers[:n_in]:
            h = layer.forward_lb_rows(positions_new, h, new_idx, n_all)
        input_h = h
        h = torch.ops.vllm.dory_lb_begin_sparse(input_h, new_idx, positions)
        for layer in self.layers[n_in : n_in + n_rec]:
            h = layer(positions, h, loop_idx=0)
        h = torch.ops.vllm.dory_lb_finish_sparse(h, input_h, new_idx)
        for layer in self.layers[n_in + n_rec :]:
            h = layer.forward_lb_rows(positions_new, h, new_idx, n_all)
        return h.new_zeros((n_all, h.shape[1])).index_copy(0, new_idx, h)

    def _lb_forward_compiled_sparse_full_attn(
        self, input_ids, positions, new_idx, inputs_embeds=None
    ):
        c = self.config
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        n_all = positions.shape[0]
        positions_new = positions.index_select(0, new_idx)
        if inputs_embeds is None:
            ids = input_ids.index_select(0, new_idx).clamp(0, c.vocab_size - 1)
            h = self.embeddings(ids)
        else:
            h = inputs_embeds.index_select(0, new_idx)
        for layer in self.layers[:n_in]:
            h = layer(positions_new, h)
        input_h = h
        h = torch.ops.vllm.dory_lb_begin_sparse(input_h, new_idx, positions)
        for layer in self.layers[n_in : n_in + n_rec]:
            h = layer(positions, h, loop_idx=0)
        h = torch.ops.vllm.dory_lb_finish_sparse(h, input_h, new_idx)
        for layer in self.layers[n_in + n_rec :]:
            h = layer(positions_new, h)
        return h.new_zeros((n_all, h.shape[1])).index_copy(0, new_idx, h)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        lb_new_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if lb_state.enabled:
            if lb_state.sparse_full_attn:
                return self._lb_forward_compiled_sparse_full_attn(
                    input_ids, positions, lb_new_idx, inputs_embeds
                )
            if lb_state.sparse:
                return self._lb_forward_compiled_sparse_rows(
                    input_ids, positions, lb_new_idx, inputs_embeds
                )
            return self._lb_forward_compiled_dense(input_ids, positions, inputs_embeds)""",
        label="dory.py:backbone_lb",
    )

    # 4. Dispatch normal-loop prefill vs compiled LB-K decode in DoryForCausalLM.forward.
    src = _sub_once(
        src,
        r"(?P<ind>[ \t]*)return self\.backbone\(input_ids, positions, inputs_embeds=inputs_embeds\)",
        r"\g<ind>if lb_state.enabled:\n"
        r"\g<ind>    if lb_state.normal_prefill and not lb_state.step_active:\n"
        r"\g<ind>        return self.backbone.forward_normal_loop(\n"
        r"\g<ind>            input_ids, positions, inputs_embeds=inputs_embeds\n"
        r"\g<ind>        )\n"
        r"\g<ind>    if lb_state.sparse:\n"
        r"\g<ind>        n = positions.shape[0]\n"
        r"\g<ind>        K = lb_state.width\n"
        r"\g<ind>        bd = get_forward_context().batch_descriptor\n"
        r"\g<ind>        if lb_state.num_new is None:\n"
        r"\g<ind>            idx = lb_state.zero_idx if n < K else lb_state.new_stride_idx[: n // K]\n"
        r"\g<ind>        elif bd is not None and bd.uniform:\n"
        r"\g<ind>            idx = lb_state.new_stride_idx[: n // K]\n"
        r"\g<ind>        else:\n"
        r"\g<ind>            idx = lb_state.new_idx[: lb_state.num_new]\n"
        r"\g<ind>        return self.backbone(input_ids, positions, inputs_embeds=inputs_embeds, lb_new_idx=idx)\n"
        r"\g<0>",
        label="dory.py:clm_forward",
    )
    return src
