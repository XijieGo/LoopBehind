"""Force a prompt tail or a saved continuation before sampling new tokens.

Replaying saved output tokens rebuilds the model's KV state after a request is
released for memory pressure. The client discards all forced replay tokens.
"""
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class ForceLastPromptToken(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        extra = params.extra_args or {}
        force_ids = extra.get('rw_force_ids')
        if force_ids is None:
            force_id = extra.get('rw_force_last_prompt_id')
            if force_id is None:
                return None
            force_ids = [force_id]
        force_ids = [int(token) for token in force_ids]
        if not force_ids:
            return None

        def force(output_ids, logits):
            index = len(output_ids)
            if index < len(force_ids):
                logits.fill_(-float('inf'))
                logits[force_ids[index]] = 0
            return logits
        return force
