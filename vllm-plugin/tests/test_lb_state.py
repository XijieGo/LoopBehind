"""Stress tests for CompactLoopBehindBookkeeper across K in {2, 3, 4}."""
from __future__ import annotations

import unittest

import numpy as np

from loop_behind.overlay.lb_state import CompactLoopBehindBookkeeper


class TestCompactLoopBehindBookkeeper(unittest.TestCase):
    def _run_simulation(self, width_k: int, chunk_size: int) -> None:
        rng = np.random.default_rng(100 * width_k + chunk_size)
        max_tokens = 256
        bk = CompactLoopBehindBookkeeper(
            max_num_tokens=max_tokens,
            width_k=width_k,
            max_num_reqs=8,
            prefill_chunk_k=chunk_size,
        )

        entry2 = np.full((2 * bk.cap + 1, 3), -999, dtype=np.int64)
        src_buf = np.empty(max_tokens, dtype=np.int64)
        dst_buf = np.empty(max_tokens, dtype=np.int64)

        reqs: dict[str, dict] = {}
        next_req_num = 1
        finished_queue: list[str] = []

        for step in range(90):
            if len(reqs) < 6 and (step < 50 or len(reqs) == 0):
                rnum = next_req_num
                next_req_num += 1
                rid = f"req_{rnum}"
                plen = int(rng.integers(5, 22))
                reqs[rid] = {
                    "num": rnum,
                    "prompt_len": plen,
                    "computed": 0,
                    "stages": (0,) * (width_k - 1),
                    "decode_budget": int(rng.integers(6, 15)),
                }

            all_rids = list(reqs.keys())
            rng.shuffle(all_rids)
            keep = max(1, int(rng.integers(1, len(all_rids) + 1)))
            sched_rids = all_rids[:keep]

            num_sched = []
            stages_by_req = {}
            for rid in sched_rids:
                st = reqs[rid]["stages"]
                pend = sum(st)
                rem_prompt = reqs[rid]["prompt_len"] - (reqs[rid]["computed"] + pend)
                new_cnt = min(chunk_size, rem_prompt) if rem_prompt > 0 else 1
                num_sched.append(pend + new_cnt)
                stages_by_req[rid] = st

            num_sched_np = np.asarray(num_sched, dtype=np.int64)
            cu = np.cumsum(num_sched_np)
            total = int(cu[-1])
            req_indices = np.repeat(np.arange(len(sched_rids), dtype=np.int64), num_sched_np)
            starts = cu - num_sched_np
            qpos = np.arange(total, dtype=np.int64) - np.repeat(starts, num_sched_np)

            hi, carries = bk.step(
                req_ids=sched_rids,
                stages_by_req=stages_by_req,
                num_sched=num_sched_np,
                cu_num_tokens=cu,
                req_indices=req_indices,
                query_pos=qpos,
                finished_req_ids=finished_queue,
                src_out=src_buf,
                dst_out=dst_buf,
            )
            finished_queue = []

            for s_start, d_start, cnt in carries:
                entry2[d_start : d_start + cnt] = entry2[s_start : s_start + cnt]

            new_rows_payload = np.full((total, 3), -777, dtype=np.int64)
            for i, rid in enumerate(sched_rids):
                r = reqs[rid]
                st = r["stages"]
                pend = sum(st)
                row_offset = int(starts[i])
                pos_cursor = r["computed"]
                stage_passes: list[int] = []
                for idx_s, cnt_s in enumerate(st):
                    stage_passes.extend([width_k - idx_s] * cnt_s)
                new_cnt = int(num_sched_np[i]) - pend
                stage_passes.extend([1] * new_cnt)

                for local_j, pass_num in enumerate(stage_passes):
                    row = row_offset + local_j
                    pos = pos_cursor + local_j
                    if pass_num > 1:
                        got = tuple(entry2[src_buf[row]].tolist())
                        self.assertEqual(got, (r["num"], pos, pass_num - 1))
                    else:
                        self.assertEqual(int(src_buf[row]), bk.sink)

                    if pass_num < width_k:
                        self.assertNotEqual(int(dst_buf[row]), bk.sink)
                        new_rows_payload[row] = (r["num"], pos, pass_num)
                    else:
                        self.assertEqual(int(dst_buf[row]), bk.sink)

                r["computed"] += st[0]
                r["stages"] = st[1:] + (new_cnt,)
                if r["computed"] + sum(r["stages"]) >= r["prompt_len"]:
                    r["decode_budget"] -= 1

            entry2[dst_buf[:total]] = new_rows_payload
            self.assertTrue(bool(np.all(src_buf[total:hi] == bk.sink)))
            self.assertTrue(bool(np.all(dst_buf[total:hi] == bk.sink)))

            for rid in list(reqs.keys()):
                if reqs[rid]["decode_budget"] <= 0:
                    del reqs[rid]
                    finished_queue.append(rid)

    def test_all_widths_and_chunk_sizes(self) -> None:
        for width_k in (2, 3, 4):
            for chunk_size in (1, 3, 7):
                with self.subTest(width_k=width_k, chunk_size=chunk_size):
                    self._run_simulation(width_k, chunk_size)


if __name__ == "__main__":
    unittest.main()
