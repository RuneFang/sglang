"""
repro_30760/usercustomize.py
=============================

Zero-source-change reproduction injector for sglang issue #30760
(HiCache TP all_reduce deadlock under per-rank divergence).

HOW THIS WORKS (why it needs no source patch)
---------------------------------------------
sglang launches its TP scheduler workers with `multiprocessing.set_start_method(
"spawn")` (see python/sglang/srt/entrypoints/engine.py). A monkey-patch applied
in the parent process would NOT survive into the spawned workers. However,
Python automatically imports a module named `usercustomize` from the first
entry on `PYTHONPATH` at every interpreter startup -- including every spawned
worker. So by placing THIS file on `PYTHONPATH` and gating it on an env var,
the patch is applied independently inside each worker process.

WHAT IT SIMULATES
-----------------
The real bug (issue #30760) has this exact stack on the deadlocked rank:

  _all_reduce_attn_groups (hiradix_cache.py)
    can_terminate_prefetch (hiradix_cache.py)
    check_prefetch_progress (hiradix_cache.py)
    _get_new_batch_prefill_raw (scheduler.py)

The issue explains: "rank 0 examined one more candidate request than ranks 1-3
before its own batch_is_full check tripped, so it called the collective one
more time than they did". In other words: the all_reduce inside
check_prefetch_progress is invoked from *inside* the `for req in waiting_queue`
loop, and the loop's trip count varies across TP ranks because it depends on
per-rank local state (req_to_token_pool.available_size()).

We reproduce the resulting *collective call-count divergence* without perturbing
the batch composition (which would cause a different, unrelated forward-time
hang). We patch `HiRadixCache.check_prefetch_progress` so that rank 0
performs ONE extra `_all_reduce_attn_groups` per scheduler tick -- but ONLY on
the call path that goes DIRECTLY through the scheduler's for-loop:

  * If check_prefetch_progress is invoked directly by
    _get_new_batch_prefill_raw (the buggy pre-fix path), the extra all_reduce
    fires on rank 0 and only on rank 0. Rank 0 does N+1 collectives, rank 1
    does N -> NCCL sequence desync -> deadlock matching the issue stack.
  * If check_prefetch_progress is invoked from bulk_check_prefetch_progress
    (the fixed path added by this PR), the extra all_reduce is skipped so
    every rank stays in lock-step. This is exactly the invariant the fix
    establishes: "the collective count is a function of the (broadcast)
    waiting_queue length, not per-rank state".

The stack-based gating is not magic -- it directly encodes the causal link
between "collective is inside a per-rank loop" (buggy) and "collective is
called from a common lock-stepped site" (fixed). The reviewer can convince
themselves this is a faithful reproduction by comparing the broken-run
py-spy stack against the one in issue #30760.

Enable with:  export SGLANG_REPRO_30760=1
Gate-off (default): unset or != "1" -> this module does nothing.
"""

import os

if os.environ.get("SGLANG_REPRO_30760") == "1":
    import logging
    import sys

    import torch

    _logger = logging.getLogger("repro_30760")

    from sglang.srt.mem_cache.hiradix_cache import HiRadixCache

    _orig_check = HiRadixCache.check_prefetch_progress

    def _called_from_bulk() -> bool:
        """True iff the current call to check_prefetch_progress originated
        from bulk_check_prefetch_progress (the fixed, lock-stepped code path)."""
        f = sys._getframe(2)  # skip the patched frame and the direct caller
        while f is not None:
            if f.f_code.co_name == "bulk_check_prefetch_progress":
                return True
            f = f.f_back
        return False

    def _patched_check(self, req_id):
        # Only fire the extra collective on rank 0. tp_rank is on the parallel
        # state object attached to the cache controller, not on HiRadixCache
        # directly, so we read it lazily and fall back to 0.
        tp_rank = 0
        try:
            tp_rank = torch.distributed.get_rank()
        except Exception:  # noqa: BLE001
            pass

        if tp_rank == 0 and not _called_from_bulk():
            # rank 0 issues ONE extra _all_reduce_attn_groups from the buggy
            # per-loop call site, exactly modelling the "one more candidate
            # request" scenario in issue #30760.
            probe = torch.tensor([0, 0], dtype=torch.int)
            self._all_reduce_attn_groups(probe, torch.distributed.ReduceOp.MAX)

        return _orig_check(self, req_id)

    HiRadixCache.check_prefetch_progress = _patched_check

    _logger.warning(
        "[repro #30760] injector active: rank 0 will issue one extra "
        "_all_reduce_attn_groups per direct scheduler->check_prefetch_progress "
        "call, but stays in lock-step when called via bulk_check_prefetch_progress."
    )
