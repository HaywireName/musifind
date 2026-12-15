"""Run a transcription model's fixed-length segments in parallel worker threads.

The CPU transcription models (guitar CRNN with GRUs, ...) do not use several cores well
from a single call: measured on a 4-vCPU machine, the guitar model's forward pass over a
92 s song took 78 s with 1 torch thread, 30 s with 4 threads, but 21 s when its 19
ten-second segments were split across 4 worker threads with 1 torch thread each (1.4x
faster). Every segment is computed exactly as before (no batch-dependent layers in eval
mode), so the notes are unchanged.

MUSIFIND_TRANSCRIBE_WORKERS: auto (default) = one worker per CPU core (at most 8) on the
CPU and 1 on a GPU; or a number. 1 turns it off.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

_threads_lock = threading.Lock()


def workers(device: str = "cpu", n_items: int | None = None) -> int:
    v = os.environ.get("MUSIFIND_TRANSCRIBE_WORKERS", "auto").strip().lower() or "auto"
    if v == "auto":
        if device != "cpu":
            return 1
        import torch
        w = min(8, max(1, torch.get_num_threads()))
    else:
        if not v.isdigit() or not 1 <= int(v) <= 64:
            raise ValueError(f"MUSIFIND_TRANSCRIBE_WORKERS must be auto or a number from 1 to 64 (got {v!r})")
        w = int(v)
    if n_items is not None:
        w = min(w, max(1, n_items))
    return w


def map_segments(fn, items: list, n_workers: int) -> list:
    """fn(sub_list) -> list of results, one per item. Splits items into n_workers
    contiguous parts, runs them in threads with an equal share of the torch threads, and
    returns the results in the original order."""
    if n_workers <= 1 or len(items) <= 1:
        return fn(items)
    import torch
    size = -(-len(items) // n_workers)
    parts = [items[i: i + size] for i in range(0, len(items), size)]
    with _threads_lock:  # torch's thread count is process-wide: change it once, restore it after
        total = torch.get_num_threads()
        per = max(1, total // len(parts))

        def run(part):
            torch.set_num_threads(per)
            with torch.no_grad():
                return fn(part)

        torch.set_num_threads(per)
        try:
            with ThreadPoolExecutor(max_workers=len(parts), thread_name_prefix="musifind-tx") as ex:
                outs = list(ex.map(run, parts))
        finally:
            torch.set_num_threads(total)
    return [r for out in outs for r in out]
