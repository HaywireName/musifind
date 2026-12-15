"""musifind_transcribe.parallel: order kept, torch thread count restored."""
import torch

from musifind_transcribe import parallel


def test_order_and_threads_restored(monkeypatch):
    before = torch.get_num_threads()
    out = parallel.map_segments(lambda part: [i * 10 for i in part], list(range(11)), 4)
    assert out == [i * 10 for i in range(11)]
    assert torch.get_num_threads() == before


def test_workers_setting(monkeypatch):
    monkeypatch.setenv("MUSIFIND_TRANSCRIBE_WORKERS", "auto")
    assert parallel.workers("cuda", 10) == 1
    assert 1 <= parallel.workers("cpu", 2) <= 2
    monkeypatch.setenv("MUSIFIND_TRANSCRIBE_WORKERS", "3")
    assert parallel.workers("cpu", 10) == 3
