"""
Tests for gpubaton's core logic. Deliberately avoid needing a real GPU
or torch installed — the load/release/lock bookkeeping is what's being
tested, not actual CUDA behavior (that part is inherently only
verifiable on real hardware, which is why today's actual VRAM numbers
came from hands-on testing on real hardware, not a test suite).
"""

import threading
import time
import pytest

from gpubaton import ManagedPipeline, GenerationInProgress


class FakePipeline(ManagedPipeline):
    """A pipeline whose "model" is just a counter, so we can verify
    load/release timing without any real GPU work."""
    restart_threshold_gb = None  # disable the restart backstop for these tests — no real torch/CUDA here

    def __init__(self):
        super().__init__()
        self.load_count = 0

    def _load(self):
        self.load_count += 1
        return f"loaded-model-{self.load_count}"


def test_lazy_loads_on_first_run():
    pipeline = FakePipeline()
    assert pipeline.load_count == 0
    pipeline.run(lambda pipe: pipe)
    assert pipeline.load_count == 1


def test_reloads_after_release():
    pipeline = FakePipeline()
    pipeline.run(lambda pipe: pipe)
    pipeline.run(lambda pipe: pipe)
    assert pipeline.load_count == 2  # released after each call, so second call reloads


def test_releases_pipe_reference_after_success():
    pipeline = FakePipeline()
    pipeline.run(lambda pipe: pipe)
    assert pipeline._pipe is None


def test_releases_pipe_reference_after_failure():
    pipeline = FakePipeline()
    with pytest.raises(ValueError):
        pipeline.run(lambda pipe: (_ for _ in ()).throw(ValueError("boom")))
    assert pipeline._pipe is None


def test_exception_propagates_to_caller():
    pipeline = FakePipeline()
    with pytest.raises(ValueError, match="boom"):
        pipeline.run(lambda pipe: (_ for _ in ()).throw(ValueError("boom")))


def test_result_passes_through():
    pipeline = FakePipeline()
    result = pipeline.run(lambda pipe: f"{pipe}-result")
    assert result == "loaded-model-1-result"


def test_concurrent_calls_reject_with_generation_in_progress():
    pipeline = FakePipeline()
    started = threading.Event()
    finish = threading.Event()

    def slow_call(pipe):
        started.set()
        finish.wait(timeout=2)
        return "done"

    thread = threading.Thread(target=lambda: pipeline.run(slow_call))
    thread.start()
    started.wait(timeout=2)

    with pytest.raises(GenerationInProgress):
        pipeline.run(lambda pipe: pipe)

    finish.set()
    thread.join(timeout=2)


def test_lock_released_after_call_completes():
    pipeline = FakePipeline()
    pipeline.run(lambda pipe: pipe)
    # A second call after the first genuinely finished should succeed,
    # not raise GenerationInProgress — confirms the lock is released in
    # the `finally` block, not left held.
    pipeline.run(lambda pipe: pipe)
    assert pipeline.load_count == 2
