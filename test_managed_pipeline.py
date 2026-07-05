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


def test_no_restart_scheduled_when_disabled(monkeypatch):
    # restart_threshold_gb = None (FakePipeline's default) should mean
    # no restart thread ever gets spawned, regardless of anything else.
    pipeline = FakePipeline()
    called = []
    monkeypatch.setattr("gpubaton.restart_process", lambda: called.append(True))
    pipeline.run(lambda pipe: pipe)
    time.sleep(0.1)  # let any (wrongly) spawned thread have a moment to run
    assert called == []


def test_run_itself_never_calls_restart_process_directly(monkeypatch):
    # The important safety property this design exists for: .run()
    # itself must never call restart_process() synchronously, mid-call
    # — only ever from the delayed background thread, after .run() has
    # already returned control to the caller.
    pipeline = FakePipeline()
    called = []
    monkeypatch.setattr("gpubaton.restart_process", lambda: called.append(True))
    pipeline.run(lambda pipe: pipe)
    assert called == []  # not yet — even if a restart thread was spawned, it hasn't slept through its delay yet


def test_delayed_restart_actually_fires_after_the_delay(monkeypatch):
    # Can't exercise the real threshold-check path here (needs actual
    # torch + CUDA — see README's honest-limitations section), but this
    # verifies the OTHER half: does _delayed_restart() actually call
    # restart_process() once its delay elapses? Answer must be yes, and
    # restart_process is mocked so this never risks a real os.execv().
    pipeline = FakePipeline()
    pipeline.restart_delay_seconds = 0.05  # keep the test fast
    called = []
    monkeypatch.setattr("gpubaton.restart_process", lambda: called.append(True))
    thread = threading.Thread(target=pipeline._delayed_restart)
    thread.start()
    thread.join(timeout=2)
    assert called == [True]