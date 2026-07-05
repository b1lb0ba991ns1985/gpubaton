"""
gpubaton — lazy-loaded, self-cleaning GPU pipelines for shared hardware.

Built out of a real problem: running multiple independent GPU-hungry
services (an LLM via Ollama, a video diffusion pipeline, an image
diffusion pipeline) on a single consumer GPU, where each needs to fully
let go of VRAM when it's not actively working so something else can use
the card.

The core insight this library packages: in-process cleanup
(gc.collect + torch.cuda.empty_cache, even with careful reference
handling) does NOT reliably return VRAM to zero. This is a documented,
widely-hit problem (see e.g. llama-cpp-python issue #1442, and general
advice that "restarting the inference server is the most reliable fix"
for VRAM that won't release after repeated load/unload cycles). What's
missing from existing tools is doing that restart *automatically*,
*only when actually needed* (checked via a VRAM threshold), rather than
as a manual troubleshooting step a human has to notice and perform.

Deliberately NOT included: cross-process coordination (e.g. "tell my
Ollama instance to unload before I start"). That's inherently
adapter-shaped — every co-tenant process has a different eviction API —
so it's covered as a documented pattern in examples/, not forced into
a one-size-fits-all abstraction here.
"""

from __future__ import annotations

import abc
import gc
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger("gpubaton")


def release_gpu_memory() -> None:
    """
    Best-effort GPU + CPU memory release. Call after every inference —
    success or failure. This does NOT guarantee full release; see
    ManagedPipeline's restart_threshold_gb for a guaranteed backstop
    when this alone isn't enough (which, per the problem this library
    exists to solve, is genuinely common).

    Sequence, and why each step is here:
      - gc.collect(): drops Python-level references that pure
        refcounting might not have caught (e.g. reference cycles).
      - torch.cuda.synchronize(): CUDA operations are asynchronous
        relative to the Python thread — empty_cache() only reclaims
        what CUDA itself already considers free, so if the GPU hasn't
        caught up yet from whatever was happening just before this
        call, emptying the cache too early reclaims nothing.
      - torch.cuda.empty_cache(): returns PyTorch's cached-but-unused
        GPU memory to the driver.
      - malloc_trim(0) via ctypes: torch.cuda.empty_cache() only
        touches GPU memory — it does nothing for CPU-side memory, and
        Python/glibc's allocator often doesn't hand freed memory back
        to the OS even after every Python reference is dropped. This
        explicitly asks glibc to release those freed arenas.
    """
    try:
        import torch
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except ImportError:
        pass  # torch not installed — nothing GPU-side to release

    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass  # non-Linux, no glibc, or some other environment quirk — skip


def restart_process() -> None:
    """
    Re-exec this process in place — same PID, same argv, but a
    genuinely fresh Python interpreter and CUDA context. No amount of
    in-process cleanup can outdo this for certainty, at the cost of
    paying the model's load time again on the next call.

    Only call this from a standalone worker/service process (e.g. one
    running under systemd with Restart=on-failure, or supervisor, or
    just a long-lived script) — never from inside a library used within
    someone else's application process, since this replaces the entire
    running process.
    """
    logger.warning("gpubaton: restarting process for a clean CUDA context...")
    os.execv(sys.executable, [sys.executable] + sys.argv)


class GenerationInProgress(RuntimeError):
    """Raised when .run() is called while a previous call on the same
    pipeline instance is still executing. Two overlapping calls could
    race on VRAM even for a fast model — this is a hard rejection, not
    a queue, by design: this library is aimed at single-worker services
    where "wait for the previous one to finish" is the correct answer,
    not silent queueing that could surprise a caller with an unexpected
    delay."""
    pass


class ManagedPipeline(abc.ABC):
    """
    Base class for a lazily-loaded, auto-released GPU pipeline.

    Subclass and implement `_load()` to return your loaded model or
    pipeline object however you construct it — this library doesn't
    care what's inside (diffusers, transformers, a raw PyTorch module,
    anything). Call `.run(fn)` to execute inference: the pipeline loads
    on first use, and is released after every call — success, failure,
    or anything else — using release_gpu_memory() above, backstopped by
    a genuinely automatic self-restart if that cleanup wasn't enough.

    Example:

        class MyImagePipeline(ManagedPipeline):
            def _load(self):
                from diffusers import SomePipeline
                pipe = SomePipeline.from_pretrained("...", torch_dtype=...)
                pipe.enable_model_cpu_offload()
                return pipe

        pipeline = MyImagePipeline()
        image = pipeline.run(lambda pipe: pipe(prompt="...").images[0])

    That's it — no further wiring needed. If cleanup leaves VRAM above
    restart_threshold_gb, the process restarts itself on a short delay,
    on a plain background thread with no dependency on any web
    framework's own background-task machinery. This is deliberate: an
    earlier version of this library required callers to explicitly call
    a `restart_if_needed()` method themselves (typically as a FastAPI
    BackgroundTask), and that turned out to be a real footgun — FastAPI
    silently drops tasks scheduled via `background_tasks.add_task()` if
    you `raise` an exception afterward (a confirmed, documented FastAPI
    behavior, see fastapi/fastapi#2604), which is exactly the pattern
    error-handling code naturally falls into. Pushing a framework-
    specific gotcha onto every caller directly undermined the point of
    this library, so the restart is now handled entirely internally.

    Attributes:
        restart_threshold_gb: if GPU memory still allocated after
            cleanup exceeds this, a restart is scheduled (see below).
            Set to None to disable this check entirely (cleanup-only,
            no restart at all). Default 1.0.
        restart_delay_seconds: how long the background thread waits
            before restarting. Needs to be long enough for whatever
            response your own code is sending (e.g. an in-flight HTTP
            response) to actually finish being sent before the process
            replaces itself — a restart mid-send would cut that
            response off. 1.0s is generous for a typical local HTTP
            response; raise it if you have reason to think yours might
            take longer. Default 1.0.
    """

    restart_threshold_gb: Optional[float] = 1.0
    restart_delay_seconds: float = 1.0

    def __init__(self) -> None:
        self._pipe: Any = None
        self._lock = threading.Lock()

    @abc.abstractmethod
    def _load(self) -> Any:
        """Load and return the model/pipeline object. Called once, the
        first time .run() is invoked after the pipeline was last
        released (whether that release was from a prior successful
        call, a prior failure, or process startup)."""
        raise NotImplementedError

    def _ensure_loaded(self) -> None:
        if self._pipe is None:
            logger.info("gpubaton: loading pipeline...")
            self._pipe = self._load()

    def run(self, fn: Callable[[Any], Any]) -> Any:
        """
        Run one inference call against the managed pipeline.

        fn: called with the loaded pipeline object as its only
            argument, e.g. `lambda pipe: pipe(prompt=prompt).images[0]`

        Raises GenerationInProgress if another .run() call on this same
        instance is still executing. Re-raises whatever fn() itself
        raises, after releasing GPU memory regardless of outcome.

        If cleanup leaves VRAM above restart_threshold_gb, a process
        restart is automatically scheduled on a background thread — see
        the class docstring for why this needs no wiring from you.
        """
        if not self._lock.acquire(blocking=False):
            raise GenerationInProgress(
                "A generation is already in progress on this pipeline — "
                "wait for it to finish before starting another."
            )
        try:
            self._ensure_loaded()
            try:
                result = fn(self._pipe)
            except Exception:
                self._release_and_check()
                raise
            self._release_and_check()
            return result
        finally:
            self._lock.release()

    def _release_and_check(self) -> None:
        self._pipe = None
        release_gpu_memory()
        if self.restart_threshold_gb is None:
            return
        try:
            import torch
            allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        except ImportError:
            return
        if allocated_gb > self.restart_threshold_gb:
            logger.warning(
                f"gpubaton: {allocated_gb:.2f}GB still allocated after cleanup "
                f"(threshold {self.restart_threshold_gb}GB) — restarting in "
                f"{self.restart_delay_seconds}s."
            )
            threading.Thread(target=self._delayed_restart, daemon=True).start()

    def _delayed_restart(self) -> None:
        # Plain OS thread + time.sleep, deliberately NOT any web
        # framework's background-task mechanism — this is what makes it
        # work identically regardless of what's calling this library.
        # The delay exists so whatever response you're sending back to
        # your own caller (e.g. an in-flight HTTP response) has time to
        # actually finish being sent before this replaces the process.
        time.sleep(self.restart_delay_seconds)
        restart_process()
