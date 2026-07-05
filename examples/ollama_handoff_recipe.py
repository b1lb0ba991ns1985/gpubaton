"""
Recipe: coordinating GPU handoff with a separate, independently-running
process (e.g. Ollama) — NOT a gpubaton feature, because there isn't one
generic way to do this. Every co-tenant process has its own eviction
API (Ollama's keep_alive=0, llama.cpp's per-model /unload, a raw
PyTorch process you control yourself, etc.), so this stays as a pattern
to adapt rather than a class to inherit from.

This is the actual handshake built for VEGA earlier today, generalized
just enough to show the shape of it without VEGA-specific details.
"""

import time
import logging

logger = logging.getLogger("gpubaton.recipes.ollama_handoff")


def evict_ollama_and_confirm(
    ollama_client,
    known_models: list[str],
    max_wait_seconds: float = 10.0,
    poll_interval: float = 0.5,
) -> bool:
    """
    Force Ollama to release whatever models it currently has loaded,
    and actually wait until it's confirmed gone rather than trusting a
    single immediate check.

    Two real lessons baked into this specific shape, both hit firsthand
    building VEGA:

    1. Only send unload requests for models genuinely found loaded via
       ps() first — NOT the full list of known models unconditionally.
       Sending a generate() call to a model that ISN'T loaded forces
       Ollama to cold-load it from disk just to process that trivial
       request, before it can unload it again — which can easily take
       longer than your wait window, causing this function to report
       failure even though nothing was ever actually competing for
       VRAM in the first place.

    2. The HTTP call returning doesn't mean the model has actually left
       VRAM yet — the unload appears to happen slightly after Ollama
       responds, not synchronously with it. Poll with retries rather
       than trusting one immediate check.

    Returns True once ps() confirms nothing relevant is loaded (including
    immediately, if nothing was loaded to begin with). Returns False if
    max_wait_seconds passes without that being true — callers should
    treat False as "don't proceed", not a warning to log and ignore,
    since proceeding into a near-certain OOM is exactly the failure mode
    this function exists to prevent.
    """
    try:
        currently_loaded = [m.model for m in ollama_client.ps().models]
    except Exception as exc:
        logger.warning(f"couldn't check ps() before unloading — {exc}")
        currently_loaded = []

    if not currently_loaded:
        logger.info("nothing was loaded — nothing to do.")
        return True

    to_unload = [m for m in currently_loaded if m in known_models]
    for model in to_unload:
        try:
            ollama_client.generate(model=model, prompt="", keep_alive=0)
        except Exception as exc:
            logger.info(f"{model} — {exc}")

    deadline = time.time() + max_wait_seconds
    while time.time() < deadline:
        try:
            still_loaded = [m.model for m in ollama_client.ps().models]
        except Exception as exc:
            logger.warning(f"couldn't verify via ps() — {exc}")
            return False
        if not still_loaded:
            logger.info("confirmed — nothing resident.")
            return True
        time.sleep(poll_interval)

    logger.warning(
        f"{still_loaded} still showing as loaded after waiting "
        f"{max_wait_seconds}s — giving up rather than proceeding into "
        f"a near-certain OOM."
    )
    return False


def warm_model_in_background(ollama_client, model: str) -> None:
    """
    Reload a model back into VRAM. Meant to be called after your own
    GPU-heavy work finishes (success or failure — the GPU is free either
    way once your own request is done), so the *next* request against
    this model doesn't pay a cold-start load on top of whatever wait
    your own work already cost.

    Meant to be fired as a background task (e.g. FastAPI's
    BackgroundTasks) rather than awaited directly — the point is for
    this to happen after your own response has already gone back to
    your caller, not to make them wait through a second load.
    """
    try:
        ollama_client.generate(model=model, prompt="")
        logger.info(f"{model} reloaded.")
    except Exception as exc:
        logger.warning(f"failed to reload {model} — {exc}")


# --- Usage sketch, inside your own service's request handler ---
#
#   from gpubaton import ManagedPipeline
#   from gpubaton.recipes.ollama_handoff import (
#       evict_ollama_and_confirm, warm_model_in_background,
#   )
#
#   async def handle_request(req, background_tasks):
#       if not evict_ollama_and_confirm(ollama_client, KNOWN_MODELS):
#           raise HTTPException(503, "Couldn't free the GPU in time — try again.")
#       background_tasks.add_task(warm_model_in_background, ollama_client, PRIMARY_MODEL)
#       result = my_pipeline.run(lambda pipe: pipe(prompt=req.prompt))
#       return result
