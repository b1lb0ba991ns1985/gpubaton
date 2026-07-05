# gpubaton

Lazy-loaded, self-cleaning GPU pipelines for hardware shared between
multiple independent processes.

## The problem

You're running more than one GPU-hungry thing on a single consumer
card — an LLM through Ollama, a diffusion pipeline for images, another
for video. Each one needs to fully let go of VRAM when it's not
actively working, so something else can use the card. Two things make
this harder than it sounds:

1. **In-process cleanup doesn't reliably work.** `gc.collect()` +
   `torch.cuda.empty_cache()`, even with careful reference handling,
   often leaves VRAM elevated. This is a real, widely-hit problem — see
   [llama-cpp-python#1442](https://github.com/abetlen/llama-cpp-python/issues/1442)
   for one of many examples — and the common advice is "restart the
   inference server," treated as a manual troubleshooting step nobody's
   automated.

2. **Existing multi-model tools (LocalAI, Ollama, llama.cpp's router)
   all manage models *inside one serving process*.** None of them
   address several *independent, separately-developed* processes
   taking turns on one GPU — which is exactly what you have if you're
   running Ollama alongside your own custom pipelines.

## What this library does

- **Lazy-load, auto-release wrapper** (`ManagedPipeline`) — your model
  loads on first use and is released after every call, success or
  failure, using a real memory-release sequence (not just
  `empty_cache()` — see the docstring on `release_gpu_memory()` for
  why each step is there).
- **A genuinely automatic restart backstop** — if VRAM is still
  elevated after cleanup, a restart is scheduled on a plain background
  thread (a short delay, then `os.execv` for a fresh CUDA context —
  same PID, same systemd unit if you're running one). This needs zero
  wiring from you: no `BackgroundTasks`, no checking a flag, nothing.
  An earlier version of this library required callers to explicitly
  trigger the restart themselves (typically via a web framework's own
  background-task mechanism) — that turned out to be a real footgun in
  practice (see "A gotcha we hit and fixed" below), so the restart is
  now handled entirely inside the library instead.
- **A hard rejection for overlapping calls**, not a queue — if you call
  `.run()` while a previous call on the same instance is still
  executing, you get `GenerationInProgress` immediately. This is
  aimed at single-worker services where "wait for the previous one"
  is the right answer, not silent queueing that could surprise a
  caller with an unexpected delay.

## What this library deliberately does NOT do

**Cross-process coordination** (e.g. "tell my Ollama instance to
release VRAM before I start, then reload it when I'm done") isn't a
feature here — it's covered as a documented recipe in
[`examples/ollama_handoff_recipe.py`](examples/ollama_handoff_recipe.py)
instead. Every co-tenant process has its own eviction API (Ollama's
`keep_alive=0`, llama.cpp's per-model unload endpoint, a raw PyTorch
process you control yourself), so there's no honest way to make this
one-size-fits-all without either being wrong for most setups or so
abstract it stops being useful. Adapt the recipe to whatever you're
actually running alongside.

## Install

Not published to PyPI yet — install from source:

```bash
git clone <this-repo-url> gpubaton
pip install -e ./gpubaton
```

(or if you've unpacked a zip/tarball rather than cloning, just point
`pip install -e` at wherever you unpacked it)

If you're using this across multiple isolated venvs (e.g. several
independent services, each with their own environment), run the
`pip install -e` command inside each venv individually — an editable
install still needs to be registered per-environment, even though all
of them end up pointing at the exact same source files.

## Usage

```python
import torch
from diffusers import SomePipeline
from gpubaton import ManagedPipeline

class MyPipeline(ManagedPipeline):
    def _load(self):
        pipe = SomePipeline.from_pretrained("...", torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        return pipe

pipeline = MyPipeline()

# Loads on first call, releases after every call regardless of outcome.
# If cleanup leaves VRAM elevated, a restart happens automatically —
# nothing further to wire up.
image = pipeline.run(lambda pipe: pipe(prompt="a fox in an autumn forest").images[0])
```

Used inside a real service, it's exactly this simple — no background
task wiring needed:

```python
from fastapi import FastAPI, HTTPException
from gpubaton import GenerationInProgress

app = FastAPI()
pipeline = MyPipeline()

@app.post("/generate")
async def generate(prompt: str):
    try:
        image = pipeline.run(lambda pipe: pipe(prompt=prompt).images[0])
    except GenerationInProgress as exc:
        # A second request arrived while one was still running — this
        # library rejects it outright rather than queueing (see "What
        # this library does" above), so tell the caller to retry rather
        # than treat it as a generic failure.
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"image": image}
```

### A gotcha we hit and fixed, worth knowing about

An earlier version of this library required callers to explicitly
trigger the restart themselves — check a `needs_restart` flag and call
a `restart_if_needed()` method, typically scheduled as a FastAPI
`BackgroundTask`. In practice, this turned out to be a real footgun:
**FastAPI silently drops tasks scheduled via `background_tasks.add_task()`
if you `raise` an exception afterward** — a confirmed, documented FastAPI
behavior ([fastapi/fastapi#2604](https://github.com/fastapi/fastapi/issues/2604)),
and exactly the pattern error-handling code naturally falls into
(`add_task(...)` then `raise HTTPException(...)`). We hit this directly:
the restart looked correctly detected in our own logs, but silently
never actually fired, specifically on error paths — success paths were
unaffected, since a normal `return` doesn't hit this gotcha at all. Since
pushing a framework-specific trap onto every caller defeated the point
of this library, the restart is now handled entirely internally, on a
plain background thread with no dependency on any web framework at all.

## Examples

- [`examples/diffusers_image_pipeline.py`](examples/diffusers_image_pipeline.py) —
  a complete, runnable pipeline (Z-Image-Turbo, a real diffusers text-to-image
  model) adapted from an actual production service. Shows the full
  before/after: what `gpubaton` replaces roughly 40 lines of hand-rolled
  lazy-load/cleanup bookkeeping with.
- [`examples/ollama_handoff_recipe.py`](examples/ollama_handoff_recipe.py) —
  the cross-process coordination pattern this library deliberately
  doesn't try to generalize (see above). Two functions you adapt to
  whatever you're running alongside: one to evict another process's
  model and confirm it's actually gone before proceeding, one to warm
  it back up afterward as a background task.

## Configuring the restart backstop

```python
class MyPipeline(ManagedPipeline):
    restart_threshold_gb = 0.5  # more aggressive than the 1.0GB default
    restart_delay_seconds = 2.0  # give slower responses more time to finish sending
    # or:
    restart_threshold_gb = None  # disable entirely — cleanup only, no restart at all
```

## Running the tests

No GPU or `torch` install needed — the test suite covers the
load/release/lock/restart-scheduling bookkeeping using a fake pipeline,
not actual CUDA behavior (see "Honest limitations" for why the
threshold-check itself can only be meaningfully verified on real
hardware):

```bash
pip install -e ".[dev]"
pytest tests/
```

## Honest limitations

- The restart mechanism assumes you're running this inside a
  standalone worker/service process (ideally under a process
  supervisor like systemd with `Restart=on-failure`, so the re-exec is
  seamless). It is **not** safe to use inside a library imported into
  someone else's long-lived application process — `os.execv` replaces
  the entire running process.
- **The restart delay is a heuristic, not a guarantee.** `restart_delay_seconds`
  (default 1.0s) needs to be long enough for whatever response you're
  sending back to actually finish being sent before the process
  replaces itself — for a typical local HTTP response this is generous,
  but if your own response genuinely takes longer than that to send
  (a huge payload, a slow client connection), the restart could still
  cut it off. Raise the delay if that's a realistic concern for your
  setup. This is a real tradeoff versus the earlier caller-triggered
  design — that version had a theoretically tighter guarantee (restart
  only after you'd confirmed your own response was sent), but was
  fatally easy to wire incorrectly in practice, which is worse than a
  heuristic that actually works by default.
- This library has an opinion about *how* to release memory and *when*
  to give up and restart. It has no opinion about *what* you're
  running — bring your own model-loading code.
- Built out of real, hands-on VRAM debugging on a single consumer GPU
  (RTX 5060 Ti, 16GB) running Ollama + two diffusion pipelines
  side by side. The core logic is tested without needing a GPU (see
  `tests/`), but the actual VRAM-threshold behavior is only meaningfully
  verifiable on real hardware — this library doesn't pretend otherwise.

## License

MIT — see [`pyproject.toml`](pyproject.toml).