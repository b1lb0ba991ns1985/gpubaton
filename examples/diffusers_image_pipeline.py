"""
Example: adapting a real diffusers pipeline (Z-Image-Turbo) to gpubaton.

This is the actual pipeline built for VEGA earlier today, rewritten to
use gpubaton instead of hand-rolled lazy-load/cleanup logic — showing
what today's ~40 lines of load/release bookkeeping collapses to.
"""

import torch
from diffusers import ZImagePipeline

from gpubaton import ManagedPipeline

REPO_ID = "dimitribarbot/Z-Image-Turbo-BF16"


class ZImageTurboPipeline(ManagedPipeline):
    # Confirmed firsthand: model-level offload alone left the transformer
    # using ~12GB on a 16GB card with nothing else competing for VRAM.
    # enable_sequential_cpu_offload() trades speed for headroom instead.
    def _load(self):
        pipe = ZImagePipeline.from_pretrained(
            REPO_ID,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
        )
        pipe.enable_sequential_cpu_offload()
        return pipe


if __name__ == "__main__":
    pipeline = ZImageTurboPipeline()

    image = pipeline.run(lambda pipe: pipe(
        prompt="a fox sitting in an autumn forest, photorealistic",
        negative_prompt="",
        width=1024,
        height=1024,
        num_inference_steps=9,
        guidance_scale=0.0,
    ).images[0])

    image.save("example_output.png")
    print("Saved example_output.png")

    # Calling .run() again here would show the pipeline reloading from
    # scratch — it was released (and VRAM freed) at the end of the call
    # above, exactly as it would be between two separate HTTP requests
    # in a real service.
