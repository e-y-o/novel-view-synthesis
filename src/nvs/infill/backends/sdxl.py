"""SDXL inpainting backend (M4/T03). ``torch`` and ``diffusers`` are imported lazily inside ``load``/``run``.

Settings come from M0/T08 and T10: fp16, ``enable_model_cpu_offload()`` (so the depth model can stay resident),
20 steps, strength 0.9999, ``padding_mask_crop`` off (the planner crops), 92 % VRAM cap. User prompts are passed
verbatim; an empty prompt becomes the generic one.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable

import numpy as np

from nvs.infill import model as infill_model
from nvs.infill.backends.base import (
    InfillCancelled,
    InfillError,
    InfillOOM,
    InfillParams,
    LatentPreview,
    StepCallback,
    check_inputs,
)
from nvs.infill.preview import MATRIX

VRAM_FRACTION = 0.92


class SdxlBackend:
    name = "sdxl"

    def __init__(self, path: str | None = None, offload: bool = True):
        self._path = path
        self.offload = offload
        self._pipe = None
        self.revision = infill_model.MODEL_REVISION
        self.load_seconds: float | None = None

    def is_loaded(self) -> bool:
        return self._pipe is not None

    def load(self, progress: Callable[[str, float], None] | None = None) -> None:
        if self._pipe is not None:
            return
        import torch
        from diffusers import StableDiffusionXLInpaintPipeline

        src = self._path or str(infill_model.require_ready())
        t0 = time.perf_counter()
        if progress:
            progress("load_model", 0.0)
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            src, dtype=torch.float16, variant="fp16", use_safetensors=True
        )
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            if self.offload:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        pipe.vae.enable_tiling()  # measured: no time cost, 1536 drops from 15.0 to 11.8 GiB device peak
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        self.load_seconds = time.perf_counter() - t0
        if progress:
            progress("load_model", 1.0)

    def reclaim(self) -> None:
        """Give cached GPU memory back (a rung of the OOM ladder, also the pre-flight remedy)."""
        self._cleanup()

    def set_low_memory(self, on: bool) -> None:
        if self._pipe is None:
            return
        if on:
            self._pipe.enable_attention_slicing()
        else:
            self._pipe.disable_attention_slicing()

    def unload(self) -> None:
        import torch

        self._pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(
        self,
        crop_rgb: np.ndarray,
        crop_mask: np.ndarray,
        params: InfillParams,
        on_step: StepCallback | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        import torch
        from PIL import Image

        check_inputs(crop_rgb, crop_mask, params)
        if self._pipe is None:
            self.load()
        pipe = self._pipe
        s = params.crop_size
        gen = torch.Generator("cpu")
        if params.seed is not None:
            gen.manual_seed(params.seed)
        else:
            gen.seed()
        total = max(1, int(params.steps * params.strength))  # diffusers runs int(steps * strength) steps

        every = params.preview_every
        matrix = None

        def on_end(_pipe, step, _timestep, kwargs):
            nonlocal matrix
            if cancel is not None and cancel():
                raise InfillCancelled()
            if on_step:
                preview = None
                last = step + 1 >= total
                if every and ((step + 1) % every == 0 or last) and "latents" in kwargs:
                    lat = kwargs["latents"][0].detach().float()  # [4, h/8, w/8], scaled latents
                    if matrix is None or matrix.device != lat.device:
                        matrix = torch.tensor(MATRIX, dtype=torch.float32, device=lat.device)
                    rgb = lat.permute(1, 2, 0) @ matrix[:4] + matrix[4]
                    preview = LatentPreview(rgb.clamp(0, 255).round().byte().cpu().numpy())
                on_step(step + 1, total, preview)
            return kwargs

        oom = False
        try:
            out = pipe(
                prompt=params.effective_prompt,
                image=Image.fromarray(crop_rgb),
                mask_image=Image.fromarray(crop_mask),
                height=s,
                width=s,
                num_inference_steps=params.steps,
                strength=params.strength,
                guidance_scale=params.guidance,
                generator=gen,
                padding_mask_crop=None,
                output_type="np",
                callback_on_step_end=on_end,
                callback_on_step_end_tensor_inputs=["latents"],
            ).images[0]
        except torch.OutOfMemoryError:
            oom = True
        except InfillCancelled:
            self._cleanup()
            raise
        except Exception as e:
            self._cleanup()
            raise InfillError(f"{type(e).__name__}: {e}") from e
        if oom:  # outside the except block so the traceback does not keep tensors alive
            self._cleanup()
            raise InfillOOM("GPU out of memory while generating")
        return np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)

    def _cleanup(self) -> None:
        import torch

        if self._pipe is not None and hasattr(self._pipe, "maybe_free_model_hooks"):
            self._pipe.maybe_free_model_hooks()  # an interrupted run leaves the unet on the GPU in offload mode
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
