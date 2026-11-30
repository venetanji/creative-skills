"""Native FLUX.3 Klein graphs; captions are supplied unchanged by the caller."""
from __future__ import annotations

import math

from .graph import WorkflowGraph

DISTILLED_INT8_MODEL = "flux3-image-klein-int8-convrot.safetensors"
DISTILLED_BF16_MODEL = "flux3-image-klein-bf16.safetensors"
TEXT_ENCODER = "qwen3vl_4b_int8_convrot.safetensors"
VAE = "flux2-vae.safetensors"


def _integer(name, value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")


def _number(name, value, minimum, maximum):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not minimum <= value <= maximum):
        raise ValueError(f"{name} must be finite and from {minimum} to {maximum}")


def _admit(prompt, steps, cfg, seed):
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string containing the effective scene caption")
    _integer("steps", steps, 1, 10000)
    _integer("seed", seed, 0, 2**64 - 1)
    _number("cfg", cfg, 0, 100)


def _canvas(width, height):
    _integer("width", width, 16, 16384)
    _integer("height", height, 16, 16384)


def _load_models(graph, unet_name, clip_name, vae_name):
    model = graph.node("UNETLoader", unet_name=unet_name, weight_dtype="default")
    clip = graph.node("CLIPLoader", clip_name=clip_name, type="flux3", device="default")
    vae = graph.node("VAELoader", vae_name=vae_name)
    return model, clip, vae


def _save(graph, model, positive, negative, latent, vae, steps, cfg, seed, filename_prefix):
    sampled = graph.node(
        "KSampler", model=model[0], positive=positive, negative=negative,
        latent_image=latent, seed=seed, steps=steps, cfg=cfg,
        sampler_name="euler", scheduler="simple", denoise=1.0,
    )
    decoded = graph.node("VAEDecode", samples=sampled[0], vae=vae[0])
    graph.node("SaveImage", images=decoded[0], filename_prefix=filename_prefix)
    return graph.to_dict()


def flux3_text_to_image(
    prompt, *, width=1024, height=1024, steps=16, cfg=1.0, seed=0,
    batch_size=1, filename_prefix="flux3_t2i", unet_name=DISTILLED_INT8_MODEL,
    clip_name=TEXT_ENCODER, vae_name=VAE,
):
    """Build a pure API graph. No prompt expansion, file access or submission."""
    _admit(prompt, steps, cfg, seed)
    _canvas(width, height)
    _integer("batch_size", batch_size, 1, 4096)
    graph = WorkflowGraph()
    model, clip, vae = _load_models(graph, unet_name, clip_name, vae_name)
    positive = graph.node("CLIPTextEncode", text=prompt, clip=clip[0])
    negative = graph.node("ConditioningZeroOut", conditioning=positive[0])
    latent = graph.node("EmptyFlux2LatentImage", width=width, height=height, batch_size=batch_size)
    return _save(graph, model, positive[0], negative[0], latent[0], vae,
                 steps, cfg, seed, filename_prefix)


def flux3_multi_reference_edit(
    image_filenames, prompt, *, reference_megapixels=1.0, width=None, height=None,
    steps=16, cfg=1.0, seed=0, filename_prefix="flux3_edit",
    unet_name=DISTILLED_INT8_MODEL, clip_name=TEXT_ENCODER, vae_name=VAE,
):
    """Condition on ordered managed images; output defaults to the first reference size.

    None reference_megapixels preserves reference resolutions. Explicit width and
    height override only the output canvas. Prompt expansion is the caller's job.
    """
    _admit(prompt, steps, cfg, seed)
    if isinstance(image_filenames, (str, bytes)):
        raise ValueError("image_filenames must be a sequence of managed image filenames")
    image_filenames = list(image_filenames)
    if not 1 <= len(image_filenames) <= 100:
        raise ValueError("provide 1 to 100 managed reference images")
    if any(not isinstance(name, str) or not name for name in image_filenames):
        raise ValueError("each reference filename must be a nonempty string")
    if reference_megapixels is not None:
        _number("reference_megapixels", reference_megapixels, 0.01, 16.0)
    if (width is None) != (height is None):
        raise ValueError("width and height must be supplied together")
    if width is not None:
        _canvas(width, height)

    graph = WorkflowGraph()
    model, clip, vae = _load_models(graph, unet_name, clip_name, vae_name)
    positive = graph.node("CLIPTextEncode", text=prompt, clip=clip[0])
    negative = graph.node("ConditioningZeroOut", conditioning=positive[0])
    inputs = {"positive": positive[0], "negative": negative[0], "vae": vae[0],
              "resolution": "keep resolution" if reference_megapixels is None else "resize"}
    if reference_megapixels is not None:
        inputs["resolution.megapixels"] = reference_megapixels
    for index, name in enumerate(image_filenames):
        image = graph.node("LoadImage", image=name)
        inputs[f"images.image{index}"] = image[0]
    references = graph.node("ReferenceMultiLatent", **inputs)
    latent = references[2]
    if width is not None:
        latent = graph.node("EmptyFlux2LatentImage", width=width, height=height, batch_size=1)[0]
    return _save(graph, model, references[0], references[1], latent, vae,
                 steps, cfg, seed, filename_prefix)
