"""Native ComfyUI MOSS-Image edit graphs (0.43+), without I/O or model loading.

The graph follows Comfy-Org's image_moss_image_edit workflow. It does not use
the older HF-directory MOSS plugin or its SD3 timestep-shift wrapper.
"""
import math

from .graph import WorkflowGraph

SFT_INT8_MODEL = "moss_image_sft_int8_convrot.safetensors"
SFT_BF16_MODEL = "moss_image_sft_bf16.safetensors"
TEXT_ENCODER = "qwen3.5_9b_w4a8_gptq.safetensors"
VAE = "flux2-vae_small.safetensors"
EDIT_LORA = "moss_image_edit_lora_rank_64_bf16.safetensors"
EDIT_NEGATIVE = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"


def _integer(name, value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in {lower}..{upper}")


def _number(name, value, lower, upper):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be finite and in {lower}..{upper}")


def moss_image_edit(
    image_filenames, prompt, *, negative_prompt=EDIT_NEGATIVE,
    width=None, height=None, reference_megapixels=1.0,
    unet_name=SFT_INT8_MODEL, clip_name=TEXT_ENCODER, vae_name=VAE,
    edit_lora_name=EDIT_LORA, seed=0, steps=30, cfg=4.0,
    image_strength=1.0, filename_prefix="moss_image_edit",
):
    """Edit one to four ordered managed images with the native edit-LoRA layout.

    Reference scaling and output size are independent. By default the first
    processed reference supplies the canvas. None keeps each reference's pixels;
    paired width/height explicitly choose a 16-pixel-aligned output canvas.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonblank text")
    if not isinstance(negative_prompt, str):
        raise ValueError("negative_prompt must be text")
    if not isinstance(image_filenames, (list, tuple)) or not 1 <= len(image_filenames) <= 4:
        raise ValueError("provide one to four ordered managed reference images")
    if any(not isinstance(name, str) or not name.strip() for name in image_filenames):
        raise ValueError("reference filenames must be nonblank strings")
    if (width is None) != (height is None):
        raise ValueError("width and height must be supplied together")
    if width is not None:
        for name, value in (("width", width), ("height", height)):
            _integer(name, value, 16, 16384)
            if value % 16:
                raise ValueError(f"{name} must be a multiple of 16")
    if reference_megapixels is not None:
        _number("reference_megapixels", reference_megapixels, 0.01, 16.0)
    _integer("seed", seed, 0, 2**64 - 1)
    _integer("steps", steps, 1, 10000)
    _number("cfg", cfg, 0.0, 100.0)
    _number("image_strength", image_strength, 0.0, 100.0)

    graph = WorkflowGraph()
    model = graph.node("UNETLoader", unet_name=unet_name, weight_dtype="default")
    adapted = graph.node("LoraLoaderModelOnly", model=model[0], lora_name=edit_lora_name, strength_model=1.0)
    guided = graph.node("SkipLayerGuidanceDiTSimple", model=adapted[0], double_layers="", single_layers="22",
                        start_percent=0.0, end_percent=1.0)
    clip = graph.node("CLIPLoader", clip_name=clip_name, type="moss_image", device="default")
    vae = graph.node("VAELoader", vae_name=vae_name)
    references = {}
    first = None
    for index, name in enumerate(image_filenames):
        image = graph.node("LoadImage", image=name)
        if reference_megapixels is not None:
            image = graph.node("ImageScaleToTotalPixels", image=image[0], upscale_method="lanczos",
                               megapixels=reference_megapixels, resolution_steps=16)
        if first is None:
            first = image
        references[f"images.image_{index}"] = image[0]
    encoding = {"clip":clip[0], "vae":vae[0], "edit_format":"Moss-Image-Edit",
                "image_strength":image_strength, **references}
    positive = graph.node("TextEncodeMOSSImageEdit", prompt=prompt, **encoding)
    negative = graph.node("TextEncodeMOSSImageEdit", prompt=negative_prompt, **encoding)
    if width is None:
        size = graph.node("GetImageSize", image=first[0])
        width, height = size[0], size[1]
    latent = graph.node("EmptyFlux2LatentImage", width=width, height=height, batch_size=1)
    sampled = graph.node("KSampler", model=guided[0], positive=positive[0], negative=negative[0],
                         latent_image=latent[0], seed=seed, steps=steps, cfg=cfg,
                         sampler_name="euler", scheduler="normal", denoise=1.0)
    decoded = graph.node("VAEDecode", samples=sampled[0], vae=vae[0])
    graph.node("SaveImage", images=decoded[0], filename_prefix=filename_prefix)
    return graph.to_dict()
