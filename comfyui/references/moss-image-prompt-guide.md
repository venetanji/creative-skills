# Native MOSS Image-Input Editing

Use this route when the requested model is MOSS and an image is required.
The older HF MOSS generation plugin and an Easel generation-only model ID do
not provide the native image-edit contract. Keep actual model provenance;
do not silently substitute Flux2 or a text-only run.

Read the [canonical graph contract](../../comfy-graph/MOSS-IMAGE.md). Native
editing requires ComfyUI 0.43.0+, the MOSS SFT checkpoint, Qwen3.5 9B encoder,
small FLUX.2 VAE and the edit LoRA. Coordinate runtime/weight upgrades with the
serving owner, preserve the tested rollback and verify live required nodes.

## Author The Edit

State a concrete visible change, then what should remain. With several inputs,
name the ordered roles explicitly. Supply one to four actual references; the
positive and negative native encode nodes must receive the same images.

```text
Change only the bright sunny light in image 1 to a cold overcast North Sea
morning. Keep all four sailors, their faces, expressions, clothing, positions,
ship construction, camera viewpoint and composition unchanged. Wet oak catches
soft silver highlights; natural skin stays readable in the cool light.
```

```text
Change only the coat of the person in image 1 to the dark wool coat in image 2.
Keep the person's face, hair, hands, pose, background and framing unchanged.
```

The edit LoRA uses `edit_format=Moss-Image-Edit` in both conditioning branches.
Keep the official starting profile: 30 steps, CFG 4, Euler/normal and SLG layer 22.
Lower CFG or a different edit format can change identity, accessories and framing.
The automatic text-to-image prompt enhancer is a different workflow; an authored
edit caption is passed unchanged and should be recorded as such.

## Resolution And Comparison

Prepare the reference with the intended framing. Default reference scaling is
1.0 MP with a 16-pixel grid; `--keep-reference-resolution` preserves input pixels.
Output width/height are independent paired controls. To deliver 1080p, generate
1920x1088 and explicitly crop 4 pixels off top/bottom after saving the native PNG.
This is a crop, not an upscaled 1536-wide image. Check saved dimensions before
claiming resolution, and qualify one image before a full high-resolution batch.

For model comparisons, retain identical reference bytes and edit captions,
record each model's actual sampling profile, compare at a common display size,
and inspect native crops. Hold the encoder constant for diffusion-precision
trials, distinguish first-request latency from repeat runs, and change the seed
on warm timing repeats so ComfyUI cannot reuse an already-sampled latent.

## Run Through The Existing CLI

```sh
python comfy_graph.py dump moss-edit --image frame.png --seed 0 \
  --prompt "Change only the daylight to cold overcast light. Keep the frame unchanged." \
  --width 1920 --height 1088 --keep-reference-resolution
```

Remove `dump` only when the actual selected backend is qualified and the queue
is yours. Set `COMFY_URL_FLUX` to that image runtime for this command. Use JSON
`image: ["frame.png", "face.png"]` or repeated `--image`; execution uploads local
files once and stops before generation on failed/ambiguous upload. `dump` is
offline even when a reference name happens to be an existing local file.

Official source: https://docs.comfy.org/tutorials/image/moss-image/moss-image
