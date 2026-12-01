# Native MOSS-Image Editing

Canonical import: `creative_comfy_graph.moss_image.moss_image_edit`.
This pure standard-library builder follows the official ComfyUI native edit
workflow. It does not load weights, read images, rewrite prompts, contact a
server or implement a queue. Use ComfyUI 0.43.0 or later and verify live nodes
and model filenames before submission.

## Model And Graph Contract

Defaults match the official edit template:

- SFT transformer: `moss_image_sft_int8_convrot.safetensors`.
- Text encoder: `qwen3.5_9b_w4a8_gptq.safetensors`, CLIP type `moss_image`.
- VAE: `flux2-vae_small.safetensors`.
- Edit LoRA: `moss_image_edit_lora_rank_64_bf16.safetensors`, strength 1.
- Skip-layer guidance: single layer 22 throughout the schedule.
- 30 steps, CFG 4, Euler sampler, normal scheduler, denoise 1.
- Both conditioning branches use `TextEncodeMOSSImageEdit`, the same ordered
  references, the VAE and `edit_format="Moss-Image-Edit"`.

These native single-file checkpoints are distinct from the older HF-directory
MOSS generation plugin. That plugin's SD3 shift, eight-step distillation and
generation-only serving route do not establish native edit support. Supplying
an image to a text-only endpoint is not a substitute for this workflow.

```python
from creative_comfy_graph.moss_image import moss_image_edit

graph = moss_image_edit(
    ["scene.png", "coat.png"],
    "Change only the coat in image 1 to the coat from image 2. "
    "Keep the person, face, pose, background and composition unchanged.",
    seed=0,
)
```

One to four managed input names are supported. The builder preserves their
order and emits native flat dotted ports (`images.image_0`, etc.), rather than
nested dictionaries. Inputs are images already staged/uploaded into the selected
ComfyUI input store; local upload belongs to the caller.

## Reference And Output Resolution

By default each reference is scaled to 1.0 megapixels on a 16-pixel grid, and
the first processed reference supplies the output canvas. Set
`reference_megapixels=None` to keep each reference's pixels. Reference sizing
does not implicitly change when an explicit output canvas is selected:

```python
graph = moss_image_edit(
    ["prepared-1920x1088.png"], "Change only the lighting to cold overcast daylight.",
    width=1920, height=1088, reference_megapixels=None, seed=0,
)
```

Explicit width and height must be supplied together and be multiples of 16
between 16 and 16384. A 1920x1088 native render may be cropped by four pixels
at top and bottom for a 1920x1080 delivery. Retain the native image and record
that crop; do not label a resized 1536-wide result native 1080p. Static graph
bounds are not a GPU-memory guarantee. Higher-resolution references also add
conditioning cost, so qualify a single image before a batch.

Other keyword controls: `negative_prompt`, `seed`, `steps`, `cfg`,
`image_strength`, `unet_name`, `clip_name`, `vae_name`, `edit_lora_name` and
`filename_prefix`. Seed 0 is preserved. BF16 diffusion is an explicit checkpoint
override, not an implicit whole-pipeline precision change.

## Existing CLI

```sh
python comfyui/scripts/comfy_graph.py dump moss-edit --image scene.png \
  --prompt "Change only the lighting. Keep the person and composition unchanged." \
  --width 1920 --height 1088 --keep-reference-resolution --seed 0

python comfyui/scripts/comfy_graph.py moss-edit --image ./scene.png --image ./coat.png \
  --prompt "Change only the coat in image 1 to the coat from image 2." \
  --output-dir outputs/moss-edit
```

`--input-json` follows the existing CLI contract; use `image: ["a.png", "b.png"]`
for several references. Repeated `--image` flags preserve every reference.
`dump moss-edit` does not read/upload images or contact a backend. Execution
validates the graph before using the existing strict uploader and submission
path. A failed or ambiguous upload stops before generation; no stale local
filename fallback or automatic POST retry is introduced.

## Reuse And Provenance

- Official guide: https://docs.comfy.org/tutorials/image/moss-image/moss-image
- Workflow template: Comfy-Org/workflow_templates at
  `5f227639698c32ee93bd94ff0f507cb9cba8bc1e`,
  `templates/image_moss_image_edit.json`.
- Native node contract: ComfyUI v0.43.0,
  `426f5eea52a7ece1dd599fff4cb6cd1f352ddd24`,
  `comfy_extras/nodes_moss_image.py` and `nodes_post_processing.py`.
- Weights: https://huggingface.co/Comfy-Org/MOSS-Image

This module uses the existing MIT WorkflowGraph and names public native node
interfaces; no upstream model implementation or weights are bundled. Model,
LoRA and runtime licenses and notices remain with their source repositories.
Tests verify graph/CLI contracts, not image fidelity. Live node availability,
weights, actual output dimensions and visual quality need separate qualification.
