# Native FLUX.3 Klein

Canonical import: `creative_comfy_graph.flux3`. The module uses the existing
`WorkflowGraph` primitives and returns ordinary ComfyUI API prompt dictionaries.
It performs no file reads, downloads, uploads, prompt rewriting, networking or
submission. Effective captions, managed input filenames and model filenames
are supplied by the consumer. Existing runtime admission/queue policies remain
with the server or client that submits the graph.

## Builders

```python
from creative_comfy_graph.flux3 import (
    DISTILLED_BF16_MODEL,
    flux3_text_to_image,
    flux3_multi_reference_edit,
)

graph = flux3_text_to_image(
    "A complete caption describing the scene, framing, subjects and lighting.",
    unet_name=DISTILLED_BF16_MODEL, seed=0, width=1024, height=1024,
)
edit = flux3_multi_reference_edit(
    ["subject.png", "wardrobe.png"],
    "The finished scene using the person in <ref_image_0> and clothing in <ref_image_1>.",
    seed=0,
)
```

Both functions accept keyword-only `unet_name`, `clip_name`, `vae_name`, `seed`,
`steps`, `cfg` and `filename_prefix`. The defaults are the distilled INT8
checkpoint, Qwen3-VL-4B INT8 text encoder, FLUX.2 VAE, seed 0, 16 steps and CFG 1.
The sampler is Euler with the simple scheduler and full denoise. Seed 0 is
preserved; no ambient seed is invented. UNET storage/compute dtype is left to
the native loader; changing precision means changing `unet_name` explicitly.

`flux3_text_to_image` additionally accepts `width`, `height` and `batch_size`.
Defaults are 1024 by 1024 and batch 1.

`flux3_multi_reference_edit` accepts ordered `image_filenames` and
`reference_megapixels` (default 1.0). `None` keeps each reference's resolution.
Output defaults to the first encoded reference's canvas. Supplying both
`width` and `height` overrides only the output canvas, keeping reference sizing
independent. Reference identifiers in the caption follow the input order.

The native reference node receives flat V3 API keys:

```json
{
  "resolution": "resize",
  "resolution.megapixels": 1.0,
  "images.image0": ["image_node", 0],
  "images.image1": ["second_image_node", 0]
}
```

The runtime reconstructs these as the dynamic resolution and image arguments.
Nested `resolution`/`images` dictionaries are not the wire format. Both positive
and negative conditioning pass through `ReferenceMultiLatent`; its third output
is the default empty target latent. Do not replace it with a Flux2 reference
chain in consumer code.

## Admission And Availability

Static graph admission follows captured native node bounds: integer seed
0..2^64-1, steps 1..10000, finite CFG 0..100, canvas dimensions 16..16384,
batch size 1..4096, resize target 0.01..16 megapixels, and 1..100 managed image
inputs. The node's 100 slots are a wire bound, not a quality certification:
the model card describes up to 10 references. Only a single reference was
qualified in this initial live test. Recommended distilled steps are 4..16;
the graph does not silently rewrite caller settings to that range.

The consumer must check live model files, `CLIPLoader` type `flux3`, the required
native nodes and its own memory/pixel/batch policy before submission. Graph
construction is not a readiness check. This module does not change existing
global queue admission, add another worker, or probe any server on import.

## Captions And Upsampling

`prompt` is the exact effective caption and is emitted unchanged. No upsampler
is loaded or called by these builders. Authoring/orchestration should retain
both the user request and the effective caption plus the chosen expansion mode.
For the precision qualification, detailed captions were supplied directly and
the optional upsampler was bypassed identically for both model variants.
Normal short-request prompting should follow the model's full-caption guidance
and expand before calling the builder. Official API auto-upsampling and this
local graph path are separate contracts.

## Qualified Runtime

The native graphs were qualified on Thor's RTX 3090 24 GiB using ComfyUI 0.41.1
(`45bf90d1c91eecd782643346dcfb73cb0017667f`), PyTorch 2.14.0+cu130,
Comfy Kitchen 0.2.37, Comfy Aimdo 0.5.6 and PyTorch attention. Distilled BF16 and
INT8 convrot transformers came from BFL's Comfy repository at
`09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51`; SHA-256 hashes were verified.
The text encoder was held at INT8 for both, so this isolates diffusion-model
precision rather than comparing two fully different precision stacks.

The initial test includes three text-to-image cases at 1024 by 1024 and one
reference edit at 896 by 1152 per precision, all batch 1, 16 steps and CFG 1.
It does not qualify base checkpoints, NVFP4, larger batches/resolutions or
multi-reference quality. No inference is performed by this package's tests.

The upstream templates use `TextGenerateV2`, which was absent in the tested
0.41.1 backend. These direct-caption graphs intentionally do not require that
node. Native FLUX.3 loading and `ReferenceMultiLatent` were present and tested.
Model licensing and gate access remain with the model repository; this MIT
graph package does not grant rights to model weights or outputs.
