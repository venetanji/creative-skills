# Image-to-3D, materials and scene geometry

Source review: 2026-12-27. This is a workflow-selection and local qualification
guide, not a claim that the models are installed on the current server. No
new `comfy_graph.py` command, Easel integration, or GPU result is supplied by
this guide. Recheck upstream templates and licenses before deployment.

## Choose by desired artifact

| Task | First candidate | Execution / output |
| --- | --- | --- |
| Single prop, stylized creature, vehicle, furniture | [Pixal3D](https://docs.comfy.org/tutorials/3d/pixal3d), compare [TRELLIS.2](https://docs.comfy.org/tutorials/3d/trellis2) | Native local ComfyUI; textured mesh |
| Same object, multiple known views | [Pixal3D multi-view](https://github.com/TencentARC/Pixal3D) | Native template using turnaround sheet; upstream CLI also supports posed views |
| Fine relief on an existing coarse mesh | [Direct3D-V3](https://docs.comfy.org/tutorials/3d/direct3d-v3) | Native local refinement; untextured mesh |
| Repaint a UV-unwrapped asset from a reference | [UltraTex](https://docs.comfy.org/tutorials/3d/ultratex) | Native local, UV bake; noncommercial weights |
| Derive surface maps from a texture swatch | [Comfy Tatami](https://docs.comfy.org/tutorials/3d/comfy-tatami) | Native local, five separate image maps |
| Photographed room, street or building | [Depth Anything 3](https://docs.comfy.org/tutorials/utility/depth-anything-3), calibrated multi-view reconstruction | Native depth/pose nodes; point cloud/depth and further reconstruction, not ready-made asset |
| Invent a whole room or street | [Scene and world routes](#room-building-and-street-geometry) | Different contracts: assembled meshes, scene splats or generated views |

A mesh represents surfaces, a point cloud samples geometry, and a Gaussian
splat represents view-dependent appearance. Do not equate any of these with
collision, semantic objects, rigging, surveyed measurements or a game-ready
level. A single view cannot reveal hidden geometry; generated complements are
hypotheses, not recovered facts.

## Native object pipeline: Pixal3D and TRELLIS.2

The [Comfy integration announcement](https://blog.comfy.org/p/trellis2-and-pixal3d-are-now-native)
introduced native support from 0.34.0 and replaces the original proprietary
rasterization dependencies with native implementations. Use a supported current
build and the matching template pack, not a forced downgrade or blind install
of an older custom wrapper. Check the actual server before upgrading it.

1. Prepare one uncluttered full-object reference, sufficiently in focus, without
   cropped feet, thin details or transparent edges lost to masking. Use a
   consistent camera and material treatment across views; inspect the mask.
2. Open **Pixal3D & TRELLIS.2: Image to Model** in the template library (or
   download the workflow from the official docs). The switch named
   `Boolean (Switch to Trellis2)` is false for Pixal3D and true for TRELLIS.2.
   Keep the same input, target resolution, face budget and bake size for
   comparisons; review the template's actual seed and sampler fields first.
3. Start with a low-resolution preview and modest face budget supported by
   the graph. The stages first establish structure, then shape and materials;
   camera/FOV estimation is specific to Pixal3D. Native mesh tools simplify,
   unwrap and bake the surface. Keep a high-detail source if the engine asset
   needs further LODs.
4. Save the actual GLB and inspect it in the 3D viewer, including the back,
   top and underside. The templates document `ComfyUI/output/3d/ComfyUI/`.
   Use the Advanced Save 3D node or viewer export as provided; do not infer
   completion just from a preview.
5. For occluded or asymmetric detail, use **Pixal3D: Multi Views to 3D**
   with one consistent turnaround sheet and its distinct multiview checkpoint.
   Real calibrated photos are stronger evidence than invented opposite views.
   The upstream CLI uses a different, posed-image contract; do not feed a
   contact sheet to it as if it were one normal photograph.

Required model names for the documented single-view template; source links and
download targets are maintained in the official [Pixal3D guide](https://docs.comfy.org/tutorials/3d/pixal3d).
Both diffusion files are referenced by the shared switch graph.

| Directory under models/ | Filename |
| --- | --- |
| diffusion_models | pixal3d_int8_convrot.safetensors |
| diffusion_models | trellis_2_int8_convrot.safetensors |
| diffusion_models (multiview template only) | pixal3d_multiview_int8_convrot.safetensors |
| vae | trellis_2_shape_vae_bf16.safetensors |
| vae | trellis_2_texture_vae_bf16.safetensors |
| clip_vision | dino_v3_L_naf_fp32.safetensors |
| geometry_estimation (single-view Pixal3D) | moge_2_vitl_normal_fp16.safetensors |
| background_removal | birefnet.safetensors |

[Microsoft's original TRELLIS.2](https://github.com/microsoft/TRELLIS.2) lists
24 GB NVIDIA VRAM for its standalone implementation. That is not a measured
minimum for the quantized native Comfy workflow. Start small, record peak
allocated/reserved VRAM, wall time and failures on the actual device before
choosing a production resolution (the templates support up to a 1536-grid
shape cascade). Disk checkpoint size is not VRAM or final mesh size.

The original Pixal3D and TRELLIS.2 projects are MIT; the Comfy implementation
removes the original NVIDIA research-only rendering dependencies. Check the
exact downloaded checkpoints plus independent encoders, preprocessors and input
assets rather than assuming every third-party wrapper or model is cleared.

## Refinement and materials are separate stages

- **Direct3D-V3: Mesh Refinement** (ComfyUI 0.49.0+): load the coarse mesh
  and at least a camera-aligned front image. The upstream [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3)
  release also supports its own inference pipeline; the Comfy template is
  specifically a refinement graph. Match Y-up, +Z-facing orientation as
  required by the template. Clay or normal-map views can guide real relief;
  color alone is not reliable geometric detail. Select the lower stage for
  preview and escalate after checking the shape. This graph outputs geometry
  without textures; preserve the original mesh and re-unwrap/bake as needed.
  MIT checkpoints; check DINOv3 and BiRefNet v2 terms separately.
- **UltraTex: Texture a 3D Model** (0.46.0+, template pack 0.11.115+):
  supply a mesh with existing UVs and a matching look reference. It renders
  multiple normal views, generates albedo and metallic/roughness, then bakes
  onto that UV layout. It does not repair the geometry or create UVs.
  The documented FLUX.2 Klein *base 9B* weights have noncommercial terms;
  use only within those terms or obtain separate rights. Do not substitute
  the existing distilled Flux image-edit profile.
- **Comfy Tatami: Image to Material** (0.49.0+): use a roughly square flat,
  evenly lit material close-up (1024–2048 px). The Qwen-Image-Edit-2509 LoRAs
  generate basecolor, normal, roughness, height and ambient occlusion as
  separate PNGs. There is no metallic map; derive a justified material value
  separately. Turn off tiling for nonrepeating images. Tatami and its documented
  image-edit checkpoint are Apache 2.0; the separate text-to-material template
  uses additional MiniMax models with different terms. Do not use Tatami to
  reconstruct a whole building or directly infer maps for an arbitrary UV atlas.
  Reapply the material on the unchanged geometry and verify UV seams, scale
  and appearance under multiple lights.

For existing real-world geometry, prefer material variants over regeneration
where the footprint, openings and surfaces are meant to stay unchanged.
Recover or author changed architectural geometry separately. Preserve the
original mesh, transforms and UVs; if processing an atlas, isolate individual
surface patches, reconstruct the atlas in the same UV positions, and check
seams/masks. Do not replace missing real measurements with plausible imagery.

## Room, building and street geometry

Choose between observed scene reconstruction and intentionally invented
completion. The former needs coverage, pose/scale evidence and validation;
the latter can use a world model, but must be labeled generated when presented
as a real place.

| Model or approach | What it produces | Availability / constraints |
| --- | --- | --- |
| [Depth Anything 3](https://github.com/bytedance-seed/depth-anything-3) | Geometry evidence (depth, camera calibration, 3D reconstruction from multiple views) | Native ComfyUI depth templates; use upstream reconstruction path or qualify the actual graph for point-cloud export. Verify checkpoint terms. |
| [InSpace](https://github.com/naver/inspace) (ECCV 2026) | 360-degree panorama to room envelope and individual furnished meshes, textured separately | Standalone research code/weights; original runtime restricted to noncommercial research/evaluation. No native Comfy node verified. |
| [HY-World 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0) | WorldMirror reconstruction from photos/video, and panorama-driven WorldStereo generation of persistent 3D scenes | Standalone released code/weights, generation is heavier than feed-forward reconstruction; [license](https://github.com/Tencent-Hunyuan/HY-World-2.0/blob/main/License.txt) excludes EU, UK and South Korea for use and outputs. Do not use outside licensed territory. |
| [Atlas / World Labs](https://worldlabs.ai/atlas) | Hosted scene generation/reconstruction, spatial controls and splat-to-mesh conversion | Service/API with its own pricing and data rights; no native local model verified; Marble ends Jan 8 2027 per [migration notice](https://docs.worldlabs.ai/discontinuation). |
| [Martel / World Labs](https://worldlabs.ai/blog/martel) (Dec 21 research) | Map- or image-conditioned persistent scene geometry, with splats or relightable PBR meshes; city/room examples | Research announcement, not a confirmed available local checkpoint or production API. Track release rather than implying integration. |
| Known survey, GIS, photogrammetry or authored geometry | Metric room shell, road graph, existing building footprints, editable infrastructure | Preferred for actual geography; check source license, coordinate system, completeness and street-level fidelity. |

**Practical scene workflow:** obtain a room plan or measured wall/door
dimensions, or georeferenced map/building geometry for streets. For real
capture, take overlapping views, include visible corners and ground contact,
avoid moving people/vehicles and extreme reflective surfaces if possible, and
retain calibration and a known scale measurement. Use DA3 to get depth/pose
evidence; fuse into registered geometry in a qualified reconstruction tool
(e.g. calibrated camera rays plus depth fusion, or a photogrammetry pipeline).
Check one withheld view and dimensions before fill-in. Build or retain the
room shell/street network explicitly, then generate separate missing props
using object-to-3D, fit them against the evidence, and texture the scene.

For a **fictional** room, author a floor plan/blockout with explicit openings
and heights (or test the InSpace panorama route within its license).
For a fictional street, define road width, sidewalk, intersections and building
footprints first; populate separate façade/prop assets, use a world model for
visual exploration if available and authorized, then compare its geometry to
that blockout. Do not use a fused decorative splat as the authoritative
collision mesh or navigation graph. Relighting and 3D object editing favor
mesh + materials. Splats can complement that geometry for view fidelity.

For registered urban tiles, retain coordinate reference system, tile transform
and source geometry provenance. Test one actual tile for material/geometry
changes, seam continuity and engine import before choosing streaming/cache
budgets. This is a measurement step, not a claim the project must shrink to
one tile. Keep collision boundaries, road connectivity and placement of
editable props separate from visual layers. Use a fixed-camera before/after
render and a walk/drive route across tile boundaries.

DA3's official templates are **Depth Anything 3: Image Depth Estimation**
and **Depth Anything 3: Video Depth Estimation**. The small/base models
support camera/confidence decoding; the metric-large variant gives depth
in meters, not proof of precise world scale. Its four repackaged checkpoints
are listed in the [Comfy docs](https://docs.comfy.org/tutorials/utility/depth-anything-3)
under `geometry_estimation/`. Do not describe the supplied depth-video
template as a complete posed mesh exporter. Related:
[authored camera/depth video guidance](webgl-video-guidance.md).

## Additional candidates to benchmark, not auto-install

- [BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D), December 2026:
  accepts text, single view or 2–4 unposed views for PBR assets. The
  [preprint](https://arxiv.org/abs/2612.04855) reports 60% human preference
  against evaluated open baselines in its image-to-3D test; this is the
  authors' benchmark, not an all-model ranking. CC BY-NC 4.0 project/weights;
  no supported native ComfyUI graph verified.
- Hosted Comfy partner alternatives: [Tripo H3.5](https://docs.comfy.org/tutorials/partner-nodes/tripo/tripo-3-5),
  Hunyuan3D 3.6 ([current partner pricing](https://docs.comfy.org/tutorials/partner-nodes/pricing)),
  [Seed3D 3.0](https://docs.comfy.org/tutorials/3d/seed3d-3-0), and
  [Hi3D 3.0](https://docs.comfy.org/tutorials/partner-nodes/hi3d/hi3d-3-0).
  Compare geometry, finish, export topology and cost on the same brief.
  These nodes invoke remote services, not local weights. Require authorized
  budget and consent to send source images to the service; never select a
  paid fallback silently.

## Server admission and artifact handoff

Inspect the running backend using existing tools, from the checkout root:

```sh
python3 comfyui/scripts/comfy_query.py stats
python3 comfyui/scripts/comfy_query.py queue
python3 comfyui/scripts/comfy_query.py models diffusion_models
python3 comfyui/scripts/comfy_query.py models vae
```

Set `COMFY_URL` to the authorized local or remote server for these commands.
For each exported API graph, inspect its actual `class_type` entries against
`/object_info` and available model names with `comfy_query.py node`. A visual
workflow JSON with UI nodes/subgraphs is not necessarily the API prompt JSON.
Export in API format from the matching ComfyUI version; stage authorized
input files via its UI/upload API and use the exact returned server names.
Confirm all model dependencies, output nodes, and local-vs-partner routing.
Do not install packages, download weights, or submit jobs merely because a
template exists. Coordinate upgrade and model loading with the server owner.

For an authorized local smoke test, the existing generic runner can submit
a reviewed API prompt through the queue guard:

```sh
python3 comfyui/scripts/comfy_run.py /absolute/path/to/reviewed-api-prompt.json --output-dir /absolute/path/to/new-run --timeout 1200
```

This is a generic transport example, not a verified 3D API adapter. The
runner returns assets by reported filename; separately verify terminal history,
inspect each output entry and keep its filename/subfolder/type, download or
export the actual GLB/maps, and avoid collisions by using a fresh output
directory and unique output prefixes. If the mesh is only in the browser
preview, use the actual viewer export or configure a documented save node and
qualify its API payload. A missing asset or timeout is not permission to
resubmit; use the existing history and queue tools to reconcile the original
prompt ID. See [API reference](api.md) and [SAM 3D Body GLB delivery notes](sam3d-body.md#openclaw-glb-attachments)
for the existing gateway compatibility distinction. SAM 3D Body is a separate
human-performance capture route, not a scene or prop generator.

## Local review checklist (proposed, unexecuted)

Use a rights-cleared original image of an asymmetric nonmetallic household
prop, one matched turnaround, one room plan or overlapping street capture,
and one flat material swatch. Retain the source reference and workflow,
checkpoint revision/hash, ComfyUI/template version, seed/settings, prompt ID,
GPU and peak VRAM, elapsed time, output hashes, license provenance and
accept/reject notes. Do not claim a benchmark without executing it.

- Compare Pixal3D and TRELLIS.2 with equivalent input/resolution/budget;
  inspect silhouette, occluded sides, thin features and texture seams.
- Refine the chosen coarse mesh with Direct3D-V3; compare topology and relief
  before texturing, and reject changes to the intended silhouette.
- Test one texture variant on existing geometry using Tatami (metallic handled
  separately), compare in two lighting setups, verify unchanged transforms/UVs.
- Import the GLB in Blender or the target engine: verify it parses, dimensions
  and orientation are correct, normals/UVs/maps resolve, and the face/texture
  budget meets target. Check alpha, roughness/metallic packing, normal-map
  convention and color space (base color sRGB; scalar/normal data linear).
  Test collider/LOD separately; rig and animate only when the brief needs it.
- For a room/street, check scale against at least one measured dimension,
  withheld view alignment, accessible openings, wall/ground continuity,
  separate interactive objects, and a continuous camera or walk/drive route.
  Record drift, holes, seam/streaming behavior and unobserved areas; keep
  generated content clearly distinct from observed geometry.

Only after local acceptance: capture versioned API graph fixtures from the
working backend; implement any reusable graph builders in
`creative_comfy_graph` and transport/CLI adapters in `comfyui/scripts/`.
Test graph contracts, schema validation, no-POST dump/preflight, queue
admission, terminal history, mesh/map download and GLB validity. Avoid
duplicating graph recipes across Easel and skills. Report offline contract
tests separately from successful GPU inference and actual engine acceptance.
