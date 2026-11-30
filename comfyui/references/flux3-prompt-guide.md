# FLUX 3 Image, Klein And Video Prompting

Reviewed 2026-12-01 HKT against the official [BFL prompting guide][summary]
and model-specific pages. This is an authoring reference, not a graph builder
or proof that a model is deployed. Source times and response hashes are in
[model-prompting-sources.json](model-prompting-sources.json).

## Choose The Actual Model And Surface

| Target | Prompt/reference contract | Controls belong to |
| --- | --- | --- |
| FLUX 3 Image API | Describe an image or instruct an edit with ordered `images` | Image API schema; no `seed`, `guidance`, `negative_prompt` or `prompt_upsampling` field |
| FLUX 3 Image Klein API | Image/edit instructions with automatic prompt upsampling | Klein schema, additionally exposing `seed`, `steps` and `output_format` |
| Local FLUX 3 Image Klein | A full scene caption from the declared caption stage, with identical reference inputs | Tested canonical `creative_comfy_graph` builder and serving profile |
| FLUX 3 Video API | Action, camera, scene progression and optional speech/sound | Selected T2V, I2V or continuation request and its duration/audio settings |
| FLUX Video Edit | The change to an existing clip | Separate edit endpoint, distinct from continuation |

The summary is currently for **FLUX 3 Image**, not every FLUX checkpoint.
Klein is a distinct model. Do not infer local seed/sampler/precision controls
from the full Image API's fields. Reuse the canonical graph package and selected
client; prompting guidance does not justify copying graph dictionaries into
callers or creating another queue.

H3 `<Picture N>` labels, LTX Ingredients sheets, temporal frame groups, Union
control movies and FLUX image/keyframe inputs are different contracts.

## Write A Still Image Or Scene Anchor

Describe visible choices: medium, subject, pose/action, spatial relationships,
setting, light and framing. Put the most important choice early. Start concise,
then add detail where a reviewed result needs control; there is no fixed word
count. Concrete details are more useful than generic quality tags.

```text
Three-quarter product photograph of a cobalt-blue enamel kettle with a copper
handle on a pale stone counter. The kettle occupies the left half of the frame,
with open counter space to the right. A broad warm window light reveals the
enamel texture; cool fill preserves shadow detail. Eye-level camera, moderate
depth of field.
```

Place a scene anchor in the intended shot's pose, environment, crop and light.
A neutral identity sheet can inform identity but is not automatically the
finished opening frame. `{subject}` tokens are caller-side authoring helpers:
expand them before submission and supply the actual identity references or
descriptions needed by each independent request.

Keep the requested aspect ratio consistent with the composition. Full Image
API `auto` follows image 1, or is square without references. Select a non-square
T2I ratio through the actual request/UI control. Resolution is also a request
setting; a larger new generation can change composition.

## Edit With Ordered References

Assign each input a role and name it by position. On the Image APIs, "image 1"
means the first entry in `images`, not an H3 tag. The official Image/Klein APIs
accept up to ten references. The legacy Flux2 guide's empirical three-to-four
reference advice is not a FLUX 3 API limit or measured FLUX 3 quality result.

For three actual inputs in that order:

```text
Place the kettle from image 1 on the kitchen counter from image 2. Keep its
cobalt-blue enamel and copper handle, and use image 3 only for the amber-and-teal
lighting palette. Show the entire kettle in the left foreground, with the
kitchen window behind it.
```

For targeted edits, state the change and intended preserved features rather
than rebuilding the whole scene in prose. Review identity, crop, material,
text and untouched regions; an instruction is not proof of pixel preservation.
When spatial descriptions are ambiguous, follow the selected model's
[layout notation][layout]. Do not invent a generic `boxes` API field or treat
image boxes as camera, depth or motion data.

## Klein Caption Stage

BFL recommends prompt upsampling because Klein was trained on full scene
captions. The API does it automatically. The official local CLI runs it by
default, with a documented full-caption path for a separately controlled stage.
See the [Klein page][klein].

Keep the user's instruction and effective caption separate. Record an external
captioner/upsampler's identity, settings and ordered references; its image stage
must receive the same references. If a surface hides the effective caption,
record it as unexposed. Subject-token expansion or a style suffix is not a
prompt-upsampling stage.

A BF16/INT8 comparison can hold an explicitly supplied full caption constant.
Record that configuration: it does not test automatic prompt expansion, and
is not a universal recommendation to bypass the maker's normal caption stage.
Checkpoint, precision and sampler choices remain with the tested graph profile.

## Negation And Exact Text

FLUX 3 Image has no negative-prompt input. Express the intended visible state,
such as a bare stage or unmarked surface, instead of importing Flux2/LTX
negative tags. Removing a named object is still a valid edit instruction.
This does not forbid every negative phrase in video direction or dialogue.

For image typography, quote the exact text and describe placement/appearance.
For video speech, identify the visible speaker or explicitly name an off-screen
voiceover. Quotation marks alone can instead be interpreted as visible text.

## Direct Video Motion And Sound

- **T2V:** establish subject/place, then direct visible action, camera behavior,
  atmosphere and sound that matters.
- **I2V start frame:** let the image establish the opening composition; describe
  what moves, how it moves and how the camera responds.
- **Start/end or timed keyframes:** use related images, achievable transitions
  and a consistent look. Set timing in real keyframe controls; timestamped or
  three-plus-keyframe API requests require explicit duration. Prose timecodes
  are direction, not exact frame ownership.
- **Continuation:** describe how existing motion proceeds from the clip's end,
  preserving the intended subjects, light and camera continuity.
- **Video Edit:** describe the change to the supplied clip. For a blockout
  restyle, name contact surfaces and intended preserved motion/camera, then
  inspect contact, occlusion and temporal stability.

An I2V prompt with speech:

```text
Steam curls from the kettle's spout as the lid trembles gently. A slow lateral
camera move reveals the window behind it. An off-screen voiceover says,
"It is ready." Dry, conversational delivery. Soft boiling sounds and a distant
ventilation hum.
```

Use only beats that fit the clip. A continuous shot needs coherent camera and
subject motion; intentional cuts can be stated explicitly. Use separate
caller-owned shots when exact editorial boundaries matter.

When generated audio is enabled, distinguish speech, ambience, action-linked
effects and music. Name sources/speakers, quote exact lines and leave time to
finish. Review attribution, timing and delivery by ear. Mentioning a soundtrack
does not establish supplied-audio conditioning in the selected FLUX interface.

Video Edit uses the source clip's timing. Its guide says source sound is kept
unless asked to change it; a silent source has no speech to replace. Fit dialogue
edits to the available speaking interval.

## Free Discord Trials And Review

Discord can be the user's manual test surface without funded API credits.
Associate results with the actual model label, prompt revision, reference order,
available settings, output file and observation. Unexposed seed/version/caption
settings stay unknown. A Discord message/file is not an API acceptance receipt,
nor proof of a ComfyUI builder, Easel route or BFL polling implementation.

Change one important creative variable at a time. Review image composition,
reference roles and edit fidelity; add motion, continuity and listening checks
for video. Inspect native results before finishing can hide failures. Retain
provider/model provenance when results enter the existing timeline/batch layer.

## Official Sources

- [Summary][summary], [basics][basics], [building prompts][building],
  [technical parameters][technical], [editing][editing], [layouts][layout].
- [Klein and caption upsampling][klein].
- [Video overview][video], [T2V][t2v], [I2V/keyframes][i2v],
  [video edits][video-edit], [audio/speech][audio].

[summary]: https://docs.bfl.ml/guides/prompting_summary
[basics]: https://docs.bfl.ml/guides/prompting_unified_basics
[building]: https://docs.bfl.ml/guides/prompting_unified_building
[technical]: https://docs.bfl.ml/guides/prompting_unified_technical
[editing]: https://docs.bfl.ml/guides/prompting_editing_overview
[layout]: https://docs.bfl.ml/guides/prompting_layout
[klein]: https://docs.bfl.ml/flux_3/flux3_image_klein
[video]: https://docs.bfl.ml/guides/prompting_video_overview
[t2v]: https://docs.bfl.ml/guides/prompting_video_text_to_video
[i2v]: https://docs.bfl.ml/guides/prompting_video_image_to_video
[video-edit]: https://docs.bfl.ml/guides/prompting_video_editing
[audio]: https://docs.bfl.ml/guides/prompting_video_audio
