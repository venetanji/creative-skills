#!/usr/bin/env python3
"""CLI for ComfyUI workflow submission.

Usage:
  python comfy_graph.py t2i   --prompt "a cat" [--notify-target discord:...]
  python comfy_graph.py i2i   --image photo.jpg --prompt "cat wearing hat"
  python comfy_graph.py moss-edit --image photo.jpg --prompt "Change only the coat to red."
  python comfy_graph.py t2v   --prompt "a forest" --seconds 5
  python comfy_graph.py h3-ia2v --image photo.jpg --audio track.mp3 --prompt "..." --frames 124
  python comfy_graph.py i2v   --image photo.jpg --prompt "person walking"
  python comfy_graph.py ia2v  --image photo.jpg --audio track.mp3 --prompt "..."
  python comfy_graph.py ingredients --sheet sheet.png --prompt "..." --seconds 5   # IC-LoRA reference-sheet character/prop/location consistency
  python comfy_graph.py flf2v --first a.png --last b.png --prompt "..." --seconds 5
  python comfy_graph.py transition --first a.png --last b.png --prompt "..." --seconds 4
  python comfy_graph.py multiguide --guides a.png,b.png,c.png --prompt "..." --seconds 8 --audio slice.mp3
  python comfy_graph.py continuation --prev_video prev.mp4 --prompt "..." --seconds 8 --audio slice.mp3 --overlap-seconds 1.0

  # For sandboxed agents whose harness blocks complex shell quoting,
  # write a JSON spec and pass it via --input-json:
  python comfy_graph.py t2i --input-json /workspace/.comfy/job.json
  # Keys in the JSON match the long-form flag names (dashes → underscores):
  #   {"prompt": "a cat in the rain", "notify_target": "discord:...", "seed": 42}
  # CLI flags after --input-json still override individual JSON values.
  python comfy_graph.py stems  --audio song.mp3          # vocals + instrumental
  python comfy_graph.py stt    --audio vocals.flac       # whisper transcription
  python comfy_graph.py sam3d --video person.mp4 --seconds 5  # animated GLB + mesh overlay
  python comfy_graph.py vconcat --videos a.mp4,b.mp4,c.mp4 --audio song.mp3 --fps 24
  python comfy_graph.py dump  t2i --prompt "a cat"   # print workflow JSON only

Environment:
  COMFY_URL          Base URL of ComfyUI server (default: http://localhost:8188).
                     For ComfyUI Desktop the default port is 8000 — set
                     COMFY_URL=http://localhost:8000 in that case.
  COMFY_URL_FLUX     Override for image / TTS / audio commands. Falls back to
                     COMFY_URL when unset.
  COMFY_URL_VIDEO    Override for LTX video / SAM 3D Body commands. Use this when you
                     run a separate LTX server on a different host/port; falls
                     back to COMFY_URL.
  OPENCLAW_NOTIFY_TARGET  Default notification target (e.g. discord:123...)
"""
from __future__ import annotations
import sys, os, json, time, urllib.request
from pathlib import Path
from core import _submit_and_wait, upload_if_local
import flux2, ltx2, tts, post
from flux2 import (flux2_text_to_image, flux2_single_image_edit, flux2_double_image_edit,
                    flux2_double_image_edit_multiprompt, flux2_multiple_angles,
                    flux2_multi_reference_edit, flux2_multi_reference_edit_multiprompt)
from ltx2 import (ltx2_text_to_video, ltx2_image_to_video, ltx2_image_audio_to_video,
                   ltx2_ingredients_to_video,
                   ltx2_first_last_frame_to_video, ltx2_multi_guide_to_video,
                   ltx2_continuation_to_video,
                   extract_last_frame)
from tts import qwen_tts
from post import extract_stems, transcribe, concat_videos
import core

# Route video workflows to the video comfy server, image/audio workflows to
# the flux/default server. Bots submit via this CLI and shouldn't have to
# worry about which server to target.
VIDEO_COMMANDS = {"t2v", "i2v", "ia2v", "flf2v", "transition", "multiguide",
                  "continuation", "ingredients", "sam3d", "h3-t2v", "h3-i2v", "h3-r2v", "h3-ia2v"}
# vconcat uses ComfyUI-FFmpeg nodes (MergingVideoByTwo / AddAudio) — pure
# CPU stream-copy, no GPU needed, so it goes to the flux server to keep
# the video GPU free for actual LTX renders.

def _resolve_base_url(cmd: str) -> str:
    if cmd in VIDEO_COMMANDS:
        return (os.environ.get("COMFY_URL_VIDEO")
                or os.environ.get("COMFY_URL")
                or "http://localhost:8188").rstrip("/")
    # default (images, tts, stems, stt): prefer COMFY_URL_FLUX, fall back to COMFY_URL
    return (os.environ.get("COMFY_URL_FLUX")
            or os.environ.get("COMFY_URL")
            or "http://localhost:8188").rstrip("/")

BASE = os.environ.get("COMFY_URL", "http://localhost:8188").rstrip("/")

# Set by main() when invoked with the `dump` prefix. Handlers that have
# side effects (server uploads, /free calls) consult this and skip them
# so `dump <cmd>` is a pure introspection — no network writes.
DUMP_ONLY = False


def _parse_args(args):
    """Parse --key value / --flag args into a dict.

    The optional `--input-json <path>` flag pre-seeds `opts` from a JSON
    file before parsing the remaining CLI args; subsequent CLI flags
    override JSON values. This lets sandboxed agents avoid the
    wrapper-script pattern: instead of building a shell command with
    long prompts inline (which the harness's exec preflight rejects on
    "complex interpreter invocation"), the agent writes the spec via
    the `write` tool and runs

        python3 comfy_graph.py <command> --input-json /workspace/.comfy/job.json

    The JSON object's keys map 1:1 to the long-form CLI flag names
    (with dashes converted to underscores, e.g. {"notify_target": ...}
    matches `--notify-target ...`). Any subset is allowed; missing
    keys behave as if the flag were omitted.
    """
    opts = {}
    json_path = None

    # First pass: extract --input-json (and its value) without
    # interpreting any other flag, so JSON loading happens before
    # CLI flags so CLI can override.
    leftover = []
    malformed = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--input-json" or a == "-j":
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                json_path = args[i + 1]
                i += 2
                continue
            malformed.append("--input-json requires a path")
            i += 1
            continue
        leftover.append(a)
        i += 1

    if json_path:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                spec = json.load(f)
        except Exception as e:
            print(f"Error reading --input-json {json_path}: {e}", file=sys.stderr)
            sys.exit(2)
        if not isinstance(spec, dict):
            print(f"Error: --input-json {json_path} must contain a JSON object, "
                  f"got {type(spec).__name__}", file=sys.stderr)
            sys.exit(2)
        for k, v in spec.items():
            # Normalise the key the same way the CLI parser does
            # (replace dashes with underscores) so both forms agree.
            opts[k.replace("-", "_")] = v

    # Second pass: original --key value parsing on the leftover args,
    # overriding any value carried over from JSON.
    i = 0
    cli_keys = set()
    while i < len(leftover):
        a = leftover[i]
        if a.startswith("--"):
            key = a[2:].replace("-", "_")
            if i + 1 < len(leftover) and not leftover[i + 1].startswith("--"):
                val = leftover[i + 1]
                if key in cli_keys:
                    if not isinstance(opts[key], list):
                        opts[key] = [opts[key]]
                    opts[key].append(val)
                else:
                    opts[key] = val
                    cli_keys.add(key)
                i += 2
            else:
                opts[key] = True
                i += 1
        else:
            malformed.append(f"unexpected positional token: {a}")
            i += 1
    if "model_profile" in opts and malformed:
        raise ValueError("; ".join(malformed))
    return opts


def _flux_extra(opts, include_steps=False):
    d = {"unet_name": opts.get("unet"), "vae_name": opts.get("vae"),
         "clip_name": opts.get("clip")}
    if include_steps:
        d["steps"] = int(opts.get("steps", 8))
    return {k: v for k, v in d.items() if v is not None}


def _upload_opt(opts, key):
    v = opts.get(key)
    return upload_if_local(v) if v else None


def _probe_frame_count(video_path: str) -> int:
    """Client-side ffprobe to get exact frame count of a video. Needed by
    the `continuation` workflow because GetImageRangeFromBatch doesn't
    support negative indexing — we must know total frames to compute
    start_index for the last-N slice. Pass --prev_frames to bypass when
    ffprobe is unavailable in the sandbox."""
    if not video_path:
        raise ValueError("continuation requires --prev_video")
    import subprocess as _sp
    try:
        # -count_packets is fast and accurate for h264 mp4s
        r = _sp.run(["ffprobe", "-v", "error", "-count_packets",
                     "-select_streams", "v:0",
                     "-show_entries", "stream=nb_read_packets",
                     "-of", "csv=p=0", video_path],
                    capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit(
            "ffprobe not found on PATH. Install ffmpeg or pass "
            "--prev_frames <N> to skip the probe.")
    try:
        return int(r.stdout.strip())
    except Exception:
        # Fallback: duration × framerate
        r = _sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=duration,r_frame_rate",
                     "-of", "default=nw=1:nk=1", video_path],
                    capture_output=True, text=True)
        lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
        if len(lines) < 2:
            raise ValueError(f"could not probe frame count for {video_path}")
        rate_n, rate_d = lines[0].split("/")
        fps = float(rate_n) / float(rate_d)
        dur = float(lines[1])
        return int(round(dur * fps))


def _stt_free_models():
    # 'Apply Whisper' has no unload_models flag; older models pile up
    # across runs. Ask comfy to drop them before loading a new one.
    try:
        urllib.request.urlopen(urllib.request.Request(
            f"{BASE}/free", method="POST",
            data=b'{"unload_models": true, "free_memory": true}',
            headers={"Content-Type": "application/json"}),
            timeout=5).read()
    except Exception:
        pass


def _h_stt(opts, seed, prompt):
    wf = post.transcribe(
        audio_filename=upload_if_local(opts.get("audio", "")) if not DUMP_ONLY else opts.get("audio", ""),
        model_size=opts.get("model_size", "large-v3-turbo"),
        language=opts.get("language", "auto"),
        filename_prefix=opts.get("prefix", "transcript"))
    if not DUMP_ONLY:
        _stt_free_models()
    return wf


def _h_vconcat(opts, seed, prompt):
    video_list = [v.strip() for v in opts.get("videos", "").split(",") if v.strip()]
    if not video_list:
        print("vconcat requires --videos a.mp4,b.mp4,c.mp4"); sys.exit(1)
    trim_list = [float(t.strip()) for t in opts.get("trim_durations", "").split(",") if t.strip()]
    start_list = [float(t.strip()) for t in opts.get("trim_starts", "").split(",") if t.strip()]
    # Auto-route: use the stream-copy MergingVideoByTwo path when no trim is
    # needed. `--fast` forces it; `--no-fast` forces the BatchImagesNode path
    # (slow, high-mem, but supports per-clip trim). Without either flag, we
    # pick fast when trim params are absent or all identity (starts all 0
    # AND durations empty).
    trim_required = bool(trim_list and any(d > 0 for d in trim_list)) or \
                    bool(start_list and any(s > 0 for s in start_list))
    fast_requested = bool(opts.get("fast"))
    fast_forbidden = bool(opts.get("no_fast"))
    use_fast = (fast_requested or not trim_required) and not fast_forbidden
    if use_fast:
        # Stage all clips into a per-run subfolder so MergingVideoByPlenty
        # sees only our inputs (in numeric-prefixed order) and nothing else.
        import uuid as _uuid
        subfolder = f"concat_{_uuid.uuid4().hex[:8]}"
        if not DUMP_ONLY:
            post.stage_clips_for_concat(video_list, subfolder=subfolder)
        audio_name = None
        if opts.get("audio"):
            audio_name = upload_if_local(opts["audio"]) if not DUMP_ONLY else opts["audio"]
        return post.concat_videos_ffmpeg(
            staged_subfolder=subfolder,
            audio_filename=audio_name,
            filename_prefix=opts.get("prefix", "vconcat"))
    return post.concat_videos(
        video_filenames=[upload_if_local(v) for v in video_list],
        audio_filename=_upload_opt(opts, "audio"),
        fps=float(opts.get("fps", 24.0)),
        trim_durations=trim_list or None,
        trim_starts=start_list or None,
        filename_prefix=opts.get("prefix", "vconcat"),
        format=opts.get("format", "mp4"),
        codec=opts.get("codec", "h264"))


def _h_run(opts, seed, prompt):
    src = opts.get("file", opts.get("workflow", "-"))
    if src == "-":
        return json.load(sys.stdin)
    with open(src) as f:
        return json.load(f)


def _h_sam3d(opts, seed, prompt):
    import sam3d_body
    video = opts.get("video", "")
    if not video:
        raise ValueError("sam3d requires --video")
    if not DUMP_ONLY and Path(video).is_file():
        video = core.upload_image(video)
    return sam3d_body.sam3d_video_to_body(
        video_filename=video, prompt=prompt or "person",
        seconds=float(opts.get("seconds", 5.0)),
        start_time=float(opts.get("start_time", 0.0)),
        filename_prefix=opts.get("prefix", "video/SAM3D_body"),
        batch_size=int(opts.get("batch_size", 4)),
        moge_batch_size=int(opts.get("moge_batch_size", 1)),
        tracking=not opts.get("no_tracking"), moge=not opts.get("no_moge"),
        face_expression=not opts.get("no_face"),
        hand_refinement=not opts.get("no_hand_refinement"),
        overlay=not opts.get("no_overlay"), keep_audio=not opts.get("no_audio"),
        export_style=opts.get("export_style", "body_mesh"),
        detection_threshold=float(opts.get("detection_threshold", 0.5)),
        max_people=int(opts.get("max_people", 4)),
        body_model=opts.get("body_model", sam3d_body.BODY_MODEL),
        track_model=opts.get("track_model", sam3d_body.TRACK_MODEL),
        moge_model=opts.get("moge_model", sam3d_body.MOGE_MODEL),
        detector_model=opts.get("detector_model", sam3d_body.DETECTOR_MODEL))


def _h_moss_edit(opts, seed, prompt):
    from creative_comfy_graph.moss_image import moss_image_edit
    from ltx_profile import strict_upload
    images = opts.get("image", opts.get("images", []))
    if isinstance(images, str):
        images = [images]
    width = int(opts["width"]) if "width" in opts else None
    height = int(opts["height"]) if "height" in opts else None
    # Validate before any local-file upload, including reference count and canvas.
    extra = {key: opts[key] for key in ("unet_name", "clip_name", "vae_name", "edit_lora_name", "negative_prompt") if key in opts}
    settings = dict(width=width, height=height, seed=0 if seed is None else seed,
                    steps=int(opts.get("steps", 30)), cfg=float(opts.get("cfg", 4.0)),
                    reference_megapixels=None if opts.get("keep_reference_resolution") else float(opts.get("reference_megapixels", 1.0)),
                    image_strength=float(opts.get("image_strength", 1.0)),
                    filename_prefix=opts.get("prefix", "moss_image_edit"), **extra)
    graph = moss_image_edit(images, prompt, **settings)
    if DUMP_ONLY:
        return graph
    return moss_image_edit([strict_upload(image) for image in images], prompt, **settings)


HANDLERS = {
    "moss-edit": _h_moss_edit,
    "sam3d": _h_sam3d,
    "t2i": lambda opts, seed, prompt: flux2.flux2_text_to_image(
        prompt=prompt,
        width=int(opts.get("width", 1024)), height=int(opts.get("height", 576)),
        steps=int(opts.get("steps", 8)),
        filename_prefix=opts.get("prefix", "flux2_t2i"),
        seed=seed, **_flux_extra(opts)),
    "i2i": lambda opts, seed, prompt: flux2.flux2_single_image_edit(
        image_filename=upload_if_local(opts.get("image", "")), prompt=prompt,
        width=int(opts.get("width", 1024)), height=int(opts.get("height", 576)),
        steps=int(opts.get("steps", 8)),
        filename_prefix=opts.get("prefix", "flux2_i2i"),
        seed=seed, **_flux_extra(opts)),
    "i2i2": lambda opts, seed, prompt: flux2.flux2_double_image_edit(
        image1_filename=upload_if_local(opts.get("image1", "")),
        image2_filename=upload_if_local(opts.get("image2", "")),
        prompt=prompt,
        width=int(opts.get("width", 1024)), height=int(opts.get("height", 576)),
        steps=int(opts.get("steps", 8)),
        filename_prefix=opts.get("prefix", "flux2_i2i2"),
        seed=seed, **_flux_extra(opts)),
    "multiprompt": lambda opts, seed, prompt: flux2.flux2_multiple_angles(
        image_filename=upload_if_local(opts.get("image", "")),
        angle_prompts=[p.strip() for p in opts.get(
            "prompts", "front view\nside view\n3/4 view").splitlines() if p.strip()],
        prepend=opts.get("prepend", ""), append=opts.get("append", ""),
        filename_prefix=opts.get("prefix", "flux2_multiprompt"),
        seed=seed, **_flux_extra(opts, include_steps=True)),
    "i2i2multi": lambda opts, seed, prompt: flux2.flux2_double_image_edit_multiprompt(
        image1_filename=upload_if_local(opts.get("image1", "")),
        image2_filename=upload_if_local(opts.get("image2", "")),
        angle_prompts=[p.strip() for p in opts.get(
            "prompts", "").splitlines() if p.strip()],
        prepend=opts.get("prepend", ""), append=opts.get("append", ""),
        width=int(opts.get("width", 1024)), height=int(opts.get("height", 576)),
        filename_prefix=opts.get("prefix", "flux2_i2i2_multi"),
        seed=seed, **_flux_extra(opts, include_steps=True)),
    "i2iN": lambda opts, seed, prompt: flux2.flux2_multi_reference_edit(
        image_filenames=[upload_if_local(p.strip())
                         for p in opts.get("images", "").split(",") if p.strip()],
        prompt=prompt,
        width=int(opts.get("width", 1024)), height=int(opts.get("height", 576)),
        filename_prefix=opts.get("prefix", "flux2_i2iN"),
        seed=seed, **_flux_extra(opts, include_steps=True)),
    "i2iNmulti": lambda opts, seed, prompt: flux2.flux2_multi_reference_edit_multiprompt(
        image_filenames=[upload_if_local(p.strip())
                         for p in opts.get("images", "").split(",") if p.strip()],
        angle_prompts=[p.strip() for p in opts.get(
            "prompts", "").splitlines() if p.strip()],
        prepend=opts.get("prepend", ""), append=opts.get("append", ""),
        width=int(opts.get("width", 1024)), height=int(opts.get("height", 576)),
        filename_prefix=opts.get("prefix", "flux2_i2iN_multi"),
        seed=seed, **_flux_extra(opts, include_steps=True)),
    "t2v": lambda opts, seed, prompt: ltx2.ltx2_text_to_video(
        prompt=prompt,
        seconds=float(opts.get("seconds", 5)), fps=int(opts.get("fps", 24)),
        width=int(opts.get("width", 768)), height=int(opts.get("height", 512)),
        filename_prefix=opts.get("prefix", "ltx2_t2v"),
        negative=opts.get("negative"), fast=bool(opts.get("fast")),
        camera_lora=opts.get("camera_lora"),
        camera_lora_strength=float(opts.get("camera_lora_strength", 0.8)),
        seed=seed),
    "i2v": lambda opts, seed, prompt: ltx2.ltx2_image_to_video(
        image_filename=upload_if_local(opts.get("image", "")), prompt=prompt,
        seconds=float(opts.get("seconds", 5)), fps=int(opts.get("fps", 24)),
        width=int(opts.get("width", 768)), height=int(opts.get("height", 512)),
        filename_prefix=opts.get("prefix", "ltx2_i2v"),
        negative=opts.get("negative"), fast=bool(opts.get("fast")),
        camera_lora=opts.get("camera_lora"),
        camera_lora_strength=float(opts.get("camera_lora_strength", 0.8)),
        seed=seed),
    "ingredients": lambda opts, seed, prompt: ltx2.ltx2_ingredients_to_video(
        sheet_image=upload_if_local(opts.get("sheet", opts.get("image", ""))),
        prompt=prompt,
        seconds=float(opts.get("seconds", 5)), fps=int(opts.get("fps", 24)),
        width=int(opts.get("width", 768)), height=int(opts.get("height", 448)),
        filename_prefix=opts.get("prefix", "ltx2_ingredients"),
        negative=opts.get("negative"), fast=bool(opts.get("fast")),
        lora_strength=float(opts.get("lora_strength", 1.4)),
        reference_strength=float(opts.get("reference_strength", 1.0)),
        seed=seed),
    "ia2v": lambda opts, seed, prompt: ltx2.ltx2_image_audio_to_video(
        image_filename=upload_if_local(opts.get("image", "")),
        audio_filename=upload_if_local(opts.get("audio", "")), prompt=prompt,
        seconds=float(opts.get("seconds", 5)), fps=int(opts.get("fps", 24)),
        width=int(opts.get("width", 768)), height=int(opts.get("height", 512)),
        filename_prefix=opts.get("prefix", "ltx2_ia2v"),
        negative=opts.get("negative"), fast=bool(opts.get("fast")),
        camera_lora=opts.get("camera_lora"),
        camera_lora_strength=float(opts.get("camera_lora_strength", 0.8)),
        image_refs=[upload_if_local(r.strip()) for r in opts.get(
            "image_refs", "").split(",") if r.strip()] or None,
        base_guide_strength=float(opts.get("base_guide_strength", 0.5)),
        refine_guide_strength=float(opts.get("refine_guide_strength", 0.3)),
        identity_anchor_image=_upload_opt(opts, "identity_anchor"),
        identity_strength=float(opts.get("identity_strength", 0.3)),
        # IC-LoRA stack (HDR, scene-emb, etc). --ic-loras is a comma-separated
        # list of NAME:STRENGTH (strength defaults to 1.0). Requires
        # --ic-lora-reference (path to a reference image, uploaded server-side).
        # Without the reference image the LoRA weights stack but produce no
        # visible effect — ImagePrepForICLora + LTXAddVideoICLoRAGuide is the
        # mechanism that makes the IC-LoRA actually do anything.
        ic_loras=[
            (parts[0].strip(), float(parts[1]) if len(parts) > 1 else 1.0)
            for parts in (s.split(":") for s in opts.get("ic_loras", "").split(",") if s.strip())
        ] or None,
        # --ic_lora_reference (image file) and --ic_lora_reference_video (mp4)
        # both flow through the same ic_lora_reference_filename param —
        # ltx2._build detects the file extension and chooses LoadImage vs
        # LoadVideo+GetVideoComponents accordingly. Pass either, not both;
        # the video flag wins if both are set.
        ic_lora_reference_filename=(
            upload_if_local(opts["ic_lora_reference_video"])
            if opts.get("ic_lora_reference_video")
            else (upload_if_local(opts.get("ic_lora_reference", ""))
                  if opts.get("ic_lora_reference") else None)
        ),
        ic_lora_reference_strength=float(opts.get("ic_lora_reference_strength", 1.0)),
        ic_lora_reference_size=(int(opts["ic_lora_reference_size"])
                                if opts.get("ic_lora_reference_size") else None),
        seed=seed),
    "continuation": lambda opts, seed, prompt: ltx2.ltx2_continuation_to_video(
        prev_video_filename=upload_if_local(opts.get("prev_video", "")),
        prev_total_frames=(int(opts["prev_frames"]) if opts.get("prev_frames")
                           else _probe_frame_count(opts.get("prev_video",""))),
        prompt=prompt,
        overlap_seconds=float(opts.get("overlap_seconds", 1.0)),
        overlap_strength=float(opts.get("overlap_strength", 1.0)),
        seconds=float(opts.get("seconds", 5)), fps=int(opts.get("fps", 24)),
        width=int(opts.get("width", 448)), height=int(opts.get("height", 832)),
        filename_prefix=opts.get("prefix", "ltx2_continuation"),
        negative=opts.get("negative"),
        audio_filename=_upload_opt(opts, "audio"),
        identity_anchor_image=_upload_opt(opts, "identity_anchor"),
        identity_strength=float(opts.get("identity_strength", 0.3)),
        fast=bool(opts.get("fast")),
        camera_lora=opts.get("camera_lora"),
        camera_lora_strength=float(opts.get("camera_lora_strength", 0.8)),
        seed=seed),
    "multiguide": lambda opts, seed, prompt: ltx2.ltx2_multi_guide_to_video(
        guide_filenames=[upload_if_local(r.strip())
                         for r in opts.get("guides", "").split(",") if r.strip()],
        guide_frame_indices=(
            [int(x.strip()) for x in opts["frame_indices"].split(",") if x.strip()]
            if opts.get("frame_indices") else None),
        guide_strengths=(
            [float(x.strip()) for x in opts["strengths"].split(",") if x.strip()]
            if opts.get("strengths") else None),
        prompt=prompt,
        seconds=float(opts.get("seconds", 8)), fps=int(opts.get("fps", 24)),
        width=int(opts.get("width", 448)), height=int(opts.get("height", 832)),
        filename_prefix=opts.get("prefix", "ltx2_multiguide"),
        negative=opts.get("negative"),
        audio_filename=_upload_opt(opts, "audio"),
        use_transition_lora=(False if opts.get("no_transition_lora") else True),
        transition_lora_strength=float(opts.get("transition_lora_strength", 1.0)),
        fast=bool(opts.get("fast")),
        camera_lora=opts.get("camera_lora"),
        camera_lora_strength=float(opts.get("camera_lora_strength", 0.8)),
        seed=seed),
    "flf2v": lambda opts, seed, prompt: ltx2.ltx2_first_last_frame_to_video(
        first_frame_filename=upload_if_local(opts.get("first", "")),
        last_frame_filename=upload_if_local(opts.get("last", "")),
        prompt=prompt,
        seconds=float(opts.get("seconds", 5)), fps=int(opts.get("fps", 25)),
        width=int(opts.get("width", 1280)), height=int(opts.get("height", 720)),
        filename_prefix=opts.get("prefix", "ltx2_flf2v"),
        negative=opts.get("negative"),
        guide_strength=float(opts.get("guide_strength", 0.7)),
        first_guide_strength=(float(opts["first_guide_strength"]) if opts.get("first_guide_strength") else None),
        last_guide_strength=(float(opts["last_guide_strength"]) if opts.get("last_guide_strength") else None),
        audio_filename=_upload_opt(opts, "audio"),
        use_transition_lora=bool(opts.get("use_transition_lora")),
        transition_lora_strength=float(opts.get("transition_lora_strength", 1.0)),
        fast=bool(opts.get("fast")),
        camera_lora=opts.get("camera_lora"),
        camera_lora_strength=float(opts.get("camera_lora_strength", 0.8)),
        ic_loras=[
            (parts[0].strip(), float(parts[1]) if len(parts) > 1 else 1.0)
            for parts in (s.split(":") for s in opts.get("ic_loras", "").split(",") if s.strip())
        ] or None,
        ic_lora_reference_filename=(
            upload_if_local(opts["ic_lora_reference_video"])
            if opts.get("ic_lora_reference_video")
            else (upload_if_local(opts.get("ic_lora_reference", ""))
                  if opts.get("ic_lora_reference") else None)),
        ic_lora_reference_strength=float(opts.get("ic_lora_reference_strength", 1.0)),
        seed=seed),
    "transition": lambda opts, seed, prompt: ltx2.ltx2_transition(
        first_frame_filename=upload_if_local(opts.get("first", "")),
        last_frame_filename=upload_if_local(opts.get("last", "")),
        prompt=prompt,
        seconds=float(opts.get("seconds", 3.0)), fps=int(opts.get("fps", 24)),
        width=int(opts.get("width", 720)), height=int(opts.get("height", 1280)),
        filename_prefix=opts.get("prefix", "ltx2_transition"),
        negative=opts.get("negative"),
        first_guide_strength=float(opts.get("first_guide_strength", 1.0)),
        last_guide_strength=float(opts.get("last_guide_strength", 1.0)),
        audio_filename=_upload_opt(opts, "audio"),
        prev_video_filename=_upload_opt(opts, "prev_video"),
        next_video_filename=_upload_opt(opts, "next_video"),
        multiframe_guide=(int(opts["multiframe_guide"]) if opts.get("multiframe_guide") else None),
        multiframe_guide_last=(int(opts["multiframe_guide_last"]) if opts.get("multiframe_guide_last") else None),
        prev_video_start_frame=(int(opts["prev_video_start_frame"]) if opts.get("prev_video_start_frame") else None),
        next_video_start_frame=(int(opts["next_video_start_frame"]) if opts.get("next_video_start_frame") else None),
        prev_video_tail_buffer_sec=float(opts.get("prev_video_buffer", 0.0)),
        slice_song_start_sec=(float(opts["slice_song_start_sec"]) if opts.get("slice_song_start_sec") else None),
        prev_video_song_start_sec=(float(opts["prev_video_song_start_sec"]) if opts.get("prev_video_song_start_sec") else None),
        next_video_song_start_sec=(float(opts["next_video_song_start_sec"]) if opts.get("next_video_song_start_sec") else None),
        next_video_vocal_offset_sec=float(opts.get("next_video_vocal_offset_sec", 0.0)),
        mask_start_sec=(float(opts["mask_start_sec"]) if opts.get("mask_start_sec") else None),
        mask_end_sec=(float(opts["mask_end_sec"]) if opts.get("mask_end_sec") else None),
        mask_max_length=opts.get("mask_max_length", "pad"),
        use_mask=(False if opts.get("no_mask") else True),
        use_inplace=(False if opts.get("no_inplace") else True),
        use_addguide=bool(opts.get("use_addguide") or opts.get("addguide")),
        addguide_strength=float(opts.get("addguide_strength", 0.6)),
        last_guide_index=(int(opts["last_guide_index"]) if opts.get("last_guide_index") else None),
        fast=bool(opts.get("fast")),
        b_sparse_latent_positions=(
            [int(x.strip()) for x in opts["b_sparse_latent_positions"].split(",") if x.strip()]
            if opts.get("b_sparse_latent_positions") else None),
        camera_lora=opts.get("camera_lora"),
        camera_lora_strength=float(opts.get("camera_lora_strength", 0.8)),
        debug_save_audio=bool(opts.get("debug_save_audio")),
        ic_loras=[
            (parts[0].strip(), float(parts[1]) if len(parts) > 1 else 1.0)
            for parts in (s.split(":") for s in opts.get("ic_loras", "").split(",") if s.strip())
        ] or None,
        ic_lora_reference_filename=(
            upload_if_local(opts["ic_lora_reference_video"])
            if opts.get("ic_lora_reference_video")
            else (upload_if_local(opts.get("ic_lora_reference", ""))
                  if opts.get("ic_lora_reference") else None)),
        ic_lora_reference_strength=float(opts.get("ic_lora_reference_strength", 1.0)),
        ic_lora_frame_idx=int(opts.get("ic_lora_frame_idx", 0)),
        seed=seed),
    "tts": lambda opts, seed, prompt: tts.qwen_tts(
        text=opts.get("text", prompt), filename_prefix=opts.get("prefix", "tts")),
    "stems": lambda opts, seed, prompt: post.extract_stems(
        audio_filename=upload_if_local(opts.get("audio", "")),
        model_name=opts.get("model", "MelBandRoformer_fp16.safetensors"),
        filename_prefix=opts.get("prefix", "stems")),
    "stt": _h_stt,
    "vconcat": _h_vconcat,
    "run": _h_run,
    "last_frame": lambda opts, seed, prompt: ltx2.extract_last_frame(
        video_server_path=opts.get("video_path", ""),
        filename_prefix=opts.get("prefix", "last_frame")),
}

# Commands with non-default timeouts. Values are ints, used as fallback
# when --timeout isn't passed on the CLI (opts overrides this).
DEFAULT_TIMEOUTS = {"tts": 120, "stems": 600, "stt": 300, "vconcat": 1200, "sam3d": 1800}


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__); sys.exit(1)

    dump_only = args[0] == "dump"
    if dump_only:
        args = args[1:]
    if not args:
        print(__doc__); sys.exit(1)

    cmd  = args[0]
    if cmd in {"h3-t2v", "h3-i2v", "h3-r2v", "h3-ia2v"}:
        from h3 import main as h3_main
        h3_main(args[1:], base_url=_resolve_base_url(cmd), dump=dump_only, mode=cmd)
        return
    opts = _parse_args(args[1:])

    # Route to the right comfy server based on command class. Lets bots
    # call t2v / i2v / ia2v without knowing the URL; lets t2i / i2i stay
    # on the flux server.
    global BASE, DUMP_ONLY
    BASE = _resolve_base_url(cmd)
    core.BASE = BASE
    DUMP_ONLY = dump_only

    output_dir  = Path(opts.get("output_dir", "outputs"))
    timeout     = int(opts.get("timeout", DEFAULT_TIMEOUTS.get(cmd, 600)))
    seed_raw    = opts.get("seed")
    seed        = seed_raw if "model_profile" in opts else int(seed_raw) if seed_raw else None
    notify      = opts.get("notify_target") or os.environ.get("OPENCLAW_NOTIFY_TARGET")
    caption_tpl = opts.get("caption_template")
    prompt      = opts.get("prompt", "")

    handler = HANDLERS.get(cmd)
    if handler is None:
        print(f"Unknown command: {cmd}\n{__doc__}"); sys.exit(1)

    if "model_profile" in opts:
        from ltx_profile import prepare, strict_upload
        wf, timeline = prepare(cmd, opts, seed, prompt, upload=strict_upload,
                               probe=_probe_frame_count, dump=dump_only)
        if timeline and opts.get("timeline_json"):
            Path(opts["timeline_json"]).write_text(json.dumps(timeline, indent=2))
    else:
        wf = handler(opts, seed, prompt)

    if dump_only:
        print(json.dumps(wf, indent=2))
        return

    prompt_id = _submit_and_wait(wf, output_dir, timeout, notify=notify,
                                 caption_template=caption_tpl,
                                 user_prompt=prompt, require_output="model_profile" in opts)

    # Save SRT writes the file server-side and returns its absolute path
    # as its STRING output. We capture it via ShowText and use the path's
    # basename + parent-folder to fetch the real SRT via /view. Order
    # matches post.py: [0]=plain transcript, [1]=segments SRT path,
    # [2]=words SRT path.
    if cmd == "stt" and prompt_id:
        import urllib.parse as up
        hist = json.loads(urllib.request.urlopen(
            f"{BASE}/history/{prompt_id}", timeout=15).read())
        entry = hist.get(prompt_id, {})
        captured = []
        for nid in sorted(entry.get("outputs", {}).keys(), key=int):
            nout = entry["outputs"][nid]
            if "text" in nout and isinstance(nout["text"], list):
                captured.extend([t for t in nout["text"] if isinstance(t, str)])
        pfx = opts.get("prefix", "transcript")
        output_dir.mkdir(parents=True, exist_ok=True)
        if captured:
            (output_dir / f"{pfx}.txt").write_text(captured[0])
            print(f"wrote: {output_dir / f'{pfx}.txt'} ({len(captured[0])} chars)")
        for srt_path in captured[1:]:
            fname = Path(srt_path.strip()).name
            subfolder = Path(srt_path.strip()).parent.name  # typically 'srt'
            url = f"{BASE}/view?filename={up.quote(fname)}&subfolder={up.quote(subfolder)}&type=output"
            try:
                with urllib.request.urlopen(url, timeout=15) as r:
                    if r.status == 200:
                        dest = output_dir / fname
                        dest.write_bytes(r.read())
                        print(f"fetched: {dest} ({dest.stat().st_size} bytes)")
            except Exception as e:
                print(f"[WARN] could not fetch {srt_path}: {e}", file=sys.stderr)

    # vconcat (fast / ffmpeg path): MergingVideoByPlenty + AddAudio write the
    # final file directly into the server's output dir. The ShowText sink
    # captures its path — fetch it here so the caller sees the mp4 locally.
    if cmd == "vconcat" and prompt_id and not opts.get("no_fast"):
        import urllib.parse as up
        hist = json.loads(urllib.request.urlopen(
            f"{BASE}/history/{prompt_id}", timeout=15).read())
        entry = hist.get(prompt_id, {})
        captured = []
        for nid in sorted(entry.get("outputs", {}).keys(), key=int):
            nout = entry["outputs"][nid]
            if "text" in nout and isinstance(nout["text"], list):
                captured.extend([t for t in nout["text"] if isinstance(t, str)])
        # The final file path is the LAST captured string (AddAudio wins
        # over MergingVideoByPlenty if audio was provided).
        if captured:
            final_path = Path(captured[-1].strip())
            fname = final_path.name
            subfolder = final_path.parent.name if final_path.parent.name != "output" else ""
            url = f"{BASE}/view?filename={up.quote(fname)}&subfolder={up.quote(subfolder)}&type=output"
            output_dir.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    if r.status == 200:
                        dest = output_dir / fname
                        dest.write_bytes(r.read())
                        print(f"asset_url: {url}")
                        print(f"saved: {dest} ({dest.stat().st_size // 1024} KB)")
            except Exception as e:
                print(f"[WARN] could not fetch {final_path}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
