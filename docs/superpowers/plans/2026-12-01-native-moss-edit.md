# Native MOSS Image Edit Implementation Plan

> Execute inline with the existing runtime owner; main owns graph/caller integration.

**Goal:** Native image-conditioned MOSS edits from the official ComfyUI workflow, available from the shared graph package and existing CLI.

**Architecture:** Reuse WorkflowGraph, installed native ComfyUI nodes and existing CLI upload/queue/transport. Runtime and model provisioning remain with Thor; no copied model loaders or new generation queue.

**Source Contract:** Official ComfyUI v0.43.0 node source and Comfy-Org/workflow_templates at 5f227639698c32ee93bd94ff0f507cb9cba8bc1e. User authorizes tested creative-skills improvements on main. No text-only comparison jobs.

## Task 1: Canonical Image Edit Graph

- [x] Write failing native-graph tests in comfy-graph/tests/test_moss_image.py: ordered 1-4 references reach both conditioning branches, correct Moss-Image-Edit format, SFT/edit LoRA/SLG22, sampler30/CFG4/Euler/normal, source-size default and independent explicit canvas, seed0, invalid inputs rejected.
- [x] Run tests and observe missing module failure.
- [x] Add comfy-graph/src/creative_comfy_graph/moss_image.py using the existing WorkflowGraph primitives and native dotted ports.
- [x] Capture upstream node/schema/template pins in public fixtures/docs; preserve license notices.
- [x] Run targeted tests; add the module and MOSS-IMAGE.md to distribution allowlists; accept wheel/sdist artifacts.

## Task 2: Existing CLI And Authoring Guidance

- [x] Add offline CLI tests proving moss-edit accepts local/managed references, JSON input, paired dimensions, seed0, and dump performs no upload/submission.
- [x] Add moss-edit dispatch to comfyui/scripts/comfy_graph.py with existing upload/submit code and explicit model overrides.
- [x] Update comfyui/SKILL.md and a native-MOSS prompting guide with version/weight requirements, image editing versus old HF generation, reference roles, 1080p sizing and model provenance.
- [ ] Run CLI/package regressions and a real native image-edit pilot before claiming serving success.

## Task 3: Integration And Delivery

- [ ] Run five matched image-input prompts at 1920x1088 in FLUX INT8/BF16, Qwen2.1 and native MOSS; retain crop1920x1080, receipts and timing/GPU traces.
- [ ] Review native outputs and comparison boards; retain failures without blind generation retries.
- [ ] Commit the scoped shared source, verify current upstream main, then fast-forward push tested changes to main. Retain previous tested pin for rollback and update the consumer's recorded pin after checks.
