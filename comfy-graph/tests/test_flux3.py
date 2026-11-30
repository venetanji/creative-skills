"""FLUX.3 model, precision, V3-port and seed contracts from a qualified native run."""
import json
from pathlib import Path

import pytest

from creative_comfy_graph.flux3 import (
    DISTILLED_BF16_MODEL,
    DISTILLED_INT8_MODEL,
    flux3_multi_reference_edit,
    flux3_text_to_image,
)


def nodes(graph, kind):
    return [(node_id, node["inputs"]) for node_id, node in graph.items() if node["class_type"] == kind]


@pytest.mark.parametrize("model", [DISTILLED_BF16_MODEL, DISTILLED_INT8_MODEL])
def test_precision_changes_only_the_requested_checkpoint(model):
    graph = flux3_text_to_image("The complete effective caption.", seed=0, unet_name=model)
    assert nodes(graph, "UNETLoader")[0][1] == {"unet_name": model, "weight_dtype": "default"}
    assert nodes(graph, "CLIPLoader")[0][1]["type"] == "flux3"
    sampler = nodes(graph, "KSampler")[0][1]
    assert (sampler["seed"], sampler["steps"], sampler["cfg"]) == (0, 16, 1.0)
    assert (sampler["sampler_name"], sampler["scheduler"]) == ("euler", "simple")
    assert nodes(graph, "CLIPTextEncode")[0][1]["text"] == "The complete effective caption."
    assert not nodes(graph, "TextGenerateV2")


def test_ordered_references_use_flat_native_v3_ports_on_both_conditionings():
    graph = flux3_multi_reference_edit(["subject.png", "wardrobe.png"], "Caption with <ref_image_0> and <ref_image_1>.")
    schema = json.loads((Path(__file__).parent / "fixtures" / "flux3_native_schema.json").read_text())
    reference_id, inputs = nodes(graph, "ReferenceMultiLatent")[0]
    assert inputs["resolution"] in [option["key"] for option in schema["ReferenceMultiLatent"]["input"]["required"]["resolution"][1]["options"]]
    assert inputs["resolution"] == "resize"
    assert inputs["resolution.megapixels"] == 1.0
    for index, name in enumerate(("subject.png", "wardrobe.png")):
        link = inputs[f"images.image{index}"]
        assert graph[link[0]]["class_type"] == "LoadImage"
        assert graph[link[0]]["inputs"]["image"] == name
    assert "images" not in inputs
    assert nodes(graph, "KSampler")[0][1]["positive"] == [reference_id, 0]
    assert nodes(graph, "KSampler")[0][1]["negative"] == [reference_id, 1]
    assert nodes(graph, "KSampler")[0][1]["latent_image"] == [reference_id, 2]


def test_keep_resolution_and_explicit_canvas_are_separate_controls():
    graph = flux3_multi_reference_edit(["ref.png"], "Caption", reference_megapixels=None, width=768, height=1024)
    reference = nodes(graph, "ReferenceMultiLatent")[0][1]
    assert reference["resolution"] == "keep resolution"
    assert "resolution.megapixels" not in reference
    latent_id, canvas = nodes(graph, "EmptyFlux2LatentImage")[0]
    assert canvas == {"width": 768, "height": 1024, "batch_size": 1}
    assert nodes(graph, "KSampler")[0][1]["latent_image"] == [latent_id, 0]


@pytest.mark.parametrize("builder,args", [
    (flux3_text_to_image, ("Caption",)),
    (flux3_multi_reference_edit, (["ref.png"], "Caption")),
])
@pytest.mark.parametrize("kwargs", [
    {"seed": True}, {"seed": -1}, {"seed": 2**64}, {"seed": 1.5},
    {"steps": 0}, {"steps": 10001}, {"cfg": float("nan")}, {"cfg": float("inf")},
    {"cfg": -1}, {"width": 15, "height": 1024}, {"width": 1024, "height": 16385},
])
def test_rejects_inputs_outside_captured_native_bounds(builder, args, kwargs):
    with pytest.raises(ValueError):
        builder(*args, **kwargs)


@pytest.mark.parametrize("references", [[], "ref.png", [""], [None], ["ref.png"] * 101])
def test_bad_reference_shapes_are_rejected_before_graph_emission(references):
    with pytest.raises(ValueError):
        flux3_multi_reference_edit(references, "Caption")


def test_missing_canvas_dimension_and_invalid_reference_resolution_are_rejected():
    for kwargs in ({"width": 1024}, {"height": 1024}, {"reference_megapixels": float("nan")},
                   {"reference_megapixels": 0}, {"reference_megapixels": 17}):
        with pytest.raises(ValueError):
            flux3_multi_reference_edit(["ref.png"], "Caption", **kwargs)


def test_no_model_specific_recommended_step_or_reference_count_is_forced():
    graph = flux3_multi_reference_edit(["ref.png"] * 11, "Caption", steps=24, cfg=2.5)
    assert len(nodes(graph, "LoadImage")) == 11
    assert nodes(graph, "KSampler")[0][1]["steps"] == 24


def test_graphs_are_json_serializable_with_resolvable_links_and_shared_overrides():
    graph = flux3_text_to_image("Caption", width=768, height=512, seed=2**64 - 1,
                               clip_name="encoder.safetensors", vae_name="vae.safetensors", batch_size=2)
    json.dumps(graph)
    assert nodes(graph, "CLIPLoader")[0][1]["clip_name"] == "encoder.safetensors"
    assert nodes(graph, "VAELoader")[0][1]["vae_name"] == "vae.safetensors"
    assert nodes(graph, "EmptyFlux2LatentImage")[0][1] == {"width": 768, "height": 512, "batch_size": 2}
    for node in graph.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in graph


def test_native_fixture_contains_only_public_sample_image_choices():
    schema = json.loads((Path(__file__).parent / "fixtures" / "flux3_native_schema.json").read_text())
    assert schema["LoadImage"]["input"]["required"]["image"][0] == [
        "fashion_portrait_blue_silk_gown_vis.png", "woman_gold_earring_teal_top_portrait.png",
    ]
