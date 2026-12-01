"""Native edit contracts: lost reference branches or wrong formats change the edit."""
import importlib
import json

import pytest


def build(*args, **kwargs):
    return importlib.import_module("creative_comfy_graph.moss_image").moss_image_edit(*args, **kwargs)


def nodes(graph, kind):
    return [(key, node["inputs"]) for key,node in graph.items() if node["class_type"] == kind]


def test_edit_uses_the_native_lora_and_both_reference_conditionings():
    graph=build(["scene.png", "wardrobe.png"], "Change only the coat to red.", seed=0)
    assert nodes(graph,"CLIPLoader")[0][1]["type"] == "moss_image"
    model=nodes(graph,"UNETLoader")[0][1]
    assert model == {"unet_name":"moss_image_sft_int8_convrot.safetensors", "weight_dtype":"default"}
    lora_id,lora=nodes(graph,"LoraLoaderModelOnly")[0]
    assert lora["lora_name"] == "moss_image_edit_lora_rank_64_bf16.safetensors"
    assert lora["strength_model"] == 1.0
    slg_id,slg=nodes(graph,"SkipLayerGuidanceDiTSimple")[0]
    assert slg == {"model":[lora_id,0],"double_layers":"","single_layers":"22","start_percent":0.0,"end_percent":1.0}
    encoders=nodes(graph,"TextEncodeMOSSImageEdit")
    assert len(encoders)==2
    for _,encoder in encoders:
        assert encoder["edit_format"] == "Moss-Image-Edit"
        assert encoder["image_strength"] == 1.0
        assert graph[encoder["vae"][0]]["class_type"] == "VAELoader"
        for i,name in enumerate(["scene.png","wardrobe.png"]):
            scaled=graph[encoder[f"images.image_{i}"][0]]
            assert scaled["class_type"] == "ImageScaleToTotalPixels"
            assert scaled["inputs"]["resolution_steps"] == 16
            loaded=graph[scaled["inputs"]["image"][0]]
            assert loaded["inputs"]["image"] == name
    positive=next((key,e) for key,e in encoders if e["prompt"]=="Change only the coat to red.")
    negative=next((key,e) for key,e in encoders if e["prompt"]!="Change only the coat to red.")
    assert positive[1]["images.image_0"] == negative[1]["images.image_0"]
    sampler=nodes(graph,"KSampler")[0][1]
    assert sampler["model"] == [slg_id,0]
    assert sampler["positive"] == [positive[0],0] and sampler["negative"] == [negative[0],0]
    assert (sampler["seed"],sampler["steps"],sampler["cfg"],sampler["sampler_name"],sampler["scheduler"],sampler["denoise"]) == (0,30,4.0,"euler","normal",1.0)
    assert not nodes(graph,"ModelSamplingSD3"), "Native edit must not inherit the legacy HF plugin's timestep shift"


def test_default_canvas_comes_from_first_processed_reference():
    graph=build(["scene.png"],"Change the light.")
    size_id,size=nodes(graph,"GetImageSize")[0]
    assert graph[size["image"][0]]["class_type"] == "ImageScaleToTotalPixels"
    assert nodes(graph,"EmptyFlux2LatentImage")[0][1] == {"width":[size_id,0],"height":[size_id,1],"batch_size":1}


def test_1080p_canvas_does_not_rescale_reference_when_keep_is_requested():
    graph=build(["scene.png"],"Change the light.",width=1920,height=1088,reference_megapixels=None,
                unet_name="moss_image_sft_bf16.safetensors",negative_prompt="watermark",seed=2**64-1)
    assert not nodes(graph,"ImageScaleToTotalPixels")
    assert nodes(graph,"EmptyFlux2LatentImage")[0][1] == {"width":1920,"height":1088,"batch_size":1}
    assert nodes(graph,"UNETLoader")[0][1]["unet_name"] == "moss_image_sft_bf16.safetensors"
    for _,encoder in nodes(graph,"TextEncodeMOSSImageEdit"):
        assert graph[encoder["images.image_0"][0]]["class_type"] == "LoadImage"
    assert {e["prompt"] for _,e in nodes(graph,"TextEncodeMOSSImageEdit")} == {"Change the light.","watermark"}
    assert nodes(graph,"KSampler")[0][1]["seed"] == 2**64-1
    json.dumps(graph)


@pytest.mark.parametrize("references",[[],"image.png",[""],[None],["image.png"]*5])
def test_invalid_reference_inputs_are_rejected(references):
    with pytest.raises(ValueError):build(references,"Edit the image.")


@pytest.mark.parametrize("options",[
    {"seed":True},{"seed":-1},{"seed":2**64},{"steps":0},{"steps":10001},
    {"cfg":float("nan")},{"cfg":float("inf")},{"cfg":-1},{"cfg":101},
    {"width":1920},{"height":1088},{"width":1920,"height":1080},
    {"width":0,"height":1024},{"width":16385,"height":1024},
    {"reference_megapixels":0},{"reference_megapixels":float("nan")},
    {"image_strength":-1},{"image_strength":float("inf")},
])
def test_bad_native_sampling_and_sizing_inputs_fail_before_graph_emission(options):
    with pytest.raises(ValueError):build(["scene.png"],"Edit the image.",**options)


def test_four_reference_order_and_links_survive_json_serialization():
    graph=build(["frame.png","face.png","coat.png","prop.png"],"Use the ordered references.")
    assert [n["image"] for _,n in nodes(graph,"LoadImage")] == ["frame.png","face.png","coat.png","prop.png"]
    for node in graph.values():
        for value in node["inputs"].values():
            if isinstance(value,list):assert value[0] in graph
