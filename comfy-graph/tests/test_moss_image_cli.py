"""Exercise real offline dispatch, including JSON input and invalid reference counts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


def run_cli(legacy_dir,*args):
    return subprocess.run([sys.executable,str(legacy_dir/"comfy_graph.py"),"dump","moss-edit",*args],
                          text=True,capture_output=True,env={**os.environ,"COMFY_URL":"http://127.0.0.1:1"})


def test_dump_uses_references_and_seed_zero_without_uploading_local_files(legacy_dir,tmp_path):
    source=tmp_path/"input.png";source.write_bytes(b"Deliberately not an image: dump must not read or upload it")
    result=run_cli(legacy_dir,"--image",str(source),"--prompt","Change only the light.","--seed","0",
                   "--width","1920","--height","1088","--keep-reference-resolution")
    assert result.returncode==0,result.stderr
    graph=json.loads(result.stdout)
    kinds=[node["class_type"] for node in graph.values()]
    assert "TextEncodeMOSSImageEdit" in kinds and "ImageScaleToTotalPixels" not in kinds
    assert next(n["inputs"]["image"] for n in graph.values() if n["class_type"]=="LoadImage") == str(source)
    assert next(n["inputs"]["seed"] for n in graph.values() if n["class_type"]=="KSampler") == 0


def test_json_input_and_repeated_images_keep_reference_order(legacy_dir,tmp_path):
    spec=tmp_path/"job.json";spec.write_text(json.dumps({"image":["one.png","two.png"],"prompt":"Change the coat.","seed":0}))
    result=run_cli(legacy_dir,"--input-json",str(spec),"--steps","32")
    assert result.returncode==0,result.stderr
    graph=json.loads(result.stdout)
    assert [n["inputs"]["image"] for n in graph.values() if n["class_type"]=="LoadImage"] == ["one.png","two.png"]
    assert next(n["inputs"]["steps"] for n in graph.values() if n["class_type"]=="KSampler")==32


@pytest.mark.parametrize("count",[3,4])
def test_three_and_four_repeated_image_flags_keep_every_reference(legacy_dir,count):
    names=[f"reference-{i}.png" for i in range(count)]
    args=[part for name in names for part in ("--image",name)]
    result=run_cli(legacy_dir,"--prompt","Change only the light.",*args)
    assert result.returncode==0,result.stderr
    graph=json.loads(result.stdout)
    assert [n["inputs"]["image"] for n in graph.values() if n["class_type"]=="LoadImage"]==names


def test_five_repeated_image_flags_reject_a_valid_prompt_before_network(legacy_dir):
    result=run_cli(legacy_dir,"--prompt","Change only the light.",
                   *[part for i in range(5) for part in ("--image",f"reference-{i}.png")])
    assert result.returncode!=0
    assert "one to four" in result.stderr


def test_failed_reference_upload_never_submits_a_generation(legacy_dir,tmp_path):
    posts=[]
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200);self.end_headers()
            self.wfile.write(b'{"queue_running":[],"queue_pending":[]}')
        def do_POST(self):
            posts.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length","0")))
            self.send_response(500 if self.path=="/upload/image" else 400);self.end_headers()
            self.wfile.write(b'{"error":"deliberate test rejection"}')
        def log_message(self,*args):
            pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    source=tmp_path/"local.png";source.write_bytes(b"local reference bytes")
    try:
        result=subprocess.run([sys.executable,str(legacy_dir/"comfy_graph.py"),"moss-edit",
            "--image",str(source),"--prompt","Change only the light.","--output-dir",str(tmp_path/"out")],
            text=True,capture_output=True,timeout=15,
            env={**os.environ,"COMFY_URL_FLUX":f"http://127.0.0.1:{server.server_port}"})
    finally:
        server.shutdown();server.server_close();worker.join()
    assert result.returncode!=0
    assert posts==["/upload/image"],(posts,result.stderr)


@pytest.mark.parametrize("args",[("--prompt","Edit."),("--image","one.png","--width","1920"),
                                  ("--prompt","Edit.","--image","a","--image","b","--image","c","--image","d","--image","e")])
def test_bad_cli_inputs_fail_without_network(legacy_dir,args):
    result=run_cli(legacy_dir,*args)
    assert result.returncode!=0
    assert "urlopen" not in result.stderr and "Connection refused" not in result.stderr
