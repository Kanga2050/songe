"""Check the hardware harness bootstrap through a real, paused Songe service.

The embedded prefix is generated from the exact staged bootstrap. Only its
filesystem roots and listen port are relocated. The owned executable is made
unavailable so this test never starts a real model, even on an equipped pod.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux hardware harness")

BOOTSTRAP_SOURCE = 'import json,sys\nfrom pathlib import Path\nfrom dataclasses import asdict\nassert sys.platform==\'linux\'and Path(\'/root/CX_REMOTE\').exists()\nfrom songe.config import Config\nfrom songe.log import Store\nfrom songe.models import registry\nroot=Path(\'/root/.local/share/songe\');root.mkdir(parents=True,exist_ok=True)\nassert not(root/\'experience.sqlite3\').exists()\nm=\'/root/models/Qwen3.8-27B-NF4\';public=\'songe/Qwen3.8-27B-NF4\'\ncmd=[\'/root/vllm-venv/bin/python3\',\'/root/vllm-venv/bin/vllm\',\'serve\',m,\'--host\',\'127.0.0.1\',\'--port\',\'8000\',\'--gpu-memory-utilization\',\'0.90\',\'--max-model-len\',\'32768\',\'--max-num-seqs\',\'8\',\'--max-num-batched-tokens\',\'8192\',\'--enable-lora\',\'--max-lora-rank\',\'64\',\'--max-loras\',\'2\',\'--enable-auto-tool-choice\',\'--tool-call-parser\',\'qwen3_xml\',\'--reasoning-parser\',\'qwen3\',\'--default-chat-template-kwargs\',\'{"enable_thinking": false}\',\'--quantization\',\'bitsandbytes\',\'--load-format\',\'bitsandbytes\']\ncfg=Config(model=m,public_model=public,base_identifier=m,exposed_models=[public],upstream=\'vllm\',upstream_url=\'http://127.0.0.1:8000/v1\',upstream_timeout=900,server_command=cmd,server_owned=True,replace_loaded_model=True,artifact_kind=\'peft-adapter\',model_ref=dict(upstream=\'vllm\',serving_id=m,format=\'safetensors\',path=m,architecture=\'qwen3_5\'),torch_options=dict(optimizer=\'paged_adamw_8bit\',embedding_on_host=\'on\',offload_activations=\'on\'),token_chunk=32,rank=16,learning_rate=1e-4,passes=4,accumulation=4,practice_per_signal=24,practice_kept=16,practice_written_max=48,practice_contrast=8,practice_seconds=3600,response_tokens=384,forced_tokens=384,forced_target_loss=True,hindsight_tokens=512,teacher_chunk=512,slice_limit=512,retention_weight=4.0,contrast_kl_only=True,teacher_top_k=0,preservation_replay=8)\ncfg.save(root);inst=Store(root);from songe.models import ModelRef\nrow=registry.register(cfg,inst,m,ModelRef(\'vllm\',m,\'safetensors\',Path(m),\'qwen3_5\'));registry.set_learning(inst,m,\'new\');registry.set_auto_dream(inst,m,False);inst.set(\'paused\',True)\nassert not inst.scoped(m).get(\'experience_watermark\')\nwith inst.connect()as db:initial_counts={table:db.execute(\'select count(*) from \'+table).fetchone()[0]for table in (\'exchanges\',\'signals\',\'practice\',\'nights\')}\nassert not any(initial_counts.values()),initial_counts\nk=Path(\'/workspace/keep/cx33\');(k/\'initial-config.json\').write_text(json.dumps(asdict(cfg),indent=2));(k/\'empty-learner.json\').write_text(json.dumps(dict(models=registry.entries(inst),version=inst.scoped(m).version(),initial_counts=initial_counts),indent=2,default=str))\n'


def initialize(tmp_path, port, *, scoped=False):
    root = tmp_path / "songe"
    keep = tmp_path / "keep"
    keep.mkdir()
    model = tmp_path / "Qwen3.8-27B-NF4"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]
    }), encoding="utf-8")
    source = BOOTSTRAP_SOURCE.replace(
        "assert sys.platform=='linux'and Path('/root/CX_REMOTE').exists()", "assert sys.platform=='linux'"
    ).replace("/root/.local/share/songe", str(root)).replace(
        "/root/models/Qwen3.8-27B-NF4", str(model)
    ).replace("/workspace/keep/cx33", str(keep)).replace(
        "cfg.save(root);inst=Store(root)", "cfg.port=port;cfg.save(root);inst=Store(root)"
    )
    # CI has no vLLM executable. Preserve that same model-free boundary on a
    # rented GPU, where the production executable otherwise exists and starts
    # a cold runtime before binding HTTP.
    source = source.replace("/root/vllm-venv/bin/python3", str(tmp_path / "no-runtime" / "python"))
    if scoped:
        source = source.replace("cfg=Config(model=m,", "cfg=Config(model_key=m,model=m,")
    exec(compile(source, "staged-bootstrap", "exec"), {"port": port})
    return root, keep


def test_installation_bootstrap_serves_its_fresh_paused_learner(tmp_path, unused_tcp_port):
    root, keep = initialize(tmp_path, unused_tcp_port)
    assert (root / "config.toml").is_file()
    proof = json.loads((keep / "empty-learner.json").read_text(encoding="utf-8"))
    assert proof["initial_counts"] == {"exchanges": 0, "signals": 0, "practice": 0, "nights": 0}
    assert proof["version"]["kind"] == "base"
    process = subprocess.Popen(
        [sys.executable, "-m", "songe", "--data-dir", str(root), "serve"],
        env=os.environ | {"SONGE_DATA_DIR": str(root)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if process.poll() is not None:
                pytest.fail(process.communicate()[0])
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{unused_tcp_port}/api/state", timeout=1
                ) as reply:
                    state = json.load(reply)
                assert state["models"]
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.1)
        else:
            process.terminate()
            output, _ = process.communicate(timeout=10)
            pytest.fail("The staged installation did not start Songe within 90s:\n" + output)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate(timeout=5)


def test_a_scoped_save_alone_does_not_initialize_the_installation(tmp_path, unused_tcp_port):
    root, _ = initialize(tmp_path, unused_tcp_port, scoped=True)
    assert not (root / "config.toml").exists()
