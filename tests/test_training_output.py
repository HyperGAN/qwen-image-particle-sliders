import json
import shutil

import pytest

from qwen_image_sliders import train as trainer
from qwen_image_sliders.contracts import file_digest
from qwen_image_sliders.teachers import load_prompts
from qwen_image_sliders.tiny import TinyRuntime


def artifact_digests(out):
    return {path.name: file_digest(path) for path in out.iterdir() if not path.name.startswith(".")}


def test_cli_refuses_prior_output_before_loading_native_model(tmp_path, monkeypatch):
    log = tmp_path / "train.jsonl"
    log.write_text('{"step":1}\n')
    monkeypatch.setattr("qwen_image_sliders.runtime.Runtime", lambda *a, **kw: pytest.fail("loaded a model"))
    with pytest.raises(FileExistsError, match="already exists"):
        trainer.main(["--model-dir", "missing", "--outdir", str(tmp_path)])
    assert log.read_text() == '{"step":1}\n'


def test_resume_preserves_newer_artifacts_and_accurate_log(tmp_path):
    rows = load_prompts()
    run = tmp_path / "run"
    checkpoint = run / "training.pt"
    trainer.train(TinyRuntime(), rows, run, steps=4, stop_after=1)
    stale = tmp_path / "stale.pt"
    shutil.copyfile(checkpoint, stale)
    trainer.train(TinyRuntime(), rows, run, steps=4, stop_after=2, resume=checkpoint)
    before = artifact_digests(run)
    with pytest.raises(ValueError, match="different checkpoint"):
        trainer.train(TinyRuntime(), rows, run, steps=4, resume=stale)
    assert artifact_digests(run) == before

    with (run / "train.jsonl").open("a") as stream:
        stream.write('{"step":3}\n')
    before = artifact_digests(run)
    with pytest.raises(ValueError, match="log or receipt"):
        trainer.train(TinyRuntime(), rows, run, steps=4, resume=checkpoint)
    assert artifact_digests(run) == before

    fork = tmp_path / "fork"
    trainer.train(TinyRuntime(), rows, fork, steps=4, stop_after=3, resume=checkpoint)
    trainer.train(TinyRuntime(), rows, fork, steps=4, resume=fork / "training.pt")
    assert [json.loads(line)["step"] for line in (fork / "train.jsonl").read_text().splitlines()] == [3, 4]
    assert json.loads((fork / "run.json").read_text())["first_logged_step"] == 3
    assert artifact_digests(run) == before


def test_final_checkpoint_recovers_export_after_interrupted_write(tmp_path, monkeypatch):
    rows = load_prompts()
    source, recovered = tmp_path / "source", tmp_path / "recovered"
    with monkeypatch.context() as patch:

        def fail_export(*args, **kwargs):
            raise OSError("interrupted export")

        patch.setattr(trainer, "save_adapter", fail_export)
        with pytest.raises(OSError, match="interrupted export"):
            trainer.train(TinyRuntime(), rows, source, steps=1)
    checkpoint = source / "training.pt"
    assert checkpoint.is_file() and not (source / "run.json").exists()

    def no_update(*args, **kwargs):
        pytest.fail("a completed checkpoint must recover without an optimizer update")

    monkeypatch.setattr(trainer, "step_context", no_update)
    result = trainer.train(TinyRuntime(), rows, recovered, steps=1, resume=checkpoint)
    assert result["training"]["completed_steps"] == 1
    assert (recovered / "adapter.safetensors").is_file()
    assert (recovered / "train.jsonl").read_text() == ""
    receipt = json.loads((recovered / "run.json").read_text())
    assert receipt["first_logged_step"] is None and receipt["last"] is None
