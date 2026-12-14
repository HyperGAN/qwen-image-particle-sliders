"""Audit complete paired workloads, including reconstruction of the saved slider."""

import hashlib
import json
from pathlib import Path
from statistics import mean

import pytest


DATA = json.loads((Path(__file__).parents[1] / "docs/local-image-boxes.json").read_text())


def test_identity_and_scenes():
    assert DATA["model"] == "qwen-image"
    assert DATA["revision"] == "d26bb61231c349cf6b7896fa83353113880e1ba3"
    assert DATA["precision"] == "bfloat16"
    assert DATA["schema"] == "particle-slider-local-image-v1"
    assert DATA["panels"] and DATA["trials"]
    for digest, panel in DATA["panels"].items():
        payload = json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(payload).hexdigest() == digest
        train = {v for row in panel["training"] for v in row.values()}
        held = {prompt for prompt, seed in panel["held"]}
        assert len(train) == 8 and len(held) == 3 and not train & held


@pytest.mark.parametrize("t", DATA["trials"], ids=lambda t: t["run"])
def test_paired_trial(t):
    panel = DATA["panels"][t["panel"]]
    limits, peaks, times = t["limits"], t["peaks"], t["times"]
    assert limits["swap_bytes"] == 0
    assert limits["physical_device"] == "NVIDIA RTX A6000"
    assert 0 < peaks["scope_peak_mib"] <= limits["scope_limit_gib"] * 1024
    assert 0 < peaks["fit_reserved_mib"] <= limits["torch_cap_mib"]
    assert 0 < peaks["replay_reserved_mib"] <= limits["torch_cap_mib"]
    assert peaks["gpu_sampled_mib"] > 0
    assert 0 < times["ready_s"] <= times["prep_s"] < times["first_s"]
    assert times["first_s"] < times["prep_s"] + times["fit_and_export_s"]
    assert all(times[k] > 0 for k in ("reopen_s", "control_s", "active_s"))
    assert sum(times[k] for k in ("reopen_s", "control_s", "active_s")) <= times["replay_s"] + 0.002
    total = sum(times[k] for k in ("prep_s", "fit_and_export_s", "replay_s"))
    assert times["active_worker_s"] == pytest.approx(total, abs=0.002)
    assert len(bytes.fromhex(t["raw_sha256"])) == 32
    assert t["formulation"] == "particle-joint2-r16-v1"
    assert [row["seed"] for row in t["held"]] == [s for p, s in panel["held"]]
    for row in t["held"]:
        control, active = row["control"], row["active"]
        assert control["strength"] == 0 and active["strength"] == 1
        assert row["unloaded_sha256"] == control["pixels_sha256"]
        assert active["pixels_sha256"] != control["pixels_sha256"]
        assert control["relative_drop_pct"] == 0
    if "external_replay" in t:
        replay = t["external_replay"]
        assert replay["raw_sha256"] == t["raw_sha256"] and replay["elapsed_s"] > 0
        assert replay["pairs"] == [
            {key: row[key]["pixels_sha256"] for key in ("control", "active")}
            for row in t["held"]
        ]


def test_exported_preview_and_fresh_load_agree():
    verified = [t for t in DATA["trials"] if "external_replay" in t]
    assert verified
    for trial in verified:
        assert trial["mode"] == "resident"
        active = [pair["active"] for pair in trial["held"]]
        assert all(r["relative_drop_pct"] > 0 for r in active)
        assert mean(r["relative_drop_pct"] for r in active) >= 5
        assert mean(r["image_cosine"] for r in active) >= 0.90
        for mode in ("control", "active"):
            assert mean(r[mode]["subject_clip"] for r in trial["held"]) >= 0.28
