"""Match the planner against measured tensor payloads and boundary cases."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from torch_gpu.capacity import MIB, cache_bytes, choose, payload, projection_bytes

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def cfg(big=False):
    layers, h, m, heads = (48, 5120, 13824, 8) if big else (28, 3584, 18944, 4)
    return SimpleNamespace(
        layers=layers,
        hidden=h,
        intermediate=m,
        kv_heads=heads,
        head_dim=128,
        vocab=152064,
        awq=True,
        tied=False,
        max_context=32768,
    )


@pytest.mark.parametrize(
    "file", ["resident-7b", "staged-7b", "staging-14b", "window-7b-confirm", "gather-7b-confirm"]
)
def test_planned_bytes_equal_allocated_tensors(file):
    v = json.loads((ROOT / (file + ".json")).read_text())
    c = cfg(v["layers"] == 48)
    p = payload(
        c,
        context=512,
        kv_bytes=cache_bytes(c, v.get("pages", 64), 16, v["kv"]),
        head=v["head"],
        resident=v["resident"],
        compact=v.get("compact_metadata", False),
    )
    assert p.weights == v["weights_mib"] * MIB
    assert p.kv == v["cache_mib"] * MIB
    assert p.rotary == 512 * 128 * 4
    assert p.per_pass_upload * 16 == v["trials"][0]["projection_upload_bytes"] + v["trials"][0].get(
        "vocabulary_upload_bytes", 0
    )
    assert p.gpu_payload <= v["trials"][0]["allocated_mib"] * MIB


@pytest.mark.parametrize("arm", ["bounded", "control", "torch"])
def test_precision_payload_on_measured_profiles(arm):
    v = json.loads((ROOT / "direct" / f"direct-7b-wave-{arm}-6.json").read_text())["settings"]
    c = cfg()
    p = payload(
        c,
        context=2560,
        kv_bytes=cache_bytes(c, 160, 16, v["kv"]),
        head=v["head"],
        resident=28,
        compact=False,
    )
    assert p.weights == v["device_weights"] and p.pinned == v["host_head_bytes"]
    assert p.kv == v["paged_kv_bytes"]


def test_capacity_boundaries_and_history_independence():
    large = cfg(True)
    assert (projection_bytes(large, False) - projection_bytes(large, True)) * 48 == 147.65625 * MIB
    options = dict(
        context=512,
        kv_bytes=99 * MIB,
        head="auto",
        compact=False,
        archive=0,
        free_gpu=7200 * MIB,
        free_commit=9000 * MIB,
        reserve_gpu=512 * MIB,
        reserve_host=1024 * MIB,
    )
    a = choose(large, **options)
    assert a.head == "windowed" and a.resident_layers == 48
    b = choose(large, **{**options, "free_gpu": 5500 * MIB})
    assert b.resident_layers < a.resident_layers and b.gpu_payload + 512 * MIB <= 5500 * MIB
    c = choose(large, **{**options, "free_commit": 6100 * MIB})
    assert c.gpu_payload + c.pinned + 1536 * MIB <= 6100 * MIB and c.kv == a.kv
    assert choose(large, **{**options, "free_commit": None}).gpu_payload <= 6688 * MIB
    with pytest.raises(MemoryError):
        choose(large, **{**options, "free_gpu": 500 * MIB})
    with pytest.raises(ValueError):
        choose(large, **{**options, "registered": True, "head": "windowed"})


def test_body_bank_counts_and_no_false_savings():
    c = cfg()
    plans = [
        payload(c, head="gather", context=256, kv_bytes=0, resident=r, compact=True)
        for r in [28, 27, 26, 25]
    ]
    assert len({p.weights for p in plans[:3]}) == 1
    assert all(p.per_pass_upload == 0 for p in plans[:3])
    assert plans[-1].weights < plans[0].weights and plans[-1].per_pass_upload > 0
    assert plans[-1].scratch_file == 3 * projection_bytes(c, True)
    assert plans[-1].pinned == 2 * projection_bytes(c, True)
