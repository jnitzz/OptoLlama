import json
from argparse import Namespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from optollama.data.solar_coating_shards import (
    BINS, DZ, FORMAT, PAD, batch_conditions, coating_label, coherent_rat, family_id,
)
from optollama.evaluation.solar_coating import Coating, FixedCell, FixedCoreTMM, Layer, View
from scripts.train_fixed_core_shards import benchmark, train


def test_normal_incidence_coherent_batch_matches_reference():
    pytest.importorskip("tmm")
    wl = np.linspace(400, 870, 23)
    curves = np.stack((1.38 + 0 * wl, 2.2 + 0.06j + 0 * wl, 0.4 + 5.3j + 0 * wl))
    ids = np.array([[0, 1, 0, PAD], [0, 2, 1, PAD], [2, PAD, PAD, PAD]])
    ds = np.array([[60, 170, 45, 0], [25, 30, 65, 0], [10000, 0, 0, 0]])
    actual = coherent_rat(ids, ds, wl, curves)
    bank = {**{str(i): x for i, x in enumerate(curves)}, "air": np.ones_like(wl, complex)}
    for i, (row, thickness) in enumerate(zip(ids, ds, strict=True)):
        core = FixedCell(tuple(Layer(str(k), d) for k, d in zip(row, thickness, strict=True) if k != PAD))
        ref = FixedCoreTMM(core, wl, bank, (View("front"), View("rear")))
        np.testing.assert_allclose(actual[i], ref.evaluate().rat, atol=1e-10)
    assert not np.allclose(actual[1, 0, :, 0], actual[1, 1, :, 0])


def test_labeling_keeps_core_and_legal_balanced_coating_modes():
    ids = [0, 1, 2, 1, 0, 2]
    thickness = [80, 60, 7.5, 65, 35, 40]
    names = ["a", "b", "c"]
    modes, kinds = set(), set()
    for seed in range(100):
        source_ids, native_nm = (ids, thickness) if seed % 2 else ([0], [7.5])
        core, coating, fields, family, kind, mode = coating_label(source_ids, native_nm, names, np.random.default_rng(seed))
        source = list(zip(source_ids, native_nm, strict=True))
        assert any(source[i:i + len(core)] == core for i in range(len(source)))
        assert tuple(bool(side) for side in coating) == (bool(mode & 1), bool(mode & 2))
        assert sum(d for side in coating for _, d in side) <= BINS * DZ
        for side, field in zip(coating, fields, strict=True):
            assert len(side) <= 3
            assert all(20 <= d <= 180 and d % DZ == 0 for _, d in side)
            assert np.count_nonzero(field != PAD) == sum(d / DZ for _, d in side)
        assert family == family_id([names[x] for x, _ in reversed(core)])
        modes.add(mode)
        kinds.add(kind)
    assert modes == {0, 1, 2, 3} and kinds == {0, 1, 2}
    assert family_id(["a", "a", "b", "c"]) == family_id(["c", "b", "a"])


def test_coating_shard_batch_masks_ports_and_remaps_candidate_ids():
    wl = np.linspace(400, 870, 7)
    nk = np.stack((np.full(7, 1.5 + 0j), np.full(7, 2 + 0.1j)))
    fields = torch.full((2, 2, BINS), PAD, dtype=torch.uint8)
    fields[0, 0, :4] = 1
    rows = {"core_material": torch.tensor([[0, PAD], [1, 0]], dtype=torch.uint8),
            "core_nm": torch.tensor([[15.5, 0], [35, 20]]), "fields": fields,
            "rat": torch.tensor([[[[0.2, 0.1, 0.7]] * 7] * 2] * 2).half()}
    batch = batch_conditions(rows, wl, nk, points=8, candidates=4, device="cpu", rng=np.random.default_rng(42))
    assert batch["core_mask"].tolist() == [[True, True, True, False], [True] * 4]
    assert batch["core_geometry"][0, :3, 4].tolist() == [-1, 0, 1]
    assert batch["lengths"].tolist() == [[4, 0], [0, 0]]
    assert batch["fields"][0, 0, 4:].unique().tolist() == [4]
    mat = batch["fields"][0, 0, 0].item()
    torch.testing.assert_close(batch["candidate_nk"][0, mat, 0], torch.tensor([2., 0.1]))
    torch.testing.assert_close(batch["core_nk"][0, 2, 0], torch.tensor([1., 0.]))


def test_exact_mid_shard_resume(tmp_path):
    torch.set_num_threads(2)
    data = tmp_path / "dataset"
    data.mkdir()
    wl = np.linspace(400, 870, 9)
    nk = np.array([np.full(len(wl), 1.5 + 0j), np.full(len(wl), 2 + 0j)])
    plan = {"id": "test-plan", "format": FORMAT, "materials": ["a", "b"], "wavelength_nm": wl.tolist(),
            "nk": np.stack((nk.real, nk.imag), -1).tolist()}
    fields = torch.full((6, 2, BINS), PAD, dtype=torch.uint8)
    fields[:, 0, :4] = 1
    data_rows = {"core_material": torch.zeros((6, 1), dtype=torch.uint8), "core_nm": torch.arange(20., 26.)[:, None],
                 "fields": fields, "rat": torch.full((6, 2, len(wl), 3), 1 / 3, dtype=torch.float16)}
    parts = {}
    for split in ("train", "val", "test"):
        path = f"{split}.safetensors"
        parts[split] = [{"path": path, "rows": 6}]
        save_file(data_rows, data / path)
    manifest = {"format": FORMAT, "id": "test-manifest", "plan_id": plan["id"], "parts": parts,
                "rows": {s: 6 for s in parts}}
    for name, value in (("plan.json", plan), ("manifest.json", manifest)):
        (data / name).write_text(json.dumps(value), encoding="utf-8")
    defaults = dict(data=data, device="cpu", points=8, candidates=3, seed=4, width=16, blocks=1, heads=2,
                    slack=4, lr=0.0005, batch_size=2, length_weight=0.1, val_samples=4, validate_every_samples=100,
                    checkpoint_every_steps=1, epochs=1)
    direct, resumed = (tmp_path / name for name in ("direct", "resumed"))
    train(Namespace(**defaults, out=direct, resume=None, max_steps=0))
    train(Namespace(**defaults, out=resumed, resume=None, max_steps=1))
    ckpt = resumed / "progress.pt"
    assert torch.load(ckpt, weights_only=True)["state"]["offset"] == 2
    train(Namespace(**defaults, out=resumed, resume=ckpt, max_steps=0))
    a, b = (torch.load(path / "progress.pt", weights_only=True) for path in (direct, resumed))
    assert a["state"] == b["state"]
    for key in a["weights"]:
        torch.testing.assert_close(a["weights"][key], b["weights"][key], atol=0, rtol=0)


def test_benchmark_writes_invalid_proposal_counts(tmp_path, monkeypatch):
    pytest.importorskip("tmm")
    wl = np.linspace(400, 870, 5)
    nk = np.array([np.full(len(wl), 1.5 + 0j), np.full(len(wl), 2 + 0j)])
    plan = {"id": "test-plan", "format": FORMAT, "materials": ["a", "b"], "wavelength_nm": wl.tolist(),
            "nk": np.stack((nk.real, nk.imag), -1).tolist()}
    manifest = {"format": FORMAT, "id": "test-manifest", "plan_id": plan["id"],
                "parts": {"test": [{"path": "test.safetensors", "rows": 1}]}}
    for name, value in (("plan.json", plan), ("manifest.json", manifest)):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    save_file({"core_material": torch.tensor([[0]], dtype=torch.uint8), "core_nm": torch.tensor([[60.]]),
               "fields": torch.full((1, 2, BINS), PAD, dtype=torch.uint8),
               "rat": torch.full((1, 2, len(wl), 3), 1 / 3, dtype=torch.float16),
               "source_file": torch.tensor([2]), "source_row": torch.tensor([42])}, tmp_path / "test.safetensors")
    proposals = [Coating(), Coating(front=(Layer("a", 30),)), Coating(front=(Layer("a", 5),)),
                 Coating(front=(Layer("a", 160),), rear=(Layer("b", 160),))]
    monkeypatch.setattr("scripts.solar_coating.load_model", lambda args: (None, {"dataset_id": manifest["id"]}))
    monkeypatch.setattr("scripts.solar_coating.proposals_from_model", lambda *args: (proposals, 0.0))
    out = tmp_path / "held-out-optics.json"
    benchmark(Namespace(data=tmp_path, out=out, samples=1, seed=4, budget=2, mc=4, steps=4))
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["rows"][0]["source"] == "2:42"
    assert report["proposal_counts"] == {"empty": 1, "valid_nonempty": 1, "invalid_nonempty": 2,
                                         "over_layer_count": 0, "out_of_layer_thickness": 1, "over_total_thickness": 1}
