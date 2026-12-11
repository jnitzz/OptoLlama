import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from optollama.data.solar_coating import (
    _read_target, batch_conditions, coating_fields, decode_coating, load_cases, lock_core, validate_split,
)
from optollama.evaluation.solar_coating import Coating, FixedCoreTMM, Layer, View, load_nk, optimize_coatings, plain_seeds
from optollama.model.open_vocab_depth_field import OpenVocabularyDepthFieldConfig
from optollama.model.solar_coating_dfm import SolarCoatingDFM
from scripts.solar_coating import assign_pilot_splits, compare_search, proposal_seeds

pytest.importorskip("tmm")

DEMO = Path(__file__).resolve().parents[1] / "configs" / "solar_coating_demo.yaml"


@pytest.fixture(scope="module")
def cases():
    return load_cases(DEMO)


def test_native_lock_and_mixed_optics(cases):
    a, b, c, d = (Layer(s, n) for s, n in zip("abcd", (21.5, 33.25, 82.4, 97.9)))
    cell, coat = lock_core((a, b, c, d), 1, 3)
    assert cell.assembly(coat) == (a, b, c, d)
    assert coat.with_thicknesses([20, 45]).front == (replace(a, thickness_nm=20),)
    assert cell.layers == (b, c)
    demo = cases["demo-cell"]
    measured = demo.solver.evaluate(Coating((Layer("Low", 95),), (Layer("High", 83),)))
    np.testing.assert_allclose(measured.layer_absorption.sum(-1), measured.rat[..., 1], atol=1e-8)
    np.testing.assert_allclose(measured.active_absorption, measured.layer_absorption[..., 3], atol=1e-8)
    np.testing.assert_allclose(measured.rat[0, :, 2], measured.rat[1, :, 2], atol=1e-8)
    assert not np.allclose(measured.rat[0, :, 0], measured.rat[1, :, 0])
    assert cases["demo-effective"].solver.evaluate().active_absorption is None


def test_oblique_unpolarized_is_average_of_power_spectra(cases):
    base = cases["demo-cell"].solver
    solver = FixedCoreTMM(base.cell, base.wavelengths, base.nk, tuple(
        View("rear", 45, pol) for pol in ("s", "p", "unpolarized")
    ))
    result = solver.evaluate(Coating(rear=(Layer("Low", 65),)))
    assert not np.allclose(result.rat[0], result.rat[1])
    np.testing.assert_allclose(result.rat[2], result.rat[:2].mean(0))


def test_coating_only_search_respects_budget_and_improves(cases):
    easy = cases["demo-cell"]
    identity = easy.optical_identity()
    objective = easy.objective()
    ranked, calls, _ = optimize_coatings(objective, easy.limits, plain_seeds(easy.limits, "both", 4), mode="both", budget=24)
    assert calls <= 24
    best, error, feasible, _ = ranked[0]
    assert feasible and error < objective.score(objective.baseline)[0]
    assert best.front and best.rear
    assert easy.optical_identity() == identity
    assert easy.solver.cell.layers[0].thickness_nm == 700000
    assert easy.solver.cell.assembly(best)[len(best.front):-len(best.rear)] == easy.solver.cell.layers


def test_split_and_spectral_input_validation(cases, tmp_path):
    validate_split(cases.values())
    with pytest.raises(ValueError, match="leaks"):
        validate_split([cases["train-thin"], replace(cases["train-thin"], family="new", split="test")])
    nk = tmp_path / "nk.csv"
    nk.write_text("wavelength_nm,n,k\n400,1.4,0\n900,1.6,0.1\n", encoding="utf-8")
    np.testing.assert_allclose(load_nk("nk.csv", np.array([650]), tmp_path), [1.5 + 0.05j])
    with pytest.raises(ValueError, match="cover"):
        load_nk("nk.csv", np.array([375]), tmp_path)
    target = tmp_path / "target.csv"
    target.write_text("wavelength_nm,R,T\n400,,0.8\n500,0.1,0.85\n600,,0.9\n", encoding="utf-8")
    _, weights = _read_target(target, np.array([400, 450, 500, 550, 600]))
    assert weights[:, 0].tolist() == [0, 0, 1, 0, 0]
    assert weights[:, 2].tolist() == [1, 1, 1, 1, 1]


def test_legacy_proposal_orientation_and_budget(cases, tmp_path):
    source = tmp_path / "legacy.json"
    source.write_text(json.dumps({"samples": [{
        "mae": 0.0, "field_runs": [{"material": "Low", "thickness_nm": 85},
                                  {"material": "High", "thickness_nm": 30}],
    }]}), encoding="utf-8")
    front, = proposal_seeds([source], "front", "incident-first")
    rear, = proposal_seeds([source], "rear", "incident-first")
    assert front.front == rear.rear[::-1]
    demo = cases["demo-cell"]
    assert demo.limits.allows(front) is True
    _, calls, _ = optimize_coatings(demo.objective(), demo.limits, [front], mode="front", budget=1)
    assert calls == 1


def test_pilot_keeps_all_examples_from_a_core_family_in_one_split():
    rows = [{"family": str(i)} for i in range(20) for _ in range(2)]
    assign_pilot_splits(rows)
    assert {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")} == {
        "train": 28, "val": 6, "test": 6,
    }
    assert all(rows[i]["split"] == rows[i + 1]["split"] for i in range(0, len(rows), 2))


def test_pilot_search_uses_same_cap_and_plain_fallback(cases):
    case = cases["demo-cell"]
    report = compare_search(case, case.objective(), ([Coating()], 0.125), seed=4, budget=6)
    a, b = report["plain"], report["model_seeded"]
    assert a["tmm_calls"] == b["tmm_calls"] <= 6
    assert a["score"] == b["score"]
    assert a["coating"] == b["coating"]
    assert b["seconds"] >= 0.125


def test_candidate_round_trip_and_joint_model(cases):
    torch.manual_seed(4)
    torch.set_num_threads(2)
    case = cases["demo-cell"]
    pair = Coating((Layer("Low", 25), Layer("High", 30)), ())
    labels, lengths = coating_fields(pair, ("Low", "High"), 16, 3, 5)
    assert lengths.tolist() == [11, 0]
    assert decode_coating(torch.from_numpy(labels), ("Low", "High"), 3, 5) == pair
    front_only = replace(case, limits=replace(case.limits, enabled=(True, False)))
    target = case.solver.evaluate(pair).rat
    batch, banks = batch_conditions([(front_only, target, np.ones_like(target), pair)], points=12, candidates=3,
                                    bins=16, dz=5, device="cpu")
    config = OpenVocabularyDepthFieldConfig(
        spectrum_shape=(6, 12), depth_bins=16, depth_patch_size=4, max_candidates=3,
        d_model=32, n_blocks=1, n_heads=4, spectrum_encoder_heads=4, spectrum_encoder_blocks=1,
        candidate_cross_attention=True, query_spectrum=True,
    )
    model = SolarCoatingDFM(config, 4)
    terms = model.loss(batch)
    assert terms["rear_false_void_rate"] == 0
    loss = terms["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert model.core_geometry.weight.grad.abs().sum() > 0
    assert model.view_fusion[0].weight.grad.abs().sum() > 0

    model.eval()
    with torch.no_grad():
        enc = model.conditions(batch)
        hints = batch["lengths"]
        cap = model._capacity(hints, batch["enabled"], batch["cap"])
        fields = batch["fields"].clone()
        logits = model._joint_denoise(fields, hints, cap, torch.ones(1), batch["enabled"], enc,
                                      batch["candidate_mask"], batch["core_mask"])
        fields[:, 1] = 0
        other = model._joint_denoise(fields, hints, cap, torch.ones(1), batch["enabled"], enc,
                                     batch["candidate_mask"], batch["core_mask"])
        torch.testing.assert_close(logits[:, 0], other[:, 0])
        enabled = torch.ones_like(batch["enabled"])
        both_hints = torch.tensor([[10, 10]])
        both_cap = model._capacity(both_hints, enabled, batch["cap"])
        joint = model._joint_denoise(fields, both_hints, both_cap, torch.ones(1), enabled, enc,
                                     batch["candidate_mask"], batch["core_mask"])
        fields[:, 1] = 1
        changed = model._joint_denoise(fields, both_hints, both_cap, torch.ones(1), enabled, enc,
                                       batch["candidate_mask"], batch["core_mask"])
        assert not torch.allclose(joint[0, :1, :8, :2], changed[0, :1, :8, :2])
    samples = model.generate(batch, steps=3, generator=torch.Generator().manual_seed(4))
    repeat = model.generate(batch, steps=3, generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(samples, repeat)
    assert torch.all(samples[:, 1] == model.void_id)
    assert decode_coating(samples[0], banks[0], model.void_id, 5).rear == ()
