from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from optollama.data.anchored_design_briefs import COATINGS, TASKS, design_example, task_name
from optollama.data.anchored_design_shards import ShardedDesignData, build_task, finalize, make_plan
from optollama.data.solar_coating_shards import family_split
from scripts.anchored_design import build, read_checkpoint, train


@pytest.fixture
def brief_plan(tmp_path):
    root = Path(__file__).resolve().parents[1]
    conf = yaml.safe_load((root / "configs/anchored_depth_field_03.yaml").read_text())
    conf["model"].update(d_model=32, n_blocks=1, spectrum_encoder_blocks=1, spectrum_shape=[2, 16])
    conf["pilot"]["wavelength_points"] = 16
    for i, name in enumerate((*COATINGS, "ITO", "Si")):
        n = 1.33 + .15 * i
        k = .08 if name in ("ITO", "Si") else 0
        (tmp_path / f"{name}.csv").write_text(f"nm,n,k\n400,{n},{k}\n1100,{n},{k}\n")
    plan = make_plan(tmp_path, conf, 20, 20, 20, materials_dir=tmp_path)
    return conf, plan


def test_engineering_witnesses_and_improvements(brief_plan):
    pytest.importorskip("tmm")
    _, plan = brief_plan
    settings = plan["settings"]
    for i in range(20):
        kind = task_name(i, "train", settings)
        if kind == "reconstruction":
            continue
        e = design_example(i, "train", settings, plan["material_grid"])
        r = e.recipe
        assert family_split(int(e.family.split("-")[1])) == "train"
        assert not any(e.fields[j] for j in r.closed_gaps)
        assert sum(map(len, e.fields)) <= r.budget_bins
        assert 0 < sum(v is not None for v in r.goals[0].values) < len(r.wavelengths)
        stack = r.assemble(e.fields, e.anchor_nm)
        score, rows = r.score(stack, r.optics(stack))
        assert score < 1e-6 and not any(g["violated"] for g in rows)
        if kind == "partial":
            continue
        assert any(d.lock == "editable" for d in r.draft) == (kind == "improvement")
        original = tuple((d.id, d.layer) for d in r.draft)
        _, before = r.score(original, r.optics(original))
        assert before[1]["violated"]
        if kind == "absorption":
            assert rows[-1]["channel"] == "layer_A" and rows[-1]["layer_ids"]
            assert rows[-1]["value"] >= before[-1]["value"] - 1e-8
            assert (rows[1]["channel"], rows[1]["mode"]) in (("T", "min"), ("R", "max"))


def test_engineering_shard_round_trip(tmp_path, brief_plan):
    pytest.importorskip("tmm")
    conf, plan = brief_plan
    for k in (1, 0):
        build_task(tmp_path, k, 1)
    report = finalize(tmp_path)
    assert report["task_counts"] == {s: conf["design_data"]["quota"] for s in ("train", "val")}
    with pytest.raises(ValueError, match="geometry"):
        ShardedDesignData(tmp_path, {k: v for k, v in conf.items() if k != "design_data"}, 4, "cpu")
    ds = ShardedDesignData(tmp_path, conf, 4, "cpu")
    model = build(conf | {"fork_arm": "anchored-02"})
    for split in ("train", "val"):
        tasks = []
        for b, count in ds.batches(split, 0):
            tasks.extend(b["design_task"].tolist())
            assert torch.isfinite(b["query"]).all()
            assert torch.equal((b["fields"] < model.max_candidates).sum(-1), b["lengths"])
        assert np.bincount(tasks).tolist() == plan["settings"]["design"]["quota"]
        assert set(tasks) == set(range(len(TASKS)))
    loss = model.training_loss(b)["loss"]
    assert torch.isfinite(loss)
    loss.backward()


def test_anchored_05_sharded_fork_and_resume(tmp_path, brief_plan):
    pytest.importorskip("tmm")
    conf, plan = brief_plan
    root = Path(__file__).resolve().parents[1]
    full = yaml.safe_load((root / "configs/anchored_depth_field_05.yaml").read_text())
    conf["pilot"].update(train_examples=20, val_examples=20)
    conf["training"] = dict(full["training"], from_scratch=True, bf16=False, warmup_samples=4)
    for k in (0, 1):
        build_task(tmp_path, k, 1)
    finalize(tmp_path)
    cfg = tmp_path / "model.yaml"
    cfg.write_text(yaml.safe_dump(conf))
    args = dict(config=cfg, data=tmp_path, device="cpu", batch_size=4, save_every=2,
                max_steps=None, resume=None, epochs=1, out=tmp_path / "parent")
    train(Namespace(**args))
    parent = args["out"] / "epoch-0001.pt"
    original = parent.read_bytes()
    conf["training"]["from_scratch"] = False
    conf["structural_training"] = full["structural_training"]
    cfg.write_text(yaml.safe_dump(conf))
    args.update(fork_from=parent, epochs=2)
    with pytest.raises(ValueError, match="separate empty"):
        train(Namespace(**args))
    train(Namespace(**(args | dict(out=tmp_path / "direct"))))
    args.update(out=tmp_path / "split", max_steps=7)
    train(Namespace(**args))
    progress = args["out"] / "progress.pt"
    mid = read_checkpoint(progress)
    assert mid["step"] == 7 and mid["batch_index"] == 2 and mid["samples_seen"] == 28
    assert mid["lineage"]["step"] == 5 and mid["lineage"]["epoch"] == 1
    assert max(v["step"].item() for v in mid["optimizer"]["state"].values()) == 7
    train(Namespace(**(args | dict(fork_from=None, resume=progress, max_steps=None))))
    a = read_checkpoint(args["out"] / "epoch-0002.pt")
    b = read_checkpoint(tmp_path / "direct" / "progress.pt")
    assert parent.read_bytes() == original and a["history"] == b["history"]
    assert a["history"][1]["train"]["continuity_loss"] > 0
    val = a["history"][1]["val"]
    assert val["loss"] == pytest.approx(val["base_loss"] + .1 * val["continuity_loss"])
    assert all(torch.equal(value, b["model"][name]) for name, value in a["model"].items())
    assert torch.equal(a["defect_generator"], b["defect_generator"])
    model = build(a["config"]).eval()
    model.load_state_dict(a["model"])
    data = ShardedDesignData(tmp_path, conf, 4, "cpu")
    batch, _ = next(data.batches("val", 0))
    draw = model.sample(batch, steps=4, material_temperature_schedule=[1., .75, .5, .15])
    assert not (draw["fields"] >= model.max_candidates).any()
