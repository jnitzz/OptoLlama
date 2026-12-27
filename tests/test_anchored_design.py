from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from optollama.data.anchored_design import Goal, batch_conditions, load_recipe
from optollama.data.anchored_design_pilot import FAMILIES, pilot_example
from optollama.data.anchored_design_shards import ShardedDesignData, build_task, finalize, make_plan
from optollama.data.solar_coating_shards import write_json_atomic
from optollama.model.anchored_depth_field_dfm import budgeted_capacity, split_endpoint_logits, training_allocations
from scripts.anchored_design import build, infer, read_checkpoint, sample_lr, sampling_steps, train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def recipe():
    return load_recipe(ROOT / "configs/anchored_depth_field_example.yaml")


@pytest.fixture
def config():
    data = yaml.safe_load((ROOT / "configs/anchored_depth_field_pilot.yaml").read_text())
    data["model"].update(d_model=32, n_blocks=1, spectrum_encoder_blocks=1)
    data["pilot"].update(train_examples=6, val_examples=3, wavelength_points=12)
    return data


def test_assembly_locks_order_continuous_bounds_and_void(recipe):
    a, b, c = recipe.anchors
    result = recipe.assemble(((0, 0, 2, -1), (1,), (), ()), (a.layer.thickness_nm, b.layer.thickness_nm, 72.1567))
    assert [name for name, _ in result] == ["generated/0/0", "generated/0/1", "cover", "generated/1/0", "absorber", "rear-spacer"]
    assert result[2][1] is a.layer and result[4][1] is b.layer
    assert not result[2][1].coherent and result[5][1].thickness_nm == 72.1567
    with pytest.raises(ValueError, match="anchor cover"):
        recipe.assemble(((), (), (), ()), (500001, 34.75, 80))
    with pytest.raises(ValueError, match="rear-spacer"):
        recipe.assemble(((), (), (), ()), (500000, 34.75, 71))
    with pytest.raises(ValueError, match="closed"):
        recipe.assemble(((), (), (0,), ()), (500000, 34.75, 80))
    with pytest.raises(ValueError, match="trailing VOID"):
        recipe.assemble(((0, -1, 0), (), (), ()), (500000, 34.75, 80))
    with pytest.raises(ValueError, match="budget"):
        replace(recipe, budget_bins=2).assemble(((0, 0, 0), (), (), ()), (500000, 34.75, 80))


def test_named_goal_never_binds_by_material_and_rear_order(recipe):
    pytest.importorskip("tmm")
    stack = recipe.assemble(((2, 2, 2), (), (), ()), (500000, 34.75, 80))
    result = recipe.optics(stack)
    assert np.allclose(result.rat.sum(-1), 1)
    assert np.allclose(result.rat[..., 1], result.layer_absorption.sum(-1))
    named = replace(recipe.goals[-1], view=1)
    assert np.allclose(recipe.goal_curve(named, stack, result), result.layer_absorption[1, :, 2])
    assert not np.allclose(recipe.goal_curve(named, stack, result), result.layer_absorption[1, :, 0])
    flipped = replace(recipe, views=(replace(recipe.views[1], side="front"),), goals=(), media=recipe.media[::-1])
    assert np.allclose(result.layer_absorption[1], flipped.optics(stack[::-1]).layer_absorption[0, :, ::-1])
    with pytest.raises(ValueError, match="protected"):
        replace(recipe, goals=(replace(named, layer_ids=("provisional",)),))
    goal = Goal(1, "layer_A", "min", "band_mean", (.99,), ("cover", "absorber"))
    assert replace(recipe, goals=(goal,)).score(stack, result)[1][0]["violated"]


def test_empty_interface_and_all_closed_batch(recipe, config):
    pytest.importorskip("tmm")
    bare = replace(recipe, draft=(), media=("air", "glass"), goals=(recipe.goals[0],), closed_gaps=(0,), budget_bins=0)
    out = bare.optics(())
    assert out.rat[0, 0, 0] == pytest.approx(((1 - 1.53) / (1 + 1.53)) ** 2)
    assert out.layer_absorption.shape == (2, 24, 0)
    model = build(config).eval()
    b = batch_conditions([bare], model.max_candidates)
    sampled = model.sample(b, steps=2, generator=torch.Generator().manual_seed(7))
    assert sampled["capacity"].sum().item() == 0
    assert (sampled["fields"] == -1).all()
    assert bare.assemble((sampled["fields"][0, 0].tolist(),), ()) == ()


def test_oracle_hints_use_the_same_sampler_and_keep_closed_gaps_empty(recipe, config):
    model = build(config).eval()
    b = batch_conditions([recipe], model.max_candidates)
    oracle = torch.tensor([[19, 11, 0, 9]])
    rng = lambda: torch.Generator().manual_seed(7)
    reference = model.sample(b, steps=3, generator=rng(), depth_hints=oracle)
    repeated = model.sample(b, steps=3, generator=rng(), depth_hints=oracle)
    assert torch.equal(reference["hints"], oracle)
    assert torch.equal(reference["fields"], repeated["fields"])
    assert (reference["capacity"] >= oracle).all()
    assert reference["capacity"][0, 2] == 0
    assert reference["capacity"].sum() <= b["budget"][0]
    with pytest.raises(ValueError, match="integer allocations"):
        model.sample(b, steps=1, depth_hints=torch.tensor([[19, 11, 1, 9]]))


def test_duration_ablation_keeps_depth_and_anchors(recipe, config, monkeypatch):
    import optollama.model.anchored_depth_field_dfm as anchored

    model = build(config).eval()
    b = batch_conditions([recipe] * 2, model.max_candidates)
    cap = torch.tensor([[19, 3, 0, 9], [0, 13, 0, 0]])
    calls = []
    decode = anchored.duration_endpoint

    def trace(*args, **kwargs):
        calls.append(True)
        return decode(*args, **kwargs)

    monkeypatch.setattr(anchored, "duration_endpoint", trace)

    def sample(**kwargs):
        return model.sample(b, steps=4, depth_temperature=1., void_temperature=1.,
                            material_temperature_schedule=[1., .75, .5, .15],
                            fixed_capacity=cap, generator=torch.Generator().manual_seed(7), **kwargs)

    legacy = sample()
    for mode, count in (("control", 0), ("final", 1), ("early-final", 3), ("all", 4)):
        calls.clear()
        result = sample(duration_mode=mode)
        assert len(calls) == count
        repeat = sample(duration_mode=mode)
        for key in result:
            assert torch.equal(result[key], repeat[key])
            if key != "fields" or mode == "control":
                assert torch.equal(result[key], legacy[key])
        if mode != "control":
            assert result["fields"][0, 1].eq(-1).all()
            for fields in result["fields"]:
                stack = recipe.assemble(fields.tolist(), (500000, 34.75, 80))
                assert all(layer.thickness_nm >= 20 for name, layer in stack if name.startswith("generated/"))
                assert [name for name, _ in stack if not name.startswith("generated/")] == [
                    "cover", "absorber", "rear-spacer"]


@pytest.mark.parametrize("variable", [True, False])
def test_limit_conditioning_distinguishes_control_uncapped_and_zero(recipe, config, variable):
    settings = yaml.safe_load((ROOT / "configs/anchored_depth_field_06.yaml").read_text())["legality"]
    if not variable:
        settings.update(minimum_bins=4, layer_caps=[5, 6])
        settings.pop("layer_cap_probs")
    model = build(config | {"legality": settings}).eval()
    b = batch_conditions([recipe], model.max_candidates)
    observed = []
    model.limit_embedding.register_forward_pre_hook(lambda module, args: observed.append((args[0][0] * 8).tolist()))
    for mode, cap in [("control", None), ("final", None), ("final", 0), ("final", 3)]:
        observed.clear()
        out = model.sample(b, steps=2, fixed_capacity=torch.tensor([[15, 7, 0, 6]]),
                           duration_mode=mode, min_layer_bins=3, max_layers=cap)
        if mode == "control" or (cap is None and not variable):
            assert not observed
        else:
            assert observed == [[3, -1 if cap is None else cap]] * 2
        if cap == 0:
            assert out["fields"].eq(-1).all()


def test_split_temperatures_preserve_seeded_depth_and_shared_sampling(recipe, config, monkeypatch):
    model = build(config).eval()
    b = batch_conditions([recipe] * 4, model.max_candidates)
    recorded = []
    endpoint = model._sample_endpoint

    def trace(*args, **kwargs):
        recorded.append(kwargs["temperature"])
        return endpoint(*args, **kwargs)

    monkeypatch.setattr(model, "_sample_endpoint", trace)

    def sample(**kwargs):
        return model.sample(b, steps=3, generator=torch.Generator().manual_seed(7), **kwargs)

    shared = sample(temperature=1.)
    explicit = sample(temperature=.5, depth_temperature=1., material_temperature=1.)
    assert all(torch.equal(shared[k], explicit[k]) for k in shared)
    split = sample(temperature=.5, depth_temperature=1.)
    repeated = sample(temperature=1., material_temperature=.5)
    assert recorded == [1.] * 6 + [.5] * 6
    for key in ("hints", "capacity"):
        assert torch.equal(split[key], shared[key])
    assert all(torch.equal(split[k], repeated[k]) for k in split)
    explicit_void = sample(depth_temperature=1., material_temperature=.5, void_temperature=.5)
    assert all(torch.equal(split[k], explicit_void[k]) for k in split)
    three = sample(depth_temperature=1., material_temperature=.5, void_temperature=1.)
    for key in ("hints", "capacity"):
        assert torch.equal(three[key], shared[key])
    assert recorded[-3:] == [1.] * 3
    for bad in (0., -1., float("inf"), float("nan")):
        for key in ("depth_temperature", "material_temperature", "void_temperature"):
            with pytest.raises(ValueError, match="positive and finite"):
                sample(**{key: bad})


def test_scheduled_material_sampling(recipe, config, monkeypatch):
    import optollama.model.anchored_depth_field_dfm as anchored

    model = build(config).eval()
    b = batch_conditions([recipe] * 4, model.max_candidates)

    def sample(**kwargs):
        return model.sample(b, steps=16, depth_temperature=1., void_temperature=1.,
                            generator=torch.Generator().manual_seed(7), **kwargs)

    fixed = sample(material_temperature=.5)
    constant = sample(material_temperature_schedule=[.5] * 4)
    assert all(torch.equal(fixed[k], constant[k]) for k in fixed)
    with pytest.raises(ValueError, match="either"):
        sample(material_temperature=.5, material_temperature_schedule=[1., .5])

    recorded = []
    split = anchored.split_endpoint_logits

    def trace(logits, material_temperature, void_temperature):
        recorded.append((material_temperature, void_temperature))
        return split(logits, material_temperature, void_temperature)

    monkeypatch.setattr(anchored, "split_endpoint_logits", trace)
    schedule = [1., .75, .5, .15]
    assert anchored.material_temperatures(16, schedule) == [t for t in schedule for _ in range(4)]
    scheduled = sample(material_temperature_schedule=schedule)
    # The first four steps have equal VOID and material temperatures and bypass the split.
    assert recorded == [(t, 1.) for t in schedule[1:] for _ in range(4)]
    for key in ("hints", "capacity"):
        assert torch.equal(fixed[key], scheduled[key])
    repeated = sample(material_temperature_schedule=schedule)
    assert all(torch.equal(scheduled[k], repeated[k]) for k in scheduled)


def test_scheduled_void_sampling(recipe, config, monkeypatch):
    import optollama.model.anchored_depth_field_dfm as anchored

    model = build(config).eval()
    b = batch_conditions([recipe] * 4, model.max_candidates)
    material = [1., .75, .5, .15]
    void = [2.5, 1., .25, .05]

    def sample(**kwargs):
        return model.sample(b, steps=16, depth_temperature=1., material_temperature_schedule=material,
                            generator=torch.Generator().manual_seed(7), **kwargs)

    fixed = sample(void_temperature=1.)
    constant = sample(void_temperature_schedule=[1.] * 4)
    assert all(torch.equal(fixed[k], constant[k]) for k in fixed)
    with pytest.raises(ValueError, match="either"):
        sample(void_temperature=1., void_temperature_schedule=void)
    for bad in ([], [0.], [float("nan")], [1.] * 17):
        with pytest.raises(ValueError):
            sample(void_temperature_schedule=bad)

    recorded = []
    split = anchored.split_endpoint_logits

    def trace(logits, material_temperature, void_temperature):
        recorded.append((material_temperature, void_temperature))
        return split(logits, material_temperature, void_temperature)

    monkeypatch.setattr(anchored, "split_endpoint_logits", trace)
    scheduled = sample(void_temperature_schedule=void)
    assert recorded == [pair for pair in zip(material, void) for _ in range(4)]
    for key in ("hints", "capacity"):
        assert torch.equal(fixed[key], scheduled[key])
    repeated = sample(void_temperature_schedule=void)
    assert all(torch.equal(scheduled[k], repeated[k]) for k in scheduled)


def test_material_temperature_phases():
    from optollama.model.anchored_depth_field_dfm import material_temperatures

    assert material_temperatures(5, [1., .5]) == [1., 1., 1., .5, .5]
    for bad in ([], [0.], [-1.], [float("inf")], [float("nan")], [1.] * 5):
        with pytest.raises(ValueError):
            material_temperatures(4, bad)


@pytest.mark.parametrize("void_t", [1., .7])
def test_void_and_conditional_material_probabilities(void_t):
    logits = torch.tensor([[[1., 2., -torch.inf, 1.5], [-2., -.5, -torch.inf, 0.]]])
    for material_t in (.3, 1.5):
        joint = split_endpoint_logits(logits, material_t, void_t).softmax(-1)
        expected = (logits / void_t).softmax(-1)
        torch.testing.assert_close(joint[..., -1], expected[..., -1])
        conditional = joint[..., :-1] / joint[..., :-1].sum(-1, keepdim=True)
        torch.testing.assert_close(conditional, (logits[..., :-1] / material_t).softmax(-1))
        assert not joint[..., 2].any()


def test_material_temperature_alone_does_not_move_fixed_logit_stop(config):
    model = build(config).eval()
    logits = torch.full((1, 4, model.num_materials), -torch.inf)
    logits[..., :2] = 0.
    # log(2) - 0.5 is positive, whereas log(2) - 0.5 / 0.5 is negative.
    logits[..., model.void_id] = torch.tensor([.5, .5, 2., 2.])

    def occupied(scores, temp):
        ids = model._sample_endpoint(scores, torch.tensor([4]), final=True, temperature=temp, top_k=0,
                                     deterministic=False, generator=torch.Generator().manual_seed(7))
        return (ids != model.void_id).tolist()

    assert occupied(logits, 1.) == [[True, True, False, False]]
    assert occupied(logits, .5) == [[False] * 4]
    assert occupied(split_endpoint_logits(logits, .5, 1.), 1.) == occupied(logits, 1.)


def test_benchmark_temperature_cases():
    from scripts.benchmark_anchored_temperatures import temperature_cases

    args = Namespace(temperatures=[.5, 1.], depth_temperature=None, material_temperature=None,
                     void_temperature=None, reuse_03=None)
    assert temperature_cases(args) == [("0.5", "t0.5", .5, .5, .5), ("1.0", "t1", 1., 1., 1.)]
    args.depth_temperature = 1.
    args.material_temperature = .5
    with pytest.raises(ValueError, match="both split"):
        temperature_cases(args)
    args.temperatures = None
    assert temperature_cases(args) == [("d1-m0.5", "d1-m0.5", 1., .5, .5)]
    args.void_temperature = 1.
    assert temperature_cases(args) == [("d1-v1-m0.5", "d1-v1-m0.5", 1., .5, 1.)]
    args.material_temperature = None
    with pytest.raises(ValueError, match="both split"):
        temperature_cases(args)
    args.material_temperature_schedule = [1., .75, .5, .15]
    name = "d1-v1-schedule-1-0.75-0.5-0.15"
    assert temperature_cases(args) == [(name, name, 1., None, 1.)]
    args.void_temperature = None
    with pytest.raises(ValueError, match="requires depth and VOID"):
        temperature_cases(args)
    args.void_temperature_schedule = [2.5, 1., .25, .05]
    prefix = "d1-v-schedule-2.5-1-0.25-0.05"
    name = prefix + "-schedule-1-0.75-0.5-0.15"
    assert temperature_cases(args) == [(name, name, 1., None, None)]
    args.material_temperature_schedule = None
    args.material_temperature = .5
    name = prefix + "-m0.5"
    assert temperature_cases(args) == [(name, name, 1., .5, None)]
    args.void_temperature = 1.
    with pytest.raises(ValueError):
        temperature_cases(args)


def test_hint_and_capacity_can_be_replayed_independently(recipe, config):
    model = build(config).eval()
    b = batch_conditions([recipe], model.max_candidates)
    hints = torch.tensor([[27, 11, 0, 9]])
    caps = torch.tensor([[3, 7, 0, 1]])
    rng = torch.Generator().manual_seed(7)
    result = model.sample(b, steps=2, generator=rng, depth_hints=hints, fixed_capacity=caps)
    assert torch.equal(result["hints"], hints)
    assert torch.equal(result["capacity"], caps)
    inactive = torch.arange(result["fields"].shape[-1]) >= caps[..., None]
    assert (result["fields"][inactive] == -1).all()
    with pytest.raises(ValueError, match="integer allocations"):
        model.sample(b, steps=1, depth_hints=hints, fixed_capacity=torch.tensor([[3, 7, 1, 1]]))


def test_nonzero_policy_keeps_four_draws_and_only_allocates_open_gaps(recipe):
    from optollama.evaluation.anchored_development import mixed_depth_hints

    recipe = replace(recipe, closed_gaps=(0, 2))
    recorded = [(0, i, 0, i + 1) for i in range(8)]
    hints = mixed_depth_hints(recipe, recorded)
    assert hints[:4] == tuple(recorded[:4])
    assert hints[4:] == ((0, 27, 0, 0), (0, 0, 0, 27), (0, 16, 0, 16), (0, 27, 0, 27))
    assert all(0 < sum(row) <= recipe.budget_bins for row in hints[4:])
    with pytest.raises(ValueError, match="MC8"):
        mixed_depth_hints(recipe, recorded[:4])


def test_training_allocations_never_cut_off_labels_or_modify_closed_gaps():
    reference = torch.tensor([[19, 0, 0, 11], [7, 0, 0, 3], [0, 0, 0, 0]]).repeat(256, 1)
    opened = torch.tensor([[True, True, False, True], [True, False, False, True], [False] * 4]).repeat(256, 1)
    budget = torch.tensor([100, 10, 0]).repeat(256)
    settings = dict(capacity_mix=(.25, .50, .25), hint_mix=(.50, .25, .25))

    def draw():
        return training_allocations(reference, opened, budget, 12, 4, settings, torch.Generator().manual_seed(74))

    hints, caps = draw()
    assert all(torch.equal(x, y) for x, y in zip((hints, caps), draw(), strict=True))
    assert ((caps >= reference).all() and (caps.sum(1) <= budget).all())
    assert not caps[~opened].any() and not hints[~opened].any()
    assert torch.equal(caps[1::3], reference[1::3])
    assert (caps[::3, 1] > 0).any() and caps[::3].unique(dim=0).size(0) > 20
    assert (hints[opened] == -1).any() and (hints[opened] == 0).any()
    assert (hints > caps).any()


def test_forks_share_source_and_allocation_rng_survives_resume(tmp_path, config):
    from scripts.benchmark_anchored_forks import matched_checkpoints

    pytest.importorskip("tmm")
    source_cfg = tmp_path / "source.yaml"
    source_cfg.write_text(yaml.safe_dump(config))
    shared = dict(config=source_cfg, device="cpu", epochs=1, batch_size=2, save_every=1, resume=None)
    train(Namespace(**shared, max_steps=1, out=tmp_path / "source"))
    source = tmp_path / "source" / "progress.pt"
    fork_cfg = tmp_path / "fork.yaml"
    fork_cfg.write_text(yaml.safe_dump(config | {"allocation_training": {
        "capacity_mix": [.25, .50, .25], "hint_mix": [.50, .25, .25],
    }}))
    shared["config"] = fork_cfg
    for arm, out, steps in (("control", "control", 3), ("anchored-02", "interrupted", 1), ("anchored-02", "full", 3)):
        train(Namespace(**shared, init_weights=source, expect_source_step=1, fork_arm=arm, max_steps=steps, out=tmp_path / out))
    progress = tmp_path / "interrupted" / "progress.pt"
    train(Namespace(**(shared | {"resume": progress}), fork_arm="anchored-02", max_steps=3, out=progress.parent))
    a, b = read_checkpoint(progress), read_checkpoint(tmp_path / "full" / "progress.pt")
    assert a["history"] == b["history"] and a["samples_seen"] == 6 and a["lineage"]["step"] == 1
    assert a["history"][0]["val_bins"]["occupied_bins"] > 0
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    models, _, exposure = matched_checkpoints((tmp_path / "control" / "progress.pt", progress))
    assert set(models) == {"control", "anchored-02"} and exposure["samples_seen"] == 6
    assert models["control"].allocation_training is None and models["anchored-02"].allocation_training is not None


def test_shared_development_repair_and_budget_keep_anchors(recipe):
    from optollama.evaluation.anchored_development import (
        physical_stack, process_repair, refine_starts, valid_gaps,
    )

    pytest.importorskip("tmm")
    draft = tuple(replace(a, lock="exact", bounds_nm=None) for a in recipe.draft if a.lock != "editable")
    r = replace(recipe, draft=draft, views=(recipe.views[0],), goals=(recipe.goals[0],))
    bad = ((("low", 45.), ("high", 5.), ("low", 20.)), (), (), (("high", 50.),))
    repaired = process_repair(bad, 20, 2)
    assert repaired == ((("low", 70.),), (), (), (("high", 50.),))
    assert valid_gaps(r, repaired, 20, 2)
    assert not valid_gaps(r, bad, 20, 2)
    out = refine_starts(r, [bad, ((("low", 55.),), (), (), (("high", 35.),))], 20, 2, 9)
    assert 4 <= out["calls"] <= 9
    assert out["winner"]["rank"] <= out["start_best"]["rank"]
    stack = physical_stack(r, out["winner"]["design"])
    assert all(dict(stack)[a.id] is a.layer for a in r.anchors)


def test_patch_padding_isolated_and_gaps_attend_jointly(recipe, config):
    model = build(config).eval()
    b = batch_conditions([recipe], model.max_candidates)
    cond = model.conditions(b)
    length = torch.tensor([[5, 3, 0, 2]])
    x = torch.zeros(1, 4, 8, dtype=torch.long)
    time = torch.tensor([.44])
    original = model.denoise(x, length, length, time, cond)
    grown = torch.full((1, 4, 12), model.mask_id)
    valid = torch.arange(12) < length[..., None]
    grown[valid] = 0
    alternative = model.denoise(grown, length, length, time, cond)
    assert torch.allclose(original[valid[..., :8]], alternative[valid], atol=2e-6)
    x[0, 3, :2] = 1
    revised = model.denoise(x, length, length, time, cond)
    assert not torch.allclose(original[0, 0, :5, :4], revised[0, 0, :5, :4])


def test_capacity_partition_reproducibility_and_final_void(recipe, config, monkeypatch):
    model = build(config).eval()
    b = batch_conditions([recipe, recipe], model.max_candidates)
    cap = budgeted_capacity(torch.tensor([[3, 4, 0, 0]]), b["gap_open"][:1], torch.tensor([12]), 12)
    assert cap.tolist() == [[5, 6, 0, 1]]
    original = model._partition
    calls = []

    def traced(*args):
        ids, n = original(*args)
        calls.append(ids)
        assert ids.max() < n and torch.equal(ids[:, ::4].repeat_interleave(4, dim=1), ids)
        return ids, n

    monkeypatch.setattr(model, "_partition", traced)
    parts = []
    for _ in range(2):
        parts.append(model.sample(b, steps=4, generator=torch.Generator().manual_seed(229)))
    assert len(calls) == 2 and torch.equal(calls[0], calls[1])
    assert all(torch.equal(value, parts[1][name]) for name, value in parts[0].items())
    assert (parts[0]["capacity"].sum(1) <= b["budget"]).all()
    assert (parts[0]["fields"][:, 2] == -1).all()
    for sample in parts[0]["fields"].tolist():
        recipe.assemble(sample, (500000, 34.75, 80))


def test_loss_empty_batch_and_family_holdout(config, recipe):
    from optollama.data.anchored_design import Example

    model = build(config)
    bare = replace(recipe, draft=(), goals=(recipe.goals[0],), closed_gaps=(0,), budget_bins=0)
    b = batch_conditions([bare], model.max_candidates, examples=[Example(bare, ((),), (), "empty")])
    output = model.training_loss(b)
    assert torch.isfinite(output["loss"]) and output["material_loss"].item() == 0
    output["loss"].backward()
    assert set(FAMILIES["test"]).isdisjoint(FAMILIES["train"])


def test_resume_matches_continuous_training_and_outputs_tmm(tmp_path, config, recipe):
    pytest.importorskip("tmm")
    cfg = tmp_path / "model.yaml"
    cfg.write_text(yaml.safe_dump(config))
    common = dict(config=cfg, device="cpu", epochs=1, batch_size=2, save_every=1, resume=None)
    train(Namespace(**common, max_steps=1, out=tmp_path / "resume"))
    source = tmp_path / "resume" / "progress.pt"
    train(Namespace(**(common | {"resume": source}), max_steps=3, out=source.parent))
    train(Namespace(**common, max_steps=3, out=tmp_path / "reference"))
    a, b = read_checkpoint(source), read_checkpoint(tmp_path / "reference" / "progress.pt")
    assert a["epoch"] == 1 and a["batch_index"] == 0 and a["step"] == 3
    assert a["history"] == b["history"]
    assert all(torch.equal(value, b["model"][name]) for name, value in a["model"].items())
    model = build(config).eval()
    model.load_state_dict(a["model"])
    data = infer(model, recipe, Namespace(device="cpu", mc=2, steps=3, temperature=.5), seed=12)
    write_json_atomic(tmp_path / "sample.json", data)
    assert len(data["candidates"]) == 2
    for row in data["candidates"]:
        assert len(row["rat"][0]) == len(recipe.wavelengths)
        assert sum(row["capacity_bins"]) <= recipe.budget_bins
        assert [x["id"] for x in row["stack"] if x["id"] in {"cover", "absorber", "rear-spacer"}] == ["cover", "absorber", "rear-spacer"]
    ex = pilot_example(5, "test", seed=3, bins=128, points=12)
    assert ex.family.startswith("test-")


def test_cpu_array_shards_scan_every_row_and_resume(tmp_path, config):
    pytest.importorskip("tmm")
    root = tmp_path / "data"
    plan = make_plan(root, config, 7, 3, 3)
    assert [p["rows"] for p in plan["tasks"]] == [3, 3, 1, 3]
    with pytest.raises(FileNotFoundError, match="task 0"):
        finalize(root)
    for i in [3, 2, 0, 1]:
        build_task(root, i, 1)
    assert build_task(root, 0, 1).name == "part-00000.safetensors"
    assert finalize(root)["rows"] == {"train": 7, "val": 3}
    data = ShardedDesignData(root, config, 2, "cpu")
    sequence = list(data.batches("train", 0))
    resumed = list(data.batches("train", 0, start=1))
    assert sum(count for _, count in sequence) == 7
    assert sum(count for _, count in data.batches("val", 0)) == 3
    assert len(sequence) == data.num_batches("train") == 5
    for (a, n), (b, m) in zip(sequence[1:], resumed, strict=True):
        assert n == m and all(torch.equal(value, b[key]) for key, value in a.items())
    for b, _ in sequence:
        assert torch.equal((b["fields"] < config["model"]["max_candidates"]).sum(-1), b["lengths"])

    cfg = tmp_path / "model.yaml"
    cfg.write_text(yaml.safe_dump(config))
    run = tmp_path / "run"
    base = dict(config=cfg, data=root, device="cpu", epochs=1, batch_size=2, save_every=1, out=run)
    train(Namespace(**base, resume=None, max_steps=2))
    progress = run / "progress.pt"
    assert read_checkpoint(progress)["batch_index"] == 2
    train(Namespace(**base, resume=progress, max_steps=None))
    assert read_checkpoint(progress)["step"] == 5
    with pytest.raises(ValueError, match="geometry"):
        ShardedDesignData(root, config | {"pilot": config["pilot"] | {"seed": 2}}, 2, "cpu")


def test_diverse_families_use_fixed_topology_partitions():
    pytest.importorskip("tmm")
    from optollama.data.solar_coating_shards import family_split

    for split in ("train", "val", "test"):
        sample = pilot_example(7, split, seed=414, bins=2000, points=12, diverse=True)
        assert family_split(int(sample.family.split("-")[1])) == split
        assert len(sample.recipe.candidates) == 12
        assert sample.recipe.budget_bins == 2000


def test_anchored_04_schedule_and_fresh_resume(tmp_path, config):
    pytest.importorskip("tmm")
    conf = yaml.safe_load((ROOT / "configs/anchored_depth_field_04.yaml").read_text())
    settings = conf["training"]
    peak = conf["pilot"]["learning_rate"]
    assert sample_lr(settings, peak, 0, 5_000_000) == settings["start_lr"]
    assert sample_lr(settings, peak, 250_000, 5_000_000) == pytest.approx(peak)
    assert sample_lr(settings, peak, 50_000_000, 5_000_000) == settings["end_lr"]
    assert sampling_steps(config, None) == 16
    assert sampling_steps(conf, None) == 32
    assert sampling_steps(conf, 64) == 64
    config.update(training=dict(settings, bf16=False, warmup_samples=4),
                  allocation_training=conf["allocation_training"], sampling=conf["sampling"])
    cfg = tmp_path / "model.yaml"
    cfg.write_text(yaml.safe_dump(config))
    run = tmp_path / "split"
    common = dict(config=cfg, device="cpu", batch_size=2, save_every=1, max_steps=None)
    train(Namespace(**common, epochs=1, resume=None, out=run))
    first = run / "epoch-0001.pt"
    state = read_checkpoint(first)
    assert state["lineage"] is None and state["allocation_generator"] is not None
    assert state["samples_seen"] == 6 and state["step"] == 3
    train(Namespace(**common, epochs=2, resume=run / "progress.pt", out=run))
    train(Namespace(**common, epochs=2, resume=None, out=tmp_path / "direct"))
    assert read_checkpoint(first)["epoch"] == 1
    a = read_checkpoint(run / "epoch-0002.pt")
    b = read_checkpoint(tmp_path / "direct" / "progress.pt")
    assert a["history"] == b["history"] and a["samples_seen"] == 12
    assert all(torch.equal(value, b["model"][name]) for name, value in a["model"].items())
    with pytest.raises(ValueError, match="source weights"):
        train(Namespace(**common, epochs=1, resume=None, init_weights=first, out=tmp_path / "bad"))
