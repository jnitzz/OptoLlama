#!/usr/bin/env python
"""Train the independent anchored DFM pilot and score raw proposals with exact TMM."""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
from collections import defaultdict
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from optollama.data.anchored_design import DZ_NM, Goal, batch_conditions, load_recipe
from optollama.data.anchored_design_pilot import pilot_example
from optollama.data.anchored_design_shards import ShardedDesignData
from optollama.data.solar_coating_shards import write_json_atomic
from optollama.model.anchored_depth_field_dfm import AnchoredDepthFieldDFM, sampling_temperatures, temperature_phases
from optollama.model.anchored_duration import DURATION_MODES
from optollama.model.open_vocab_depth_field import OpenVocabularyDepthFieldConfig
from optollama.model.open_vocab_depth_field_dfm import DiscreteFlowConfig

FORMAT = "anchored-depth-field-dfm-v1"
FORK_ARMS = ("control", "anchored-02")
BIN_METRICS = ("occupied_correct", "occupied_bins", "void_correct", "void_bins")


def build(conf):
    model = OpenVocabularyDepthFieldConfig.from_dict(conf["model"])
    if model.depth_bins < 8 or model.depth_bins > 2000:
        raise ValueError("Set model.depth_bins between 8 and 2000 for the 5 nm editable grid.")
    randomized = conf.get("fork_arm") == "anchored-02" or conf.get("training", {}).get("from_scratch", False)
    settings = conf["allocation_training"] if randomized or "structural_training" in conf else None
    return AnchoredDepthFieldDFM(model, DiscreteFlowConfig.from_dict(conf["flow"]), conf["revision"],
                                conf.get("context_tokens", 12), settings, conf.get("structural_training"),
                                conf.get("legality"))


def pilot(conf, split, index):
    p = conf["pilot"]
    return pilot_example(index, split, seed=p["seed"], bins=conf["model"]["depth_bins"], points=p["wavelength_points"],
                         diverse=p.get("diverse", False))


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError("This checkpoint is not an anchored depth-field pilot.")
    return state


def checkpoint_identity(path):
    before = path.stat()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    state = read_checkpoint(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Checkpoint changed during load: {path}")
    return state, digest


def save_checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def preserve_epoch(source, epoch):
    dest = source.with_name(f"epoch-{epoch:04d}.pt")
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(dest)


def sample_lr(training, peak, seen, per_epoch):
    """Keep the original schedule horizon even when Slurm jobs stop at individual epochs."""
    warm = training["warmup_samples"]
    total = training["epochs"] * per_epoch
    if not 0 < warm < total or not 0 < training["start_lr"] <= peak or not 0 < training["end_lr"] <= peak:
        raise ValueError("Invalid warmup, LR range or training horizon.")
    if seen < warm:
        return training["start_lr"] + (peak - training["start_lr"]) * seen / warm
    progress = min(1., (seen - warm) / (total - warm))
    return training["end_lr"] + (peak - training["end_lr"]) * (1 + math.cos(math.pi * progress)) / 2


def sampling_steps(conf, override):
    return conf.get("sampling", {}).get("steps", 16) if override is None else override


def check_structural_source(state, conf):
    """Only the structural objective and fork metadata may differ from the parent."""
    expected = conf.copy()
    if "legality" in expected:
        epoch = expected.pop("legality")["source_epoch"]
        if state["step"] * state["batch_size"] != epoch * conf["pilot"]["train_examples"]:
            raise ValueError("Expected a complete parent with full batches.")
    else:
        epoch = expected.pop("structural_training")["source_epoch"]
        expected["training"] = dict(expected["training"], from_scratch=True)
    if (state["config"] != expected or state["epoch"] != epoch or state["batch_index"] != 0
            or state["samples_seen"] != epoch * conf["pilot"]["train_examples"]):
        raise ValueError(f"Expected a completed matching parent epoch {epoch} with the original training schedule.")


def load_legality_parent(model, optimizer, state):
    """06 appends two modules; retain all parent moments and start only these parameters fresh."""
    new = ["limit_embedding.weight", "boundary_head.weight", "boundary_head.bias"]
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    names = [name for name, _ in model.named_parameters()]
    param_names = set(names)
    groups = state["optimizer"]["param_groups"]
    if (missing != new or unexpected or names[-len(new):] != new or len(groups) != 1
            or groups[0]["params"] != list(range(len(names) - len(new)))
            or [key for key in state["model"] if key in param_names] != names[:-len(new)]):
        raise ValueError("Unexpected 05 parameter layout; cannot transfer optimizer safely.")
    optimizer.load_state_dict(dict(state["optimizer"], param_groups=[dict(groups[0], params=list(range(len(names))))]))


def train(args):
    conf = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    arm = getattr(args, "fork_arm", None)
    source = getattr(args, "init_weights", None)
    expect_step = getattr(args, "expect_source_step", None)
    training = conf.get("training", {})
    scratch = training.get("from_scratch", False)
    structure = conf.get("structural_training")
    legality = conf.get("legality")
    if legality is not None and (structure is None or not 0 < legality["learning_rate"] <= conf["pilot"]["learning_rate"]):
        raise ValueError("Legality training requires a structural parent and a positive fine-tuning LR.")
    fork = getattr(args, "fork_from", None)
    scheduled = scratch or structure is not None
    if fork and structure is None:
        raise ValueError("--fork-from requires a structural training config.")
    if structure is not None:
        if (scratch or arm or source or expect_step is not None or bool(fork) == bool(args.resume)
                or "fork_arm" in conf):
            raise ValueError("Structural training requires exactly one of --fork-from or --resume.")
        if not (legality or structure)["source_epoch"] < args.epochs <= training["epochs"]:
            raise ValueError("Choose a stop epoch after the fork within the original schedule.")
        if fork and (args.out.resolve() == fork.resolve().parent or
                     (args.out.exists() and any(args.out.iterdir()))):
            raise ValueError("Fork into a separate empty output directory.")
    elif scratch:
        if arm or source or expect_step is not None or "fork_arm" in conf:
            raise ValueError("Fresh training does not accept a fork or source weights. Use --resume only for this run.")
        if args.epochs > training["epochs"]:
            raise ValueError("Requested epochs exceed the configured schedule horizon.")
    elif "allocation_training" in conf or arm or source or expect_step is not None:
        if (arm not in FORK_ARMS or "allocation_training" not in conf or bool(source) == bool(args.resume)
                or (expect_step is not None and not source)):
            raise ValueError("Forks require an allocation config, --fork-arm, and exactly one of --init-weights or --resume.")
        conf["fork_arm"] = arm
    p = conf["pilot"]
    if min(p["train_examples"], p["val_examples"], args.batch_size, args.epochs, args.save_every) < 1:
        raise ValueError("Examples, batch size, epochs, and checkpoint interval must be positive.")
    if p["wavelength_points"] < 8:
        raise ValueError("The pilot requires at least eight wavelength points.")
    data_path = getattr(args, "data", None)
    if p.get("require_shards", False) and data_path is None:
        raise ValueError("This configuration requires --data pointing to finalized training shards.")
    dataset = ShardedDesignData(data_path, conf, args.batch_size, args.device) if data_path else None
    if scheduled and dataset and dataset.manifest["rows"] != {"train": p["train_examples"], "val": p["val_examples"]}:
        raise ValueError("Shard row counts do not match the configured training and validation sizes.")
    dataset_id = dataset.id if dataset else None
    device_type = torch.device(args.device).type
    bf16 = bool(conf.get("training", {}).get("bf16", False))
    if bf16 and (device_type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("This config requires BF16-capable CUDA. Set training.bf16=false for a CPU smoke configuration.")
    max_steps = args.max_steps
    if max_steps is not None and max_steps <= 0:
        raise ValueError("--max-steps is a positive absolute update limit.")
    log_every = getattr(args, "log_every", 100)
    if log_every < 1:
        raise ValueError("--log-every must be positive.")
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "progress.pt"
    if output.exists() and not args.resume:
        raise ValueError("The run already has progress.pt; use --resume or a new output directory.")
    torch.manual_seed(p["seed"])
    model = build(conf).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["learning_rate"])
    gen = torch.Generator(device=args.device).manual_seed(p["seed"] + 41)
    allocation_gen = (torch.Generator(device=args.device).manual_seed(p["seed"] + 59)
                      if model.allocation_training is not None else None)
    defect_gen = (torch.Generator(device=args.device).manual_seed(p["seed"] + 73)
                  if structure is not None else None)
    limit_gen = torch.Generator(device=args.device).manual_seed(p["seed"] + 89) if legality else None
    diagnostics = bool(arm or scheduled)
    step, epoch, batch_index, history = 0, 0, 0, []
    lineage, samples_seen = None, 0
    train_bins = dict.fromkeys(BIN_METRICS, 0)
    totals = {"loss": 0., "material_loss": 0., "length_loss": 0., "anchor_loss": 0.}
    if structure is not None:
        totals.update(base_loss=0., continuity_loss=0.)
    if legality:
        totals.update(boundary_loss=0., structured_loss=0., eligible_fraction=0., structured_fraction=0.)
        if None in legality["layer_caps"]:
            totals.update(uncapped_fraction=0.)
    if source:
        state, digest = checkpoint_identity(source)
        if expect_step is not None and state["step"] != expect_step:
            raise ValueError(f"Expected source step {expect_step}; found {state['step']}.")
        if any(state["config"].get(k) != conf.get(k) for k in ("model", "flow", "revision", "context_tokens")):
            raise ValueError("The source must use the same anchored architecture, flow, and legacy allocation settings.")
        model.load_state_dict(state["model"])
        lineage = dict(step=state["step"], sha256=digest)
        print(f"Fresh optimizer for {arm}; initialized from step {state['step']:,}, sha256={digest}", flush=True)
        del state
    if args.resume or fork:
        if fork:
            state, digest = checkpoint_identity(fork)
            check_structural_source(state, conf)
            if legality and digest != legality["parent_sha256"]:
                raise ValueError("Anchored 06 requires the pinned Anchored 05 E7 checkpoint.")
        else:
            state = read_checkpoint(args.resume)
        if ((not fork and state["config"] != conf) or state["batch_size"] != args.batch_size or state["device_type"] != device_type
                or state.get("dataset_id") != dataset_id):
            raise ValueError("Resume requires the original config, batch size, device type, and dataset manifest.")
        if fork and legality:
            load_legality_parent(model, optimizer, state)
        else:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
        gen.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], args.device)
        step, epoch, batch_index = state["step"], state["epoch"], state["batch_index"]
        history = state["history"]
        totals.update(state["totals"])
        lineage, samples_seen = state.get("lineage"), state.get("samples_seen", 0)
        train_bins = state.get("train_bins", train_bins)
        if allocation_gen is not None:
            allocation_gen.set_state(state["allocation_generator"])
        if fork:
            lineage = dict(step=step, epoch=epoch, samples_seen=samples_seen, sha256=digest)
            print(f"Restored parent optimizer and RNGs at {lineage}", flush=True)
        if defect_gen is not None and (not fork or legality):
            defect_gen.set_state(state["defect_generator"])
        if limit_gen is not None and not fork:
            limit_gen.set_state(state["limit_generator"])
        del state
        if not fork and training.get("save_epochs") and epoch and not batch_index:
            preserve_epoch(args.resume, epoch)

    def save():
        save_checkpoint(output, dict(format=FORMAT, config=conf, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        step=step, epoch=epoch, batch_index=batch_index, history=history, totals=totals, batch_size=args.batch_size,
                        dataset_id=dataset_id, device_type=device_type, generator=gen.get_state(), torch_rng=torch.get_rng_state(),
                        lineage=lineage, samples_seen=samples_seen, train_bins=train_bins,
                        allocation_generator=allocation_gen.get_state() if allocation_gen is not None else None,
                        **({"defect_generator": defect_gen.get_state()} if defect_gen is not None else {}),
                        **({"limit_generator": limit_gen.get_state()} if limit_gen is not None else {}),
                        cuda_rng=torch.cuda.get_rng_state(args.device) if device_type == "cuda" else None))
        write_json_atomic(args.out / "history.json", history)

    @lru_cache(maxsize=p.get("cache_examples", 512))
    def get(split, index):
        return pilot(conf, split, index)

    counts = dataset.manifest["rows"] if dataset else {split: p[f"{split}_examples"] for split in ("train", "val")}
    num_batches = dataset.num_batches("train") if dataset else (counts["train"] + args.batch_size - 1) // args.batch_size

    def batches(split, epoch, start=0):
        if dataset:
            yield from dataset.batches(split, epoch, start)
            return
        order = np.arange(counts[split])
        if split == "train":
            order = np.random.default_rng(p["seed"] + epoch).permutation(order)
        for offset in range(start * args.batch_size, len(order), args.batch_size):
            examples = [get(split, int(i)) for i in order[offset:offset + args.batch_size]]
            yield batch_conditions([e.recipe for e in examples], model.max_candidates, args.device, examples), len(examples)

    def loss(b, rng, constraint_rng):
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=bf16):
            return model.training_loss(b, generator=rng, allocation_generator=allocation_gen, defect_generator=defect_gen,
                                       limit_generator=constraint_rng,
                                       length_weight=p["length_weight"], anchor_weight=p["anchor_weight"], diagnostics=diagnostics)

    def accuracies(metrics):
        return {f"{k}_accuracy": metrics[f"{k}_correct"] / metrics[f"{k}_bins"] if metrics[f"{k}_bins"] else None
                for k in ("occupied", "void")}

    print(f"Anchored DFM: {sum(p.numel() for p in model.parameters()):,} parameters; train={counts['train']:,}, "
          f"val={counts['val']:,}, device={args.device}, bf16={bf16}, resume_step={step}", flush=True)
    while epoch < args.epochs:
        if max_steps is not None and step >= max_steps and batch_index < num_batches:
            break
        model.train()
        for b, count in batches("train", epoch, batch_index):
            if legality:
                optimizer.param_groups[0]["lr"] = legality["learning_rate"]
            elif scheduled:
                optimizer.param_groups[0]["lr"] = sample_lr(training, p["learning_rate"], samples_seen, counts["train"])
            optimizer.zero_grad(set_to_none=True)
            losses = loss(b, gen, limit_gen)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError(f"Non-finite training loss at step {step + 1}; latest good checkpoint was retained.")
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step, batch_index = step + 1, batch_index + 1
            samples_seen += count
            for name in totals:
                totals[name] += float(losses[name].detach())
            if diagnostics:
                for name in train_bins:
                    train_bins[name] += int(losses[name])
            if step % args.save_every == 0:
                save()
            if step % log_every == 0:
                print(f"Epoch {epoch + 1}/{args.epochs} batch {batch_index}/{num_batches} step={step} "
                      + " ".join(f"{name}={value / batch_index:.5f}" for name, value in totals.items())
                      + (f" lr={optimizer.param_groups[0]['lr']:.4g}" if scheduled else "")
                      + (f" samples={samples_seen:,} {accuracies(train_bins)}" if diagnostics else ""), flush=True)
            if max_steps is not None and step >= max_steps:
                break
        if batch_index < num_batches:
            break
        model.eval()
        valid = {name: 0. for name in totals}
        val_bins = dict.fromkeys(BIN_METRICS, 0)
        val_rng = torch.Generator(device=args.device).manual_seed(p["seed"] + 9)
        val_limits = torch.Generator(device=args.device).manual_seed(p["seed"] + 97) if legality else None
        with torch.no_grad():
            for b, count in batches("val", epoch):
                losses = loss(b, val_rng, val_limits)
                for name in valid:
                    valid[name] += float(losses[name]) * count
                if diagnostics:
                    for name in val_bins:
                        val_bins[name] += int(losses[name])
        history.append(dict(epoch=epoch + 1, step=step, train={k: v / batch_index for k, v in totals.items()},
                            val={k: v / counts["val"] for k, v in valid.items()}))
        if diagnostics:
            history[-1].update(samples_seen=samples_seen, train_bins=train_bins, val_bins=val_bins)
            history[-1]["train"].update(accuracies(train_bins))
            history[-1]["val"].update(accuracies(val_bins))
        if scheduled:
            history[-1]["lr"] = optimizer.param_groups[0]["lr"]
        print(history[-1], flush=True)
        epoch, batch_index = epoch + 1, 0
        totals = dict.fromkeys(totals, 0.)
        train_bins = dict.fromkeys(train_bins, 0)
        save()
        if training.get("save_epochs"):
            preserve_epoch(output, epoch)
    if not scheduled or batch_index or not output.exists():
        save()
    print(f"Saved {output} (epoch={epoch}, step={step}, next_batch={batch_index})", flush=True)


def infer(model, recipe, args, *, seed, spectra=True):
    if recipe.budget_bins > model.depth_bins:
        raise ValueError(f"This checkpoint supports at most {model.depth_bins * DZ_NM} nm of editable depth.")
    if args.mc < 1:
        raise ValueError("MC count must be positive.")
    duration_mode = getattr(args, "duration_mode", "control")
    min_nm = getattr(args, "min_layer_nm", None)
    viterbi = getattr(args, "duration_viterbi", False)
    if duration_mode == "control" and (min_nm is not None or viterbi):
        raise ValueError("Choose a structured --duration-mode to use minimum thickness or Viterbi.")
    if min_nm is None:
        min_nm = 20.
    if not math.isfinite(min_nm) or min_nm <= 0:
        raise ValueError("Minimum thickness must be finite and positive.")
    batch = batch_conditions([recipe] * args.mc, model.max_candidates, args.device)
    gen = torch.Generator(device=args.device).manual_seed(seed)
    start = perf_counter()
    result = model.sample(batch, steps=args.steps, temperature=args.temperature, generator=gen,
                          duration_mode=duration_mode, min_layer_bins=math.ceil(min_nm / DZ_NM),
                          duration_viterbi=viterbi, max_layers=getattr(args, "max_layers", None),
                          depth_temperature=getattr(args, "depth_temperature", None),
                          material_temperature=getattr(args, "material_temperature", None),
                          material_temperature_schedule=getattr(args, "material_temperature_schedule", None),
                          void_temperature_schedule=getattr(args, "void_temperature_schedule", None),
                          void_temperature=getattr(args, "void_temperature", None))
    output = {k: v.cpu().numpy() for k, v in result.items()}
    sample_secs = perf_counter() - start
    start = perf_counter()
    anchor_idx = [j for j, layer in enumerate(recipe.draft) if layer.lock != "editable"]
    records = []
    for i, fields in enumerate(output["fields"]):
        predicted_anchor_nm = output["anchor_nm"][i, anchor_idx]
        # Never pass exact nominal values through a float32 model tensor.
        native = [a.layer.thickness_nm if a.lock == "exact" else float(np.clip(nm, *a.bounds_nm))
                  for a, nm in zip(recipe.anchors, predicted_anchor_nm, strict=True)]
        stack = recipe.assemble(fields, native)
        optical = recipe.optics(stack)
        score, goals = recipe.score(stack, optical)
        rows = [dict(id=name, **asdict(layer)) for name, layer in stack]
        rec = dict(index=i, score=score, gap_hint_bins=output["hints"][i].tolist(), capacity_bins=output["capacity"][i].tolist(),
                   occupied_bins=(fields >= 0).sum(1).tolist(), stack=rows, goals=goals,
                   thin_generated_layers=sum(row["id"].startswith("generated/") and row["thickness_nm"] < 10 for row in rows),
                   bounds_violated=sum(row["violated"] for row in goals))
        if spectra:
            rec.update(rat=optical.rat.tolist(), layer_absorption=optical.layer_absorption.tolist())
        records.append(rec)
    return dict(candidates=sorted(records, key=lambda x: (x["bounds_violated"], x["score"])),
                wavelengths_nm=recipe.wavelengths.tolist(), views=[asdict(v) for v in recipe.views],
                sample_seconds=sample_secs, tmm_and_scoring_seconds=perf_counter() - start)


def evaluate(args):
    depth, material, void = sampling_temperatures(args.temperature, args.depth_temperature, args.material_temperature,
                                                  args.void_temperature)
    state = read_checkpoint(args.checkpoint)
    conf = state["config"]
    args.steps = sampling_steps(conf, args.steps)
    model = build(conf).to(args.device).eval()
    model.load_state_dict(state["model"])
    if args.action == "sample":
        report = infer(model, load_recipe(args.recipe), args, seed=args.seed)
        print(f"Best candidate: score={report['candidates'][0]['score']:.6f}, "
              f"bounds violated={report['candidates'][0]['bounds_violated']}")
    else:
        if args.examples < 1:
            raise ValueError("Benchmark example count must be positive.")
        rows, groups = [], defaultdict(list)
        pair = None
        for i in range(args.examples):
            ex = pilot(conf, "test", i)
            r = ex.recipe
            result = infer(model, r, args, seed=args.seed + i)
            best = result["candidates"][0]
            reference = r.assemble(ex.fields, ex.anchor_nm)
            errors = np.abs(np.asarray(best["rat"]) - r.optics(reference).rat)
            best["full_grid_rat_mae"] = float(errors.mean())
            group = ("no_anchors", "one_anchor", "multiple_anchors")[min(len(r.anchors), 2)]
            groups[group].append(best["full_grid_rat_mae"])
            rows.append(dict(family=ex.family, group=group, reference=[dict(id=k, **asdict(layer)) for k, layer in reference], **result))
            absorber = next((a for a in r.anchors if a.layer.role == "absorber"), None)
            if pair is None and absorber:
                levels = [.02, .10]
                pair = {"layer_id": absorber.id, "example": i, "cases": []}
                identity = (absorber.id,)
                for floor in levels:
                    goal = Goal(0, "layer_A", "min", "band_mean", (floor,), identity)
                    prompt = replace(r, goals=tuple(g for g in r.goals if g.channel != "layer_A") + (goal,))
                    new = infer(model, prompt, args, seed=args.seed + i)["candidates"][0]
                    pair["cases"].append(dict(requested_floor=floor, achieved=new["goals"][-1]["value"], selected=new))
        report = dict(examples=len(rows), groups={k: dict(n=len(v), full_grid_rat_mae=float(np.mean(v))) for k, v in groups.items()},
                      counterfactual_absorber_floor=pair, rows=rows)
        print(report["groups"], flush=True)
    report.update(checkpoint=str(args.checkpoint), checkpoint_step=state["step"], steps=args.steps, mc=args.mc,
                  depth_temperature=depth)
    if args.duration_mode != "control":
        if getattr(args, "max_layers", None) is not None:
            report["max_layers"] = args.max_layers
        minimum = args.min_layer_nm if args.min_layer_nm is not None else 20.
        report.update(duration_mode=args.duration_mode, duration_viterbi=args.duration_viterbi,
                      min_layer_nm=minimum, min_layer_bins=math.ceil(minimum / DZ_NM))
    void_schedule = getattr(args, "void_temperature_schedule", None)
    if void_schedule is not None:
        report.update(void_temperature_schedule=void_schedule,
                      void_temperatures=temperature_phases(args.steps, void_schedule))
    else:
        report["void_temperature"] = void
    if args.material_temperature_schedule is not None:
        report.update(material_temperature_schedule=args.material_temperature_schedule,
                      material_temperatures=temperature_phases(args.steps, args.material_temperature_schedule))
    else:
        report["material_temperature"] = material
    if void_schedule is None and args.material_temperature_schedule is None and depth == material == void:
        report["temperature"] = depth
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out, report)
    print(f"Saved {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", type=Path, default=Path("configs/anchored_depth_field_pilot.yaml"))
    restart = t.add_mutually_exclusive_group()
    restart.add_argument("--resume", type=Path)
    restart.add_argument("--fork-from", type=Path, help="Continue a complete parent epoch with optimizer and RNGs.")
    restart.add_argument("--init-weights", type=Path, help="Start a fork from weights only, with fresh optimizer and counters.")
    t.add_argument("--fork-arm", choices=FORK_ARMS)
    t.add_argument("--expect-source-step", type=int)
    t.add_argument("--data", type=Path, help="Use finalized exact-TMM training/validation shards.")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--save-every", type=int, default=10)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--max-steps", type=int)
    s = sub.add_parser("sample")
    s.add_argument("--recipe", type=Path, required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--examples", type=int, default=12)
    for p in (s, b):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--steps", type=int, help="Override the checkpoint sampling steps (legacy default 16).")
        p.add_argument("--mc", type=int, default=4)
        p.add_argument("--duration-mode", choices=DURATION_MODES, default="control",
                       help="Constrain endpoint runs on the final, first half plus final, or all steps.")
        p.add_argument("--min-layer-nm", type=float, help="Minimum generated layer width (default 20 nm, rounded up).")
        p.add_argument("--max-layers", type=int, help="Total generated layers across gaps (--duration-mode final).")
        p.add_argument("--duration-viterbi", action="store_true", help="Use the best legal endpoint instead of sampling.")
        p.add_argument("--temperature", type=float, default=.5, help="Shared sampling temperature.")
        p.add_argument("--depth-temperature", type=float, help="Override the initial gap-length temperature.")
        material = p.add_mutually_exclusive_group()
        material.add_argument("--material-temperature", type=float, help="Override the material identity temperature.")
        material.add_argument("--material-temperature-schedule", type=float, nargs="+",
                              help="Material temperatures in equal phases, from first step to last.")
        void = p.add_mutually_exclusive_group()
        void.add_argument("--void-temperature", type=float, help="Occupancy temperature (defaults to material temperature).")
        void.add_argument("--void-temperature-schedule", type=float, nargs="+",
                          help="Occupancy temperatures in equal phases, from first step to last.")
        p.add_argument("--seed", type=int, default=42)
    for p in (t, s, b):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", default="cpu")
    args = parser.parse_args()
    (train if args.action == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
