"""Local and manual single-device training with deterministic update boundaries."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch

from optollama.model.depth_field_diffusion import build_depth_field_model
from optollama.stage1.data import Grid
from optollama.stage1.process import SOURCE, objective, sample
from optollama.stage1.settings import PROFILES, settings, write_json


def provenance(device):
    """Record the environment and source identity, even outside a checkout."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "optollama", "configs/stage1"]))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = os.getenv("STAGE1_COMMIT", "unknown"), None
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return dict(
        commit=commit,
        dirty=dirty,
        source=digest.hexdigest(),
        platform=platform.platform(),
        python=platform.python_version(),
        packages={p: version(p) for p in ("torch", "numpy", "safetensors", "omegaconf", "tmm_fast")},
        cuda=torch.version.cuda,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )


def learning_rate(opt, step):
    """Linear warmup followed by cosine decay on the original step horizon."""
    peak = opt["LEARNING_RATE"]
    warm = min(opt["WARMUP"], opt["STEPS"])
    if step <= warm:
        return peak * step / warm
    fraction = (step - warm) / (opt["STEPS"] - warm)
    return opt["MIN_LR"] + (peak - opt["MIN_LR"]) * (1 + math.cos(math.pi * fraction)) / 2


def batches(n, size, seed, start):
    """Yield reproducible shuffled batches from a microbatch cursor, dropping tails."""
    if size > n:
        raise ValueError("Batch exceeds train subset")
    epoch, offset = divmod(start, n // size)
    while True:
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        for i in range(offset, n // size):
            yield order[i * size : (i + 1) * size]
        epoch += 1
        offset = 0


def move(pair, index, device):
    """Promote compact host tensors only for the selected rows."""
    x, y = pair
    return x[index].to(device, dtype=torch.float32), y[index].to(device, dtype=torch.long)


@torch.no_grad()
def validate(model, grid, pair, device):
    """Measure fixed-corruption CE and small fixed-seed physical reconstruction."""
    cfg = grid.cfg
    method = cfg["EXPERIMENT"]["METHOD"]
    model.eval()
    size = cfg["TEST_BATCH_SIZE"]
    total = 0.0
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(cfg["SEED"] + 100000)
        for i in range(0, len(pair[0]), size):
            x, y = move(pair, slice(i, i + size), device)
            total += len(x) * objective(model, method, x, y, grid.vocab.void_id).item()
        x, y = move(pair, slice(0, min(size, 4)), device)
        fields = sample(model, method, x, min(8, model.timesteps), torch.Generator(device=device).manual_seed(cfg["SEED"]))
        spectra = grid.simulate([grid.decode(row) for row in fields.cpu()], device)
    model.train()
    return dict(
        val_loss=total / len(pair[0]),
        val_mae=(spectra - x.cpu()).abs().mean().item(),
        val_bin_accuracy=(fields == y).float().mean().item(),
    )


def train(cfg, resume=False, stop_after=None):
    """Run a bounded experiment. stop_after simulates interruption for tests."""
    started = time.perf_counter()
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("Stage 1 expects one process")
    opt = cfg["OPTIMIZATION"]
    device = torch.device(opt["DEVICE"])
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device.index or 0)
        torch.cuda.reset_peak_memory_stats(device)
    if opt["BF16"] and (not gpu or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 configuration requires a compatible GPU")
    if any(not opt[k] or opt[k] < 1 for k in ("STEPS", "ACCUMULATE", "LOG", "VALIDATE", "CHECKPOINT")):
        raise ValueError("Set positive intervals and supply calibrated OPTIMIZATION.STEPS")
    deadline = started + opt["HOURS"] * 3600 - opt["RESERVE_SECONDS"] if opt["HOURS"] else math.inf
    if opt["HOURS"] and os.getenv("SLURM_JOB_END_TIME"):
        remaining = int(os.environ["SLURM_JOB_END_TIME"]) - time.time()
        deadline = min(deadline, time.perf_counter() + remaining - opt["RESERVE_SECONDS"])
    if deadline <= started:
        raise ValueError("Reserve exceeds allocation")
    seed = cfg["SEED"]
    method = cfg["EXPERIMENT"]["METHOD"]
    if method not in SOURCE:
        raise ValueError(f"Unknown method {method}")
    torch.set_num_threads(opt["THREADS"])
    torch.manual_seed(seed)
    out = Path(cfg["OUTPUT_PATH"])
    out.mkdir(parents=True, exist_ok=resume)
    path = out / "last.pt"
    grid = Grid(cfg)
    training = grid.subset("TRAIN", cfg["NUM_SAMPLES_TRAIN"])
    validation = grid.subset("TEST", cfg["NUM_SAMPLES_TEST"])
    if not cfg["DATA_LOADING"]["TOY"]:
        train_paths = {Path(entry[0]).resolve() for entry in grid.manifest["TRAIN"]}
        if any(Path(entry[0]).resolve() in train_paths for entry in grid.manifest["TEST"]):
            raise ValueError("Train and test shards overlap")
    model = build_depth_field_model(grid.model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["LEARNING_RATE"], weight_decay=opt["WEIGHT_DECAY"])
    metadata = dict(
        **provenance(device),
        parameters=sum(p.numel() for p in model.parameters()),
        manifest=grid.manifest,
        model_config=grid.model_config.to_dict(),
    )
    step = 0
    history = []
    previous = 0.0
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if cfg != state["cfg"] or metadata["manifest"] != state["metadata"]["manifest"]:
            raise ValueError("Configuration or dataset changed")
        if metadata["source"] != state["metadata"]["source"]:
            raise ValueError("Source changed since checkpoint")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        torch.set_rng_state(state["rng"])
        if gpu:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        step = state["step"]
        history = state["history"]
        previous = history[-1]["seconds"]
        if (out / "history.json").exists():
            saved = json.loads((out / "history.json").read_text())
            if saved and saved[-1]["step"] == step:
                history = saved
                previous = saved[-1]["seconds"]
        del state
        if step >= opt["STEPS"]:
            raise ValueError("Run already complete")
    else:
        write_json(out / "config.json", cfg)
        write_json(out / "metadata.json", metadata)
    size = cfg["TRAIN_BATCH_SIZE"]
    accum = opt["ACCUMULATE"]
    stream = batches(len(training[0]), size, seed, step * accum)
    startup = time.perf_counter() - started
    last = step
    elapsed = 0.0
    loss_sum = 0.0
    while step < opt["STEPS"]:
        tick = time.perf_counter()
        step += 1
        lr = learning_rate(opt, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        for _ in range(accum):
            x, y = move(training, next(stream), device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=opt["BF16"]):
                micro = objective(model, method, x, y, grid.vocab.void_id) / accum
            micro.backward()
            loss += micro.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), opt["CLIP"], error_if_nonfinite=True)
        optimizer.step()
        if gpu:
            torch.cuda.synchronize(device)
        loss_sum += loss.item()
        elapsed += time.perf_counter() - tick
        done = step == opt["STEPS"]
        stop = time.perf_counter() >= deadline or step == stop_after
        check = step % opt["VALIDATE"] == 0 or done
        save = step % opt["CHECKPOINT"] == 0 or done or stop
        if not (check or save or step % opt["LOG"] == 0):
            continue
        row = dict(
            step=step,
            steps=step - last,
            train_loss=loss_sum / (step - last),
            lr=lr,
            train_s=elapsed,
            samples_s=(step - last) * size * accum / elapsed,
            validation_s=0.0,
            checkpoint_s=0.0,
            startup_s=startup,
        )
        startup = 0.0
        elapsed = loss_sum = 0.0
        last = step
        if check and not stop:
            tick = time.perf_counter()
            row.update(validate(model, grid, validation, device))
            row["validation_s"] = time.perf_counter() - tick
            stop = time.perf_counter() >= deadline
        row.update(
            peak_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
            seconds=previous + time.perf_counter() - started,
            complete=done,
        )
        row["gpu_hours"] = row["seconds"] / 3600 if gpu else 0.0
        history.append(row)
        if save or stop:
            tick = time.perf_counter()
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    model_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device) if gpu else None,
                    metadata=metadata,
                    cfg=cfg,
                    step=step,
                    history=history,
                    extra=dict(
                        model_config=metadata["model_config"],
                        depth_field=dict(
                            vocab=grid.vocab.to_dict(), dz_nm=grid.dz, depth_bins=grid.bins, max_thickness_nm=grid.dz * grid.bins
                        ),
                    ),
                ),
                tmp,
            )
            with tmp.open("rb+") as f:
                os.fsync(f.fileno())
            tmp.replace(path)
            row["checkpoint_s"] = time.perf_counter() - tick
        row["seconds"] = previous + time.perf_counter() - started
        row["gpu_hours"] = row["seconds"] / 3600 if gpu else 0.0
        write_json(out / "history.json", history)
        print(json.dumps(row), flush=True)
        if stop:
            break
    return history


def main():
    """Launch one explicitly selected experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("method", choices=SOURCE, nargs="?", help="Override EXPERIMENT.METHOD")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(settings(args.profile, args.method, args.set), args.resume)


if __name__ == "__main__":
    main()
