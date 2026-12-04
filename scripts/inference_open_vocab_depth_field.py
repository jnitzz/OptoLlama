from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import torch
import tqdm  # type: ignore[import-untyped]

import optollama.data
import optollama.evaluation.simulation
import optollama.model
import optollama.utils
from optollama.model.open_vocab_depth_field_length import (
    LENGTH_DFM_PROCESSES,
    REVISABLE_LENGTH_DFM_PROCESS,
    OpenVocabularyLengthDFM,
    OpenVocabularyRevisableLengthDFM,
)
from scripts.inference_open_layer_flow import tmm_vocabulary_for_candidates


def parse_args() -> argparse.Namespace:
    """Parse inference, condition, and material-bank overrides."""
    parser = argparse.ArgumentParser(description="Sample the open-vocabulary continuous-time depth-field model.")
    parser.add_argument("--config", default="configs/depth_field_open_vocab_01.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--target", default=None, help="Single target CSV/JSON. Defaults to TARGET from the config.")
    source.add_argument("--split", choices=("train", "test"), default=None, help="Evaluate a configured dataset split.")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum split samples; defaults to NUM_SAMPLES_TEST.")
    parser.add_argument("--start-index", type=int, default=0, help="Start of a contiguous split subset (sharded loading only).")
    parser.add_argument("--batch-size", type=int, default=1, help="Target spectra per split-evaluation batch.")
    parser.add_argument(
        "--layer-count-mode", choices=("predicted", "reference"),
        help="Joint DFM split diagnostic: hold sampling shapes fixed and use predicted or reference counts.",
    )
    depth = parser.add_mutually_exclusive_group()
    depth.add_argument("--thickness-mode", choices=("predicted", "reference"),
                       help="Length DFM: reference depth is a split diagnostic; for Run 09 it is a hint, not a fixed length.")
    depth.add_argument("--thickness-nm", type=float, help="Length DFM single-target override on the 5 nm grid (a hint for Run 09).")
    trajectory = parser.add_mutually_exclusive_group()
    trajectory.add_argument(
        "--reference-thickness", action="store_true",
        help="With reference counts, follow the forward-noised reference thicknesses and generate only materials.",
    )
    trajectory.add_argument(
        "--reference-materials", action="store_true",
        help="With reference counts, reveal reference labels at scheduled material jumps and generate only thicknesses.",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--materials-dir", default=None)
    parser.add_argument(
        "--candidate-materials", default=None, help="Comma-separated material names; default is the training catalog."
    )
    parser.add_argument(
        "--query-bands",
        default=None,
        help="Observed wavelength bands in nm, for example 400:700,900:1100; required for a disjoint target.",
    )
    parser.add_argument(
        "--query-mode", choices=("full", "window", "dual"), default=None, help="Split-evaluation query mode."
    )
    parser.add_argument("--angle-deg", type=float, default=None)
    parser.add_argument("--polarization", choices=("s", "p"), default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--mc-batch-size", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--remask-strategy", choices=("random", "confidence"), default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tmm-device", default=None, help="Override the device for exact TMM only (for example, cpu).")
    parser.add_argument(
        "--fp32-matmul-precision", choices=("highest", "high"), default=None,
        help="Permit TF32-capable model matmuls with 'high'; the complex128 TMM solver is unchanged.",
    )
    parser.add_argument("--save", default=None)
    parser.add_argument(
        "--record-spectra",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For split evaluation, save target and best-candidate RAT arrays.",
    )
    parser.add_argument(
        "--record-fields",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For split evaluation, save target and best-candidate material runs.",
    )
    parser.add_argument(
        "--record-all-fields", action="store_true",
        help="For split evaluation, also save every proposal stack in MC order.",
    )
    parser.add_argument(
        "--full-grid-metrics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also score split samples on the original wavelength grid (defaults to EVAL.FULL_GRID_METRICS).",
    )
    parser.add_argument(
        "--save-every", type=int, default=10, help="Checkpoint split results after this many new targets; 0 disables."
    )
    parser.add_argument("--resume-output", action="store_true", help="Resume split evaluation from an existing --save JSON.")
    return parser.parse_args()


def nested(mapping: dict[str, Any], *path: str, default: Any = None) -> Any:
    """Read one value from a nested mapping."""
    value: Any = mapping
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def parse_query_bands(value: str | None) -> tuple[tuple[float, float], ...]:
    """Parse one or two ordered, disjoint wavelength intervals."""
    if value is None:
        return ()
    try:
        bands = tuple(tuple(float(part) for part in item.split(":")) for item in value.split(","))
    except ValueError as error:
        raise ValueError("--query-bands must use start:stop[,start:stop] in nm.") from error
    if not 1 <= len(bands) <= 2 or any(len(band) != 2 for band in bands):
        raise ValueError("--query-bands requires one or two start:stop intervals.")
    if any(not (math.isfinite(start) and math.isfinite(stop)) or start <= 0 or start >= stop for start, stop in bands):
        raise ValueError("Query bands must have positive, increasing endpoints.")
    if len(bands) == 2 and bands[0][1] >= bands[1][0]:
        raise ValueError("Query bands must be ordered and disjoint.")
    return bands


def target_query(
    target_rat: torch.Tensor,
    target_wavelengths: torch.Tensor,
    *,
    points: int,
    bands: tuple[tuple[float, float], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample only observed bands, never an unmeasured gap."""
    if not bands:
        gaps = torch.diff(target_wavelengths)
        if gaps.numel() and float(gaps.max()) > max(20.0, 4.0 * float(gaps.median())):
            raise ValueError("Target has a wavelength gap; specify its observed intervals with --query-bands.")
        bands = ((float(target_wavelengths[0]), float(target_wavelengths[-1])),)
    for start, stop in bands:
        inside = (target_wavelengths >= start) & (target_wavelengths <= stop)
        if int(inside.sum()) < 2:
            raise ValueError(f"Query band {start:g}:{stop:g} nm needs at least two target measurements.")
        measured = target_wavelengths[inside]
        if float(measured[0]) > start + 1.0e-3 or float(measured[-1]) < stop - 1.0e-3:
            raise ValueError(f"Query band {start:g}:{stop:g} nm extends beyond its measured target points.")
    query_wavelengths = optollama.data.coordinate_query_wavelengths(
        target_wavelengths, points=points, mode="coordinate_custom", bands=bands
    )
    query_rat = optollama.data.interpolate_query_spectra(target_rat.unsqueeze(0), target_wavelengths, query_wavelengths)[0]
    return query_rat, query_wavelengths


def local_fields_to_runs(
    fields: torch.Tensor,
    candidate_names: Sequence[str],
    *,
    void_id: int,
    dz_nm: float,
) -> list[list[dict[str, float | str]]]:
    """Convert candidate-local depth labels to contiguous physical runs."""
    batches: list[list[dict[str, float | str]]] = []
    for row in fields.detach().cpu().tolist():
        runs: list[dict[str, float | str]] = []
        start = 0
        while start < len(row):
            material_id = int(row[start])
            stop = start + 1
            while stop < len(row) and int(row[stop]) == material_id:
                stop += 1
            if material_id != void_id:
                if not 0 <= material_id < len(candidate_names):
                    raise ValueError(f"Sampled invalid local material id {material_id}.")
                runs.append({"material": candidate_names[material_id], "thickness_nm": (stop - start) * dz_nm})
            start = stop
        batches.append(runs)
    return batches


RAT_CHANNELS = ("R", "A", "T")


def candidate_bank_names(
    candidate_global_ids: torch.Tensor,
    candidate_mask: torch.Tensor,
    catalog_names: Sequence[str],
) -> list[tuple[str, ...]]:
    """Resolve each batch row's padded local material bank to names."""
    banks: list[tuple[str, ...]] = []
    for ids, mask in zip(candidate_global_ids.detach().cpu(), candidate_mask.detach().cpu(), strict=True):
        selected: list[str] = []
        for global_id in ids[mask].tolist():
            index = int(global_id)
            if not 0 <= index < len(catalog_names):
                raise ValueError(f"Candidate global material id {index} is outside the catalog.")
            selected.append(str(catalog_names[index]))
        if not selected:
            raise ValueError("A split-evaluation sample has an empty candidate material bank.")
        banks.append(tuple(selected))
    return banks


def apply_fixed_candidate_bank(
    batch: dict[str, torch.Tensor],
    candidate_curves: torch.Tensor,
    *,
    max_candidates: int,
    selected_global_ids: torch.Tensor | None = None,
    joint: bool = False,
) -> dict[str, torch.Tensor]:
    """Remap collated fields and conditions to one catalog-ordered material bank."""
    candidate_count = int(candidate_curves.shape[0])
    if candidate_count <= 0 or candidate_count > max_candidates:
        raise ValueError(f"Fixed candidate bank has {candidate_count} materials; supported maximum is {max_candidates}.")
    field_key = "material_targets" if joint else "clean_fields"
    old_fields = batch[field_key].long()
    old_global_ids = batch["candidate_global_ids"].long()
    is_material = batch["layer_mask"] if joint else old_fields < max_candidates
    old_local_ids = old_fields.clamp(min=0, max=max_candidates - 1)
    remapped = old_global_ids.gather(1, old_local_ids)
    if selected_global_ids is not None:
        selected = selected_global_ids.long().reshape(-1)
        if len(selected) != candidate_count:
            raise ValueError("Selected global IDs must match the fixed candidate bank.")
        lookup_size = max(int(old_global_ids.max()), int(selected.max())) + 1
        lookup = torch.full((lookup_size,), -1, dtype=torch.long, device=old_fields.device)
        present = selected >= 0
        lookup[selected[present]] = torch.arange(candidate_count, device=old_fields.device)[present]
        remapped = lookup[remapped.clamp_min(0)]
    if bool((is_material & (remapped < 0)).any()):
        raise ValueError("A clean field points to padding in its collated candidate bank.")
    remapped_fields = torch.where(is_material, remapped, torch.full_like(remapped, -100 if joint else max_candidates))

    batch_size = int(old_fields.shape[0])
    fixed_nk = candidate_curves.new_zeros((max_candidates, *candidate_curves.shape[1:]))
    fixed_nk[:candidate_count] = candidate_curves
    fixed_mask = torch.zeros(max_candidates, dtype=torch.bool)
    fixed_mask[:candidate_count] = True
    fixed_ids = torch.full((max_candidates,), -1, dtype=torch.long)
    fixed_ids[:candidate_count] = torch.arange(candidate_count)
    updated = dict(batch)
    updated[field_key] = remapped_fields
    updated["candidate_nk"] = fixed_nk.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
    updated["candidate_mask"] = fixed_mask.unsqueeze(0).expand(batch_size, -1).clone()
    updated["candidate_global_ids"] = fixed_ids.unsqueeze(0).expand(batch_size, -1).clone()
    return updated


def _distribution(values: Sequence[float]) -> dict[str, float | None]:
    """Return compact scalar distribution statistics for JSON output."""
    if not values:
        return {"mean": None, "median": None, "p90": None, "min": None, "max": None}
    tensor = torch.tensor(list(values), dtype=torch.float64)
    return {
        "mean": float(tensor.mean()),
        "median": float(torch.quantile(tensor, 0.5)),
        "p90": float(torch.quantile(tensor, 0.9)),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
    }


def summarize_split_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate single-draw, mean-candidate, and oracle best-of-MC RAT errors."""
    summary: dict[str, Any] = {
        "num_samples": len(records),
        "rat_mae": {
            "single_draw": _distribution([float(record["single_draw_mae"]) for record in records]),
            "mean_candidate": _distribution([float(record["mean_candidate_mae"]) for record in records]),
            "best_of_mc": _distribution([float(record["best_mae"]) for record in records]),
        },
        "channel_mae_mean": {},
    }
    for metric in ("single_draw_channel_mae", "mean_candidate_channel_mae", "best_channel_mae"):
        summary["channel_mae_mean"][metric.removesuffix("_channel_mae")] = {
            channel: (
                float(torch.tensor([float(record[metric][channel]) for record in records]).mean()) if records else None
            )
            for channel in RAT_CHANNELS
        }
    if records and all("full_grid" in record for record in records):
        summary["full_grid"] = summarize_split_records([record["full_grid"] for record in records])
    if records and all("query_selected_mae" in record for record in records):
        summary["query_selected_mae"] = _distribution([float(record["query_selected_mae"]) for record in records])
    return summary


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write restartable evaluation state without exposing a partial JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def split_paths(cfg: dict[str, Any], split: str) -> list[str]:
    """Return configured train/test dataset paths from the flattened config."""
    prefix = "DATA_PATH_TRAIN" if split == "train" else "DATA_PATH_TEST"
    paths = sorted(str(value) for key, value in cfg.items() if key == prefix or key.startswith(f"{prefix}_"))
    if not paths:
        raise KeyError(f"No configured {prefix} paths were found.")
    return paths


def make_split_loader(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    block: dict[str, Any],
    catalog: optollama.data.MaterialCatalog,
    idx_to_token: dict[int, str],
    eos_idx: int,
    pad_idx: int,
    msk_idx: int,
    *,
    joint: bool = False,
) -> tuple[torch.utils.data.DataLoader, int]:
    """Build a deterministic, single-process loader for held-out RAT evaluation."""
    if args.split is None:
        raise ValueError("A dataset split is required.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.split == "train" and args.max_samples is None:
        raise ValueError("--split train requires --max-samples to avoid unintentionally evaluating the full training set.")
    default_samples = cfg["NUM_SAMPLES_TEST"] if args.split == "test" else cfg["NUM_SAMPLES_TRAIN"]
    subset_n = int(args.max_samples if args.max_samples is not None else default_samples)
    if subset_n <= 0:
        raise ValueError("--max-samples must be positive.")

    bank = nested(block, "MATERIAL_BANK", default={}) or {}
    grid = nested(block, "GRID", default={}) or {}
    optical = nested(block, "OPTICAL_CONDITION", default={}) or {}
    query = nested(block, "QUERY", default={}) or {}
    score_full_grid = (
        bool(args.full_grid_metrics)
        if args.full_grid_metrics is not None
        else bool(nested(block, "EVAL", "FULL_GRID_METRICS", default=False))
    )
    wavelengths = cfg["WAVELENGTHS"]
    coordinate_query = bool(query.get("ENABLED", False))
    query_points = int(query.get("POINTS", len(wavelengths))) if coordinate_query else len(wavelengths)
    query_bands = parse_query_bands(args.query_bands) if coordinate_query else ()
    query_mode = "custom" if query_bands else str(args.query_mode or "full")
    collator_type = optollama.data.OpenLayerJointDFMCollator if joint else optollama.data.OpenVocabularyDepthFieldCollator
    geometry = (
        {"min_layer_nm": float(nested(block, "THICKNESS", "MIN_NM", default=1.0)),
         "max_total_nm": float(nested(block, "THICKNESS", "MAX_TOTAL_NM", default=10_000.0))}
        if joint else {"dz_nm": float(grid.get("DZ_NM", 5.0)), "max_total_nm": float(grid.get("MAX_THICKNESS_NM", 10_000.0))}
    )
    if nested(block, "DENOISING", "PROCESS") in LENGTH_DFM_PROCESSES:
        geometry["supervise_empty"] = True
    collator = collator_type(
        wavelengths_nm=wavelengths,
        catalog=catalog,
        idx_to_token=idx_to_token,
        eos_idx=eos_idx,
        pad_idx=pad_idx,
        msk_idx=msk_idx,
        channels=RAT_CHANNELS,
        max_layers=int(block.get("MAX_LAYERS", 100)),
        max_candidates=int(bank.get("MAX_CANDIDATES", 24)),
        min_query_points=query_points,
        max_query_points=query_points,
        query_sampling=f"coordinate_{query_mode}" if coordinate_query else "full",
        query_band_min_nm=float(query.get("MIN_BAND_NM", 100.0)),
        query_band_max_nm=float(query.get("MAX_BAND_NM", 900.0)),
        query_bands=query_bands,
        randomize_candidates=False,
        random_distractors=bool(bank.get("RANDOM_DISTRACTORS", True)),
        holdout_materials=(),
        coverage_tolerance_nm=float(bank.get("MATERIAL_COVERAGE_TOLERANCE_NM", 100.0)),
        seed=int(args.seed if args.seed is not None else cfg.get("SEED", 0)) + 10_000,
        incidence_angle_deg=float(optical.get("ANGLE_DEG", 0.0)),
        polarization=str(optical.get("POLARIZATION", "s")),
        include_source_spectrum=score_full_grid,
        **geometry,
    )
    paths = split_paths(cfg, args.split)
    workers = int(args.num_workers if args.num_workers is not None else cfg.get("NUM_WORKERS", 0))
    if bool(cfg.get("SHARDED_LOADING", False)):
        dataset: torch.utils.data.Dataset = optollama.data.ShardedSpectraDataset(
            paths,
            split=args.split,
            subset_n=subset_n,
            start_index=args.start_index,
            rank=0,
            world_size=1,
            seed=int(args.seed if args.seed is not None else cfg.get("SEED", 0)),
            shuffle=False,
        )
        workers = 0
    else:
        if args.start_index:
            raise ValueError("--start-index requires sharded loading.")
        eager: torch.utils.data.Dataset = optollama.data.SpectraDataset(paths)
        dataset = torch.utils.data.Subset(eager, range(min(subset_n, len(eager))))
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collator,
    )
    return loader, len(dataset)


def _repeat_rows(value: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    """Repeat complete batch rows in target-major order and move them to a device."""
    return value.repeat_interleave(count, dim=0).to(device, non_blocking=True)


def _channel_mapping(values: torch.Tensor) -> dict[str, float]:
    """Convert one three-channel error tensor to a named JSON mapping."""
    return {channel: float(values[index]) for index, channel in enumerate(RAT_CHANNELS)}


def joint_sample_runs(
    model: optollama.model.OpenLayerJointDFM, catalog: optollama.data.MaterialCatalog, settings: dict[str, Any],
) -> tuple[list[list[dict[str, Any]]], list[int]]:
    """Decode sampled slots into physical runs without quantizing thicknesses."""
    sample = model.sample(**settings)
    ids, thickness, counts, mask = (value.cpu() for value in sample)
    global_ids = torch.arange(len(catalog.names)).expand(len(ids), -1)
    return optollama.data.layer_batch_to_runs(ids, thickness, global_ids, catalog, mask, merge_adjacent=False), counts.tolist()


def summarize_length_timing(rows: list[dict], tmm_seconds: float) -> dict[str, Any]:
    """Aggregate measured bucket latency independently of exact-TMM scoring."""
    buckets: dict[int, dict[str, float | int]] = {}
    for row in rows:
        key = row["bucket_patches"]
        bucket = buckets.setdefault(key, {"candidates": 0, "denoise_seconds": 0.0, "candidate_patches": 0})
        bucket["candidates"] += row["candidates"]
        bucket["denoise_seconds"] += row["denoise_seconds"]
        bucket["candidate_patches"] += row["processed_patches"] * row["candidates"]
    return {
        "tmm_seconds": tmm_seconds,
        "buckets": [
            {"bucket_max_patches": key, **bucket,
             "mean_processed_patches": bucket["candidate_patches"] / bucket["candidates"],
             "seconds_per_candidate": bucket["denoise_seconds"] / bucket["candidates"]}
            for key, bucket in sorted(buckets.items())
        ],
    }


def execution_profile(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    """Record opt-in compute settings and keep older result files compatible."""
    if args.tmm_device is None and args.fp32_matmul_precision is None:
        return {}
    return {
        "execution_profile": {
            "model_device": str(device),
            "tmm_device": str(args.tmm_device or device),
            "fp32_matmul_precision": torch.get_float32_matmul_precision(),
        }
    }


@torch.inference_mode()
def evaluate_split(
    *,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    block: dict[str, Any],
    model: optollama.model.OpenVocabularyDepthFieldDiffusion | optollama.model.OpenLayerJointDFM,
    model_config: optollama.model.OpenVocabularyDepthFieldConfig | optollama.model.OpenLayerJointDFMConfig,
    catalog: optollama.data.MaterialCatalog,
    source_catalog: optollama.data.MaterialCatalog,
    candidate_names: Sequence[str],
    tokens: Sequence[str],
    wavelengths: torch.Tensor,
    idx_to_token: dict[int, str],
    token_to_idx: dict[str, int],
    eos_idx: int,
    pad_idx: int,
    msk_idx: int,
    device: torch.device,
    corruption: optollama.model.DepthFieldCorruptionConfig,
    angle: float,
    polarization: str,
    steps: int,
    remask: str,
    dz_nm: float,
    checkpoint_step: int | None = None,
) -> Path:
    """Generate candidate fields for a split and score their exact-TMM RAT spectra."""
    if args.split is None:
        raise ValueError("A split is required for split evaluation.")
    if args.mc_samples <= 0 or (args.mc_batch_size is not None and args.mc_batch_size <= 0):
        raise ValueError("--mc-samples and --mc-batch-size must be positive.")
    if args.save_every < 0:
        raise ValueError("--save-every cannot be negative.")
    if args.resume_output and not args.save:
        raise ValueError("--resume-output requires an explicit --save path.")
    evaluation_seed = int(args.seed if args.seed is not None else cfg.get("SEED", 0))
    mc_batch = max(1, int(args.mc_batch_size or args.mc_samples))
    score_full_grid = (
        bool(args.full_grid_metrics)
        if args.full_grid_metrics is not None
        else bool(nested(block, "EVAL", "FULL_GRID_METRICS", default=False))
    )

    joint = isinstance(model, optollama.model.OpenLayerJointDFM)
    variable_length = isinstance(model, OpenVocabularyLengthDFM)
    revisable_length = isinstance(model, OpenVocabularyRevisableLengthDFM)
    count_mode = args.layer_count_mode
    count_key = "applied_layer_count" if count_mode == "reference" else "predicted_layer_count"
    thickness_mode = (args.thickness_mode or "predicted") if variable_length else (
        "reference_trajectory" if args.reference_thickness else None
    )
    material_mode = "reference_trajectory" if args.reference_materials else None
    diagnostic = {"layer_count_mode": count_mode, "checkpoint_step": checkpoint_step} if count_mode is not None else {}
    diagnostic.update(execution_profile(args, device))
    tmm_device = torch.device(args.tmm_device or device)
    if thickness_mode is not None:
        diagnostic["thickness_mode"] = thickness_mode
    if material_mode is not None:
        diagnostic["material_mode"] = material_mode
    process = model.process if variable_length else (
        "joint_layer_dfm" if joint else ("discrete_flow" if isinstance(model, optollama.model.OpenVocabularyDepthFieldDFM) else "remask")
    )
    if variable_length:
        diagnostic["checkpoint_step"] = checkpoint_step
    if revisable_length:
        diagnostic["length_revision"] = model.length_revision_config()
    loader, dataset_size = make_split_loader(args, cfg, block, source_catalog, idx_to_token, eos_idx, pad_idx, msk_idx, joint=joint)
    token_materials = set(optollama.data.material_names_from_tokens(tokens))
    unsupported = sorted(set(candidate_names) - token_materials)
    if unsupported:
        raise ValueError(f"Exact TMM split scoring cannot map these candidates to tokens: {unsupported}")
    depth_vocab = optollama.data.build_depth_field_vocab(tokens, token_to_idx)
    material_to_token_id = {name: depth_vocab.token_options[name][0].token_id for name in candidate_names}
    coordinate_query = joint or model_config.query_spectrum
    query_mode = "custom" if args.query_bands else str(args.query_mode or "full")
    query_bands = parse_query_bands(args.query_bands)
    if not coordinate_query and (args.query_bands or args.query_mode):
        raise ValueError("This checkpoint does not support wavelength queries.")
    coverage_tolerance = float(nested(block, "MATERIAL_BANK", "MATERIAL_COVERAGE_TOLERANCE_NM", default=100.0))
    source_name_to_id = source_catalog.name_to_index
    selected_global_ids = torch.tensor([source_name_to_id.get(name, -1) for name in candidate_names], dtype=torch.long)
    source_allowed = torch.zeros(len(source_catalog.names), dtype=torch.bool)
    source_allowed[selected_global_ids[selected_global_ids >= 0]] = True
    cfg["INCIDENCE_ANGLE"] = angle
    cfg["REALISTIC_TMM"] = {
        "ENABLED": True,
        "ANGLES": [angle],
        "ANGLE_WEIGHTS": [1.0],
        "POLARIZATIONS": [polarization],
        "JITTER_REALIZATIONS": 1,
        "THICKNESS_JITTER_NM": 0.0,
    }
    query_cache: dict[tuple[float, ...], tuple[torch.Tensor, optollama.evaluation.simulation.TMMContext]] = {}

    def query_context(query_wavelengths: torch.Tensor):
        key = tuple(float(value) for value in query_wavelengths.tolist())
        if key not in query_cache:
            curves = catalog.interpolate(query_wavelengths, coverage_tolerance_nm=coverage_tolerance)
            cfg["WAVELENGTHS"] = query_wavelengths
            context = optollama.evaluation.simulation.TMMContext.make(cfg, idx_to_token, tmm_device)
            query_cache[key] = (curves, context)
        return query_cache[key]

    full_tmm_ctx = None
    if score_full_grid:
        cfg["WAVELENGTHS"] = wavelengths
        full_tmm_ctx = optollama.evaluation.simulation.TMMContext.make(cfg, idx_to_token, tmm_device)

    output_dir = Path(block.get("OUT_DIR") or cfg["OUTPUT_PATH"])
    save_path = (
        Path(args.save)
        if args.save
        else output_dir / f"rat-{args.split}-{datetime.now().strftime('%y%m%d-%H%M')}.json"
    )
    records: list[dict[str, Any]] = []
    invalid_sample_indices: list[int] = []
    timing_rows: list[dict] = []
    tmm_seconds = 0.0
    if args.resume_output and save_path.is_file():
        previous = json.loads(save_path.read_text(encoding="utf-8"))
        if previous.get("mode") != "split" or previous.get("split") != args.split:
            raise ValueError(f"Cannot resume {save_path}: it is not a matching {args.split!r} split result.")
        if str(previous.get("checkpoint")) != str(args.checkpoint):
            raise ValueError(f"Cannot resume {save_path}: checkpoint path differs from --checkpoint.")
        expected_settings = {
            "denoising_process": process,
            "weights": args.weights,
            "sampling_steps": steps,
            "mc_samples": int(args.mc_samples),
            "mc_batch_size": mc_batch,
            "batch_size": int(args.batch_size),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "deterministic": bool(args.deterministic),
            "remask_strategy": remask,
            "angle_deg": angle,
            "polarization": polarization,
            "candidate_materials": list(candidate_names),
            "record_spectra": bool(args.record_spectra),
            "record_fields": bool(args.record_fields),
            "seed": evaluation_seed,
            "dataset_size": dataset_size,
            "layer_count_mode": count_mode,
            "thickness_mode": thickness_mode,
            "material_mode": material_mode,
            "execution_profile": diagnostic.get("execution_profile"),
            **diagnostic,
        }
        if coordinate_query:
            expected_settings.update({"query_mode": query_mode, "query_bands": [list(band) for band in query_bands]})
        changed = [
            key for key, value in expected_settings.items()
            if previous.get(key, "remask" if key == "denoising_process" else None) != value
        ]
        if bool(previous.get("full_grid_metrics", False)) != score_full_grid:
            changed.append("full_grid_metrics")
        if bool(previous.get("record_all_fields", False)) != args.record_all_fields:
            changed.append("record_all_fields")
        if previous.get("start_index", 0) != args.start_index:
            changed.append("start_index")
        if changed:
            raise ValueError(f"Cannot resume {save_path}: evaluation settings changed: {changed}")
        records = list(previous.get("samples") or [])
        invalid_sample_indices = [int(value) for value in previous.get("invalid_sample_indices") or []]
        if variable_length:
            timing_rows = list(previous.get("length_timing_batches") or [])
            tmm_seconds = float(previous.get("length_timing", {}).get("tmm_seconds", 0.0))
        print(f"Resuming {save_path} with {len(records):,} completed samples.")
    completed = {int(record["sample_index"]) for record in records}
    known_invalid = set(invalid_sample_indices)

    def payload() -> dict[str, Any]:
        ordered = sorted(records, key=lambda record: int(record["sample_index"]))
        result = {
            "mode": "split",
            "split": args.split,
            "checkpoint": str(args.checkpoint),
            "weights": args.weights,
            "continuous_time": True,
            "denoising_process": process,
            **diagnostic,
            "discrete_flow_source": model.flow_config.to_dict() if isinstance(model, optollama.model.OpenVocabularyDepthFieldDFM) else None,
            "sampling_steps": steps,
            "mc_samples": int(args.mc_samples),
            "mc_batch_size": mc_batch,
            "batch_size": int(args.batch_size),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "deterministic": bool(args.deterministic),
            "remask_strategy": remask,
            "seed": evaluation_seed,
            "angle_deg": angle,
            "polarization": polarization,
            "rat_channel_order": list(RAT_CHANNELS),
            "wavelengths_nm": None if coordinate_query else wavelengths.tolist(),
            "full_grid_metrics": score_full_grid,
            "full_grid_wavelengths_nm": wavelengths.tolist() if score_full_grid else None,
            "query_mode": query_mode if coordinate_query else None,
            "query_bands": [list(band) for band in query_bands] if coordinate_query else None,
            "candidate_materials": list(candidate_names),
            "candidate_bank_mode": "fixed catalog order",
            "record_spectra": bool(args.record_spectra),
            "record_fields": bool(args.record_fields),
            "best_of_mc_selection": "oracle exact-TMM minimum RAT MAE",
            "full_grid_best_of_mc_selection": "oracle full-grid exact-TMM minimum RAT MAE" if score_full_grid else None,
            "dataset_size": dataset_size,
            "invalid_sample_indices": sorted(known_invalid),
            "summary": summarize_split_records(ordered),
            "samples": ordered,
        }
        if args.record_all_fields:
            result["record_all_fields"] = True
        if args.start_index:
            result["start_index"] = args.start_index
        if joint:
            legacy_rows = [row for row in ordered if row["target_layer_count"] > 0]
            result["summary"]["nonempty_reference"] = summarize_split_records(legacy_rows)
            for key in (count_key, "best_physical_layer_count", "best_total_thickness_nm"):
                result["summary"][key] = _distribution([row[key] for row in ordered])
            if score_full_grid and ordered:
                for key in (count_key, "total_thickness_nm"):
                    result["summary"]["full_grid"][key] = _distribution([row["full_grid"][key] for row in ordered])
        if variable_length:
            result["length_timing"] = summarize_length_timing(timing_rows, tmm_seconds)
            result["length_timing_batches"] = timing_rows
            for key in ("reference_thickness_nm", "best_total_thickness_nm"):
                result["summary"][key] = _distribution([row[key] for row in ordered])
            nonempty = [row for row in ordered if row["reference_thickness_nm"] > 0]
            if nonempty:
                result["summary"]["nonempty_reference"] = summarize_split_records(nonempty)
        return result


    saved_count = len(records)
    progress = tqdm.tqdm(loader, total=math.ceil(dataset_size / int(args.batch_size)), desc=f"RAT {args.split}")
    for raw in progress:
        raw_indices = raw["sample_indices"].tolist()
        raw_fields = raw["material_targets" if joint else "clean_fields"].long()
        material_bins = raw["layer_mask"] if joint else raw_fields < model_config.max_candidates
        global_fields = raw["candidate_global_ids"].gather(
            1, raw_fields.clamp(min=0, max=model_config.max_candidates - 1)
        )
        supported = (~material_bins | source_allowed[global_fields.clamp_min(0)]).all(dim=1)
        valid_rows = raw["sample_mask"] & supported
        for sample_index, valid in zip(raw_indices, valid_rows.tolist(), strict=True):
            if not bool(valid):
                known_invalid.add(int(sample_index))
        keep = torch.tensor(
            [
                bool(valid) and int(sample_index) not in completed
                for sample_index, valid in zip(raw_indices, valid_rows.tolist(), strict=True)
            ],
            dtype=torch.bool,
        )
        if not bool(keep.any()):
            continue
        batch_wavelengths = raw["wavelengths_nm"][0]
        candidate_curves, tmm_ctx = query_context(batch_wavelengths)
        batch = apply_fixed_candidate_bank(
            {key: value[keep] for key, value in raw.items()},
            candidate_curves,
            max_candidates=model_config.max_candidates,
            selected_global_ids=selected_global_ids,
            joint=joint,
        )
        batch_size = int(batch["sample_indices"].shape[0])
        if joint:
            batch["incidence_angle_deg"].fill_(angle)
            batch["polarization_id"].fill_(int(polarization == "p"))
        batch_seed = evaluation_seed + int(batch["sample_indices"][0]) * 1_000_003
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)
        banks = [tuple(candidate_names)] * batch_size
        target_rat = batch["target_spectrum_rat"].transpose(1, 2).contiguous().cpu()
        full_target_rat = batch["source_spectrum_rat"].transpose(1, 2).contiguous().cpu() if score_full_grid else None
        if not args.record_fields:
            target_runs = []
        elif joint:
            target_runs = optollama.data.layer_batch_to_runs(
                batch["material_targets"], batch["thickness_nm"], batch["candidate_global_ids"], catalog, batch["layer_mask"],
                merge_adjacent=False,
            )
        else:
            target_runs = [
                local_fields_to_runs(
                    batch["clean_fields"][row : row + 1],
                    banks[row],
                    void_id=model_config.max_candidates,
                    dz_nm=dz_nm,
                )[0]
                for row in range(batch_size)
            ]
        mae_chunks: list[torch.Tensor] = []
        channel_mae_chunks: list[torch.Tensor] = []
        predicted_chunks: list[torch.Tensor] = []
        full_mae_chunks: list[torch.Tensor] = []
        full_channel_mae_chunks: list[torch.Tensor] = []
        full_predicted_chunks: list[torch.Tensor] = []
        runs_by_target: list[list[list[dict[str, float | str]]]] = [[] for _ in range(batch_size)]
        counts_by_target: list[list[int]] = [[] for _ in range(batch_size)]
        hint_chunks: list[torch.Tensor] = []
        capacity_chunks: list[torch.Tensor] = []
        reference_counts = batch["layer_mask"].sum(dim=1) if count_mode == "reference" else None
        reference_bins = (batch["clean_fields"] != model.void_id).sum(dim=1) if variable_length else None

        for mc_start in range(0, args.mc_samples, mc_batch):
            count = min(mc_batch, args.mc_samples - mc_start)
            settings = dict(
                spectra=_repeat_rows(batch["target_spectrum"].transpose(1, 2), count, device),
                wavelengths_nm=_repeat_rows(batch["wavelengths_nm"], count, device),
                candidate_nk=_repeat_rows(batch["candidate_nk"], count, device),
                candidate_mask=_repeat_rows(batch["candidate_mask"], count, device),
                incidence_angle_deg=_repeat_rows(batch["incidence_angle_deg"], count, device),
                polarization_id=_repeat_rows(batch["polarization_id"], count, device),
                steps=steps,
                temperature=args.temperature,
                top_k=args.top_k,
                deterministic=args.deterministic,
            )
            if joint:
                if count_mode is not None:
                    settings["fixed_layer_slots"] = True
                if reference_counts is not None:
                    settings["reference_layer_counts"] = _repeat_rows(reference_counts, count, device)
                if args.reference_thickness:
                    settings["reference_thickness_nm"] = _repeat_rows(batch["thickness_nm"], count, device)
                if args.reference_materials:
                    settings["reference_material_ids"] = _repeat_rows(batch["material_targets"], count, device)
                chunk_runs, counts = joint_sample_runs(model, catalog, settings)
            elif variable_length:
                applied = _repeat_rows(reference_bins, count, device) if thickness_mode == "reference" else None
                length_metadata = {} if revisable_length else None
                fields = model.sample(**settings, lengths=applied, timing=timing_rows, length_metadata=length_metadata).cpu()
                if length_metadata is not None:
                    hint_chunks.append(length_metadata["hint_bins"].reshape(batch_size, count))
                    capacity_chunks.append(length_metadata["capacity_bins"].reshape(batch_size, count))
                chunk_runs = local_fields_to_runs(fields, candidate_names, void_id=model.void_id, dz_nm=dz_nm)
            else:
                fields = model.sample(**settings, remask_strategy=remask, corruption_config=corruption).cpu()
                chunk_runs = local_fields_to_runs(fields, candidate_names, void_id=model_config.max_candidates, dz_nm=dz_nm)
            for row in range(batch_size):
                runs_by_target[row].extend(chunk_runs[row * count : (row + 1) * count])
                if joint:
                    counts_by_target[row].extend(counts[row * count : (row + 1) * count])
            started = perf_counter() if variable_length else 0.0
            predicted = optollama.evaluation.simulation.simulate_material_runs(
                chunk_runs,
                tmm_ctx,
                material_to_token_id=material_to_token_id,
                eos=eos_idx,
                pad=pad_idx,
                msk=msk_idx,
            ).cpu().reshape(batch_size, count, 3, -1)
            if variable_length:
                tmm_seconds += perf_counter() - started
            absolute_error = (predicted - target_rat.unsqueeze(1)).abs()
            mae_chunks.append(absolute_error.mean(dim=(2, 3)))
            channel_mae_chunks.append(absolute_error.mean(dim=3))
            if args.record_spectra:
                predicted_chunks.append(predicted)
            if full_tmm_ctx is not None and full_target_rat is not None:
                started = perf_counter() if variable_length else 0.0
                full_predicted = optollama.evaluation.simulation.simulate_material_runs(
                    chunk_runs,
                    full_tmm_ctx,
                    material_to_token_id=material_to_token_id,
                    eos=eos_idx,
                    pad=pad_idx,
                    msk=msk_idx,
                ).cpu().reshape(batch_size, count, 3, -1)
                if variable_length:
                    tmm_seconds += perf_counter() - started
                full_error = (full_predicted - full_target_rat.unsqueeze(1)).abs()
                full_mae_chunks.append(full_error.mean(dim=(2, 3)))
                full_channel_mae_chunks.append(full_error.mean(dim=3))
                if args.record_spectra:
                    full_predicted_chunks.append(full_predicted)

        mae_grid = torch.cat(mae_chunks, dim=1)
        channel_mae_grid = torch.cat(channel_mae_chunks, dim=1)
        predicted_grid = torch.cat(predicted_chunks, dim=1) if predicted_chunks else None
        full_mae_grid = torch.cat(full_mae_chunks, dim=1) if full_mae_chunks else None
        full_channel_mae_grid = torch.cat(full_channel_mae_chunks, dim=1) if full_channel_mae_chunks else None
        full_predicted_grid = torch.cat(full_predicted_chunks, dim=1) if full_predicted_chunks else None
        hint_grid = (torch.cat(hint_chunks, dim=1) * dz_nm).tolist() if hint_chunks else None
        capacity_grid = (torch.cat(capacity_chunks, dim=1) * dz_nm).tolist() if capacity_chunks else None
        for row in range(batch_size):
            sample_index = int(batch["sample_indices"][row])
            best_index = int(mae_grid[row].argmin())
            record: dict[str, Any] = {
                "sample_index": sample_index,
                "single_draw_mae": float(mae_grid[row, 0]),
                "mean_candidate_mae": float(mae_grid[row].mean()),
                "best_mae": float(mae_grid[row, best_index]),
                "best_mc_index": best_index,
                "candidate_mae": mae_grid[row].tolist(),
                "single_draw_channel_mae": _channel_mapping(channel_mae_grid[row, 0]),
                "mean_candidate_channel_mae": _channel_mapping(channel_mae_grid[row].mean(dim=0)),
                "best_channel_mae": _channel_mapping(channel_mae_grid[row, best_index]),
                "candidate_channel_mae": [
                    _channel_mapping(channel_mae_grid[row, mc_index]) for mc_index in range(args.mc_samples)
                ],
            }
            if coordinate_query:
                record["wavelengths_nm"] = batch_wavelengths.tolist()
            if args.record_fields:
                record["target_field_runs"] = target_runs[row]
                record["best_field_runs"] = runs_by_target[row][best_index]
            if args.record_all_fields:
                record["candidate_field_runs"] = runs_by_target[row]
            if joint:
                selected_runs = runs_by_target[row][best_index]
                record.update(
                    target_layer_count=int(batch["layer_mask"][row].sum()),
                    candidate_layer_counts=counts_by_target[row],
                    candidate_total_thickness_nm=[sum(float(layer["thickness_nm"]) for layer in run) for run in runs_by_target[row]],
                    best_physical_layer_count=len(selected_runs),
                    best_total_thickness_nm=sum(float(layer["thickness_nm"]) for layer in selected_runs),
                )
                record[count_key] = counts_by_target[row][best_index]
            if variable_length:
                thicknesses = [sum(layer["thickness_nm"] for layer in runs) for runs in runs_by_target[row]]
                record.update(
                    reference_thickness_nm=float(reference_bins[row]) * dz_nm,
                    candidate_total_thickness_nm=thicknesses,
                    best_total_thickness_nm=thicknesses[best_index],
                )
                if hint_grid is not None and capacity_grid is not None:
                    record.update(candidate_thickness_hint_nm=hint_grid[row], candidate_capacity_nm=capacity_grid[row])
            if predicted_grid is not None:
                record["target_spectra"] = target_rat[row].tolist()
                record["best_pred_spectra"] = predicted_grid[row, best_index].tolist()
            if full_mae_grid is not None and full_channel_mae_grid is not None and full_target_rat is not None:
                full_best_index = int(full_mae_grid[row].argmin())
                full_record = {
                    "single_draw_mae": float(full_mae_grid[row, 0]),
                    "mean_candidate_mae": float(full_mae_grid[row].mean()),
                    "best_mae": float(full_mae_grid[row, full_best_index]),
                    "best_mc_index": full_best_index,
                    "query_selected_mae": float(full_mae_grid[row, best_index]),
                    "candidate_mae": full_mae_grid[row].tolist(),
                    "single_draw_channel_mae": _channel_mapping(full_channel_mae_grid[row, 0]),
                    "mean_candidate_channel_mae": _channel_mapping(full_channel_mae_grid[row].mean(dim=0)),
                    "best_channel_mae": _channel_mapping(full_channel_mae_grid[row, full_best_index]),
                }
                if full_predicted_grid is not None:
                    full_record["target_spectra"] = full_target_rat[row].tolist()
                    full_record["best_pred_spectra"] = full_predicted_grid[row, full_best_index].tolist()
                if joint:
                    full_run = runs_by_target[row][full_best_index]
                    full_record.update(
                        physical_layer_count=len(full_run), total_thickness_nm=record["candidate_total_thickness_nm"][full_best_index],
                    )
                    full_record[count_key] = counts_by_target[row][full_best_index]
                    if args.record_fields:
                        full_record["best_field_runs"] = full_run
                if variable_length:
                    full_record["total_thickness_nm"] = record["candidate_total_thickness_nm"][full_best_index]
                    if hint_grid is not None and capacity_grid is not None:
                        full_record.update(
                            thickness_hint_nm=hint_grid[row][full_best_index], capacity_nm=capacity_grid[row][full_best_index],
                        )
                    if args.record_fields:
                        full_record["best_field_runs"] = runs_by_target[row][full_best_index]
                record["full_grid"] = full_record
            records.append(record)
            completed.add(sample_index)
        progress.set_postfix(best=f"{summarize_split_records(records)['rat_mae']['best_of_mc']['mean']:.4f}")
        if args.save_every > 0 and len(records) - saved_count >= args.save_every:
            save_json_atomic(save_path, payload())
            saved_count = len(records)

    final_payload = payload()
    save_json_atomic(save_path, final_payload)
    if not records:
        raise RuntimeError(f"The {args.split!r} split contained no valid samples to score.")
    summary = final_payload["summary"]["rat_mae"]
    print(f"Saved {len(records):,} exact-TMM split results -> {save_path}")
    if variable_length:
        print(f"Evaluated {len(records):,}/{dataset_size:,} targets ({thickness_mode} thickness).")
        profile = final_payload["length_timing"]
        for bucket in profile["buckets"]:
            print(
                f"Depth bucket <= {bucket['bucket_max_patches']} patches: "
                f"{bucket['mean_processed_patches']:.1f} mean processed patches, "
                f"{bucket['seconds_per_candidate']:.4f} s/candidate ({bucket['candidates']} candidates)."
            )
        print(f"Exact TMM time (query and full grid): {profile['tmm_seconds']:.3f} s.")
    if joint:
        joint_summary = final_payload["summary"]
        layer_summary = joint_summary.get("full_grid", joint_summary)
        thickness = layer_summary["total_thickness_nm" if score_full_grid else "best_total_thickness_nm"]["mean"]
        count_label = "applied reference" if count_mode == "reference" else "predicted"
        print(
            f"Evaluated {len(records):,}/{dataset_size:,} targets; "
            f"best-of-MC mean {count_label} count={layer_summary[count_key]['mean']:.2f}, "
            f"mean thickness={thickness:.2f} nm."
        )
    print(
        f"RAT MAE: single-draw mean={summary['single_draw']['mean']:.6f}, "
        f"candidate mean={summary['mean_candidate']['mean']:.6f}, "
        f"best-of-{args.mc_samples} mean={summary['best_of_mc']['mean']:.6f}, "
        f"median={summary['best_of_mc']['median']:.6f}, p90={summary['best_of_mc']['p90']:.6f}"
    )
    best_channels = final_payload["summary"]["channel_mae_mean"]["best"]
    print(
        "Best-of-MC channel MAE: "
        + ", ".join(f"{channel}={best_channels[channel]:.6f}" for channel in RAT_CHANNELS)
    )
    if score_full_grid:
        full_metrics = final_payload["summary"]["full_grid"]
        full_summary = full_metrics["rat_mae"]
        print(
            f"Full-grid RAT MAE: single-draw mean={full_summary['single_draw']['mean']:.6f}, "
            f"query-selected mean={full_metrics['query_selected_mae']['mean']:.6f}, "
            f"best-of-{args.mc_samples} mean={full_summary['best_of_mc']['mean']:.6f}"
        )
    return save_path


def main() -> None:
    """Sample candidate-local fields and optionally score them with exact TMM."""
    args = parse_args()
    if args.record_all_fields and not args.split:
        raise ValueError("--record-all-fields requires --split.")
    if args.start_index < 0 or (args.start_index and not args.split):
        raise ValueError("--start-index requires a split and must be nonnegative.")
    cfg = optollama.utils.load_config_file(args.config)
    joint = "OPEN_LAYER_DFM_JOINT" in cfg
    if args.layer_count_mode is not None and (not joint or args.split is None):
        raise ValueError("--layer-count-mode requires a joint layer DFM config and --split.")
    if args.reference_thickness and args.layer_count_mode != "reference":
        raise ValueError("--reference-thickness requires --layer-count-mode reference.")
    if args.reference_materials and args.layer_count_mode != "reference":
        raise ValueError("--reference-materials requires --layer-count-mode reference.")
    block = cfg.get("OPEN_LAYER_DFM_JOINT" if joint else "OPEN_VOCAB_DEPTH_FIELD") or {}
    variable_length = not joint and nested(block, "DENOISING", "PROCESS") in LENGTH_DFM_PROCESSES
    if not variable_length and (args.thickness_mode is not None or args.thickness_nm is not None):
        raise ValueError("Thickness inference options require a length DFM config.")
    if args.thickness_nm is not None and args.split is not None:
        raise ValueError("--thickness-nm is a single-target override.")
    if args.thickness_mode == "reference" and args.split is None:
        raise ValueError("Reference thickness is only available for split diagnostics.")
    if variable_length and args.remask_strategy not in (None, "random"):
        raise ValueError("Length DFM does not use a remasking strategy.")
    if args.mc_samples is None:
        args.mc_samples = int(nested(block, "EVAL", "MC_SAMPLES", default=4)) if joint or variable_length else 10
    wavelengths = torch.arange(
        int(cfg["WAVELENGTH_MIN"]), int(cfg["WAVELENGTH_MAX"]) + 1, int(cfg["WAVELENGTH_STEPS"]), dtype=torch.float32
    )
    cfg["WAVELENGTHS"] = wavelengths
    seed = int(args.seed if args.seed is not None else cfg.get("SEED", 0))
    if args.fp32_matmul_precision is not None:
        torch.set_float32_matmul_precision(args.fp32_matmul_precision)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    extra = blob.get("extra") or {}
    metadata_key = "open_layer_dfm_joint_config" if joint else "open_vocab_depth_field_config"
    model_metadata = extra.get(metadata_key)
    if not isinstance(model_metadata, dict):
        raise ValueError(f"Checkpoint has no {metadata_key} metadata.")
    if joint:
        model_config = optollama.model.OpenLayerJointDFMConfig(**model_metadata)
        requested = optollama.model.OpenLayerJointDFMConfig.from_mapping(block)
        for attribute in ("query_points", "max_layers", "max_candidates", "min_thickness_nm", "max_total_nm"):
            if getattr(requested, attribute) != getattr(model_config, attribute):
                raise ValueError(f"Joint DFM checkpoint and config disagree on {attribute}.")
        process = "joint_layer_dfm"
    else:
        model_config = optollama.model.OpenVocabularyDepthFieldConfig.from_dict(model_metadata)
        if model_config.query_spectrum != bool(nested(block, "QUERY", "ENABLED", default=False)):
            raise ValueError("Checkpoint query-spectrum mode and config QUERY.ENABLED disagree.")
        configured_points = int(nested(block, "QUERY", "POINTS", default=len(cfg["WAVELENGTHS"])))
        if model_config.query_spectrum and configured_points != model_config.spectrum_shape[-1]:
            raise ValueError("Checkpoint spectrum width and config QUERY.POINTS disagree.")
        configured_patch = int(nested(block, "MODEL", "DEPTH_PATCH_SIZE", default=1))
        if configured_patch != model_config.depth_patch_size:
            raise ValueError("Checkpoint depth patch size and config MODEL.DEPTH_PATCH_SIZE disagree.")
        process = str(nested(block, "DENOISING", "PROCESS", default="remask"))
    saved_process = str(extra.get("denoising_process", "remask"))
    if process != saved_process:
        raise ValueError(f"Config process {process} does not match checkpoint process {saved_process}.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if joint:
        model = optollama.model.OpenLayerJointDFM(model_config).to(device).eval()
    elif process in {"discrete_flow", *LENGTH_DFM_PROCESSES}:
        flow_config = optollama.model.DiscreteFlowConfig.from_dict(nested(block, "DENOISING", "FLOW", default={}))
        saved_flow = extra.get("discrete_flow_config")
        if not isinstance(saved_flow, dict) or optollama.model.DiscreteFlowConfig.from_dict(saved_flow) != flow_config:
            raise ValueError("Config discrete-flow source differs from checkpoint metadata.")
        if variable_length:
            length_model = OpenVocabularyRevisableLengthDFM if process == REVISABLE_LENGTH_DFM_PROCESS else OpenVocabularyLengthDFM
            model = length_model(model_config, flow_config, block.get("LENGTH")).to(device).eval()
            if isinstance(model, OpenVocabularyRevisableLengthDFM) and extra.get("length_revision") != model.length_revision_config():
                raise ValueError("Config VOID-tail capacity or hint jitter differs from checkpoint metadata.")
        else:
            model = optollama.model.OpenVocabularyDepthFieldDFM(model_config, flow_config).to(device).eval()
    elif process == "remask":
        model = optollama.model.OpenVocabularyDepthFieldDiffusion(model_config).to(device).eval()
    else:
        raise ValueError(f"Unknown open-vocabulary depth process: {process}")
    if joint or variable_length:
        model.load_state_dict(blob["model_state"], strict=True)
    else:
        optollama.utils.load_checkpoint(args.checkpoint, model, map_location="cpu")
    ema_state = extra.get("ema") if args.weights == "ema" else None
    if isinstance(ema_state, dict) and isinstance(ema_state.get("shadow"), dict):
        current = model.state_dict()
        current.update(
            {
                name: value.to(device=current[name].device, dtype=current[name].dtype)
                for name, value in ema_state["shadow"].items()
                if name in current and value.shape == current[name].shape
            }
        )
        model.load_state_dict(current, strict=True)
        print(f"Loaded EMA weights ({int(ema_state.get('updates', 0)):,} updates).")
    elif args.weights == "ema":
        print("Checkpoint has no EMA state; using raw model weights.")

    tokens, token_to_idx, idx_to_token, _, _, _, eos_idx, pad_idx, msk_idx = optollama.data.init_tokens(cfg["TOKENS_PATH"])
    training_names = tuple(extra.get("material_names") or optollama.data.material_names_from_tokens(tokens))
    candidate_names = (
        tuple(value.strip() for value in args.candidate_materials.split(",") if value.strip())
        if args.candidate_materials
        else training_names
    )
    if not candidate_names:
        raise ValueError("At least one candidate material is required.")
    if len(candidate_names) > model_config.max_candidates:
        raise ValueError(f"Selected {len(candidate_names)} materials but checkpoint supports {model_config.max_candidates}.")
    materials_dir = args.materials_dir or cfg["MATERIALS_PATH"]
    cfg["MATERIALS_PATH"] = materials_dir
    catalog = optollama.data.load_material_catalog(materials_dir, candidate_names)
    source_catalog = optollama.data.load_material_catalog(materials_dir, training_names) if args.split else catalog

    optical = nested(block, "OPTICAL_CONDITION", default={}) or {}
    angle = float(args.angle_deg if args.angle_deg is not None else optical.get("ANGLE_DEG", 0.0))
    polarization = str(args.polarization or optical.get("POLARIZATION", "s"))
    steps = int(args.steps or nested(block, "EVAL", "SAMPLING_STEPS", default=64))
    remask = str(args.remask_strategy or nested(block, "EVAL", "REMASK_STRATEGY", default="random"))
    corruption = optollama.model.DepthFieldCorruptionConfig.from_dict(nested(block, "DENOISING", "CORRUPTION", default={}))
    dz_nm = float(nested(block, "GRID", "DZ_NM", default=5.0))
    if args.split is not None:
        evaluate_split(
            args=args,
            cfg=cfg,
            block=block,
            model=model,
            model_config=model_config,
            catalog=catalog,
            source_catalog=source_catalog,
            candidate_names=candidate_names,
            tokens=tokens,
            wavelengths=wavelengths,
            idx_to_token=idx_to_token,
            token_to_idx=token_to_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            msk_idx=msk_idx,
            device=device,
            corruption=corruption,
            angle=angle,
            polarization=polarization,
            steps=steps,
            remask=remask,
            dz_nm=dz_nm,
            checkpoint_step=extra.get("global_optimizer_steps"),
        )
        return

    target_path = Path(args.target or cfg["TARGET"])
    fixed_bins = None
    if args.thickness_nm is not None:
        cells = args.thickness_nm / dz_nm
        if not math.isfinite(cells) or not 0 <= cells <= model_config.depth_bins or not math.isclose(cells, round(cells)):
            raise ValueError(f"--thickness-nm must lie on the {dz_nm:g} nm grid within the configured thickness cap.")
        fixed_bins = round(cells)
    target_rat, target_wavelengths = optollama.data.load_open_layer_target(target_path, wavelengths)
    query_bands = parse_query_bands(args.query_bands)
    if joint or model_config.query_spectrum:
        target_rat, wavelengths = target_query(
            target_rat,
            target_wavelengths,
            points=model_config.query_points if joint else model_config.spectrum_shape[-1],
            bands=query_bands,
        )
    elif query_bands or target_wavelengths.shape != wavelengths.shape or not torch.allclose(target_wavelengths, wavelengths):
        raise ValueError("This checkpoint requires the configured fixed wavelength grid.")
    curves = catalog.interpolate(
        wavelengths, coverage_tolerance_nm=float(nested(block, "MATERIAL_BANK", "MATERIAL_COVERAGE_TOLERANCE_NM", default=100.0))
    )
    max_candidates = model_config.max_candidates
    candidate_nk = torch.zeros(1, max_candidates, len(wavelengths), 2)
    candidate_nk[:, : len(candidate_names)] = curves
    candidate_mask = torch.zeros(1, max_candidates, dtype=torch.bool)
    candidate_mask[:, : len(candidate_names)] = True
    if args.mc_samples < 1 or (args.mc_batch_size is not None and args.mc_batch_size < 1):
        raise ValueError("--mc-samples and --mc-batch-size must be positive.")
    mc_batch = max(1, int(args.mc_batch_size or args.mc_samples))
    all_runs: list[list[dict[str, float | str]]] = []
    all_counts: list[int] = []
    all_hints: list[int] = []
    all_capacities: list[int] = []
    timing_rows: list[dict] = []
    tmm_seconds = 0.0
    for start in range(0, args.mc_samples, mc_batch):
        count = min(mc_batch, args.mc_samples - start)
        settings = dict(
            spectra=target_rat.unsqueeze(0).expand(count, -1, -1).to(device),
            wavelengths_nm=wavelengths.unsqueeze(0).expand(count, -1).to(device),
            candidate_nk=candidate_nk.expand(count, -1, -1, -1).to(device),
            candidate_mask=candidate_mask.expand(count, -1).to(device),
            incidence_angle_deg=torch.full((count,), angle, device=device),
            polarization_id=torch.full((count,), 0 if polarization == "s" else 1, dtype=torch.long, device=device),
            steps=steps,
            temperature=args.temperature,
            top_k=args.top_k,
            deterministic=args.deterministic,
        )
        if joint:
            runs, counts = joint_sample_runs(model, catalog, settings)
            all_runs.extend(runs)
            all_counts.extend(counts)
        elif variable_length:
            lengths = torch.full((count,), fixed_bins, dtype=torch.long, device=device) if fixed_bins is not None else None
            length_metadata = {} if isinstance(model, OpenVocabularyRevisableLengthDFM) else None
            fields = model.sample(**settings, lengths=lengths, timing=timing_rows, length_metadata=length_metadata).cpu()
            if length_metadata is not None:
                all_hints.extend(length_metadata["hint_bins"].tolist())
                all_capacities.extend(length_metadata["capacity_bins"].tolist())
            all_runs.extend(local_fields_to_runs(fields, candidate_names, void_id=model.void_id, dz_nm=dz_nm))
        else:
            fields = model.sample(**settings, remask_strategy=remask, corruption_config=corruption).cpu()
            all_runs.extend(local_fields_to_runs(fields, candidate_names, void_id=model.void_id, dz_nm=dz_nm))

    token_materials = optollama.data.material_names_from_tokens(tokens)
    can_simulate = joint or variable_length or set(candidate_names).issubset(token_materials)
    predicted_rat: torch.Tensor | None = None
    mae: torch.Tensor | None = None
    if can_simulate:
        if joint or variable_length:
            # Keep special-token IDs but do not require unused optical constants in an override directory.
            selected_names = set(candidate_names)
            pad_token = idx_to_token[pad_idx]
            scoring_tokens = {
                index: token if (parts := optollama.data.layer_token_parts(token)) is None or parts[0] in selected_names else pad_token
                for index, token in idx_to_token.items()
            }
            idx_to_token, material_to_token_id = tmm_vocabulary_for_candidates(scoring_tokens, candidate_names)
        else:
            depth_vocab = optollama.data.build_depth_field_vocab(tokens, token_to_idx)
            material_to_token_id = {name: depth_vocab.token_options[name][0].token_id for name in candidate_names}
        cfg["MATERIALS_PATH"] = materials_dir
        cfg["WAVELENGTHS"] = wavelengths
        cfg["INCIDENCE_ANGLE"] = angle
        cfg["REALISTIC_TMM"] = {
            "ENABLED": True,
            "ANGLES": [angle],
            "ANGLE_WEIGHTS": [1.0],
            "POLARIZATIONS": [polarization],
            "JITTER_REALIZATIONS": 1,
            "THICKNESS_JITTER_NM": 0.0,
        }
        tmm_ctx = optollama.evaluation.simulation.TMMContext.make(cfg, idx_to_token, torch.device(args.tmm_device or device))
        started = perf_counter() if variable_length else 0.0
        predicted_rat = optollama.evaluation.simulation.simulate_material_runs(
            all_runs,
            tmm_ctx,
            material_to_token_id=material_to_token_id,
            eos=eos_idx,
            pad=pad_idx,
            msk=msk_idx,
        ).cpu()
        if variable_length:
            tmm_seconds = perf_counter() - started
        mae = (predicted_rat - target_rat.unsqueeze(0)).abs().mean(dim=(1, 2))

    target_dir = Path(block.get("OUT_DIR") or cfg["OUTPUT_PATH"]) / target_path.stem
    save_path = Path(args.save) if args.save else target_dir / f"samples-{datetime.now().strftime('%y%m%d-%H%M')}.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for index, runs in enumerate(all_runs):
        record: dict[str, Any] = {"mc_index": index, "field_runs": runs}
        if joint:
            record.update(predicted_layer_count=all_counts[index], physical_layer_count=len(runs),
                          total_thickness_nm=sum(float(run["thickness_nm"]) for run in runs))
        if variable_length:
            record["total_thickness_nm"] = sum(float(run["thickness_nm"]) for run in runs)
        if all_hints:
            record.update(thickness_hint_nm=all_hints[index] * dz_nm, capacity_nm=all_capacities[index] * dz_nm)
        if predicted_rat is not None and mae is not None:
            record["mae"] = float(mae[index])
            record["pred_spectra"] = predicted_rat[index].tolist()
        records.append(record)
    payload = {
        "checkpoint": str(args.checkpoint),
        "denoising_process": process,
        "discrete_flow_source": model.flow_config.to_dict() if process in {"discrete_flow", *LENGTH_DFM_PROCESSES} else None,
        **({"length_revision": model.length_revision_config()} if isinstance(model, OpenVocabularyRevisableLengthDFM) else {}),
        "target": str(target_path),
        "continuous_time": True,
        "sampling_steps": steps,
        "angle_deg": angle,
        "polarization": polarization,
        "candidate_materials": list(candidate_names),
        "wavelengths_nm": wavelengths.tolist(),
        "query_bands": [list(band) for band in query_bands] if query_bands else None,
        "target_spectra": target_rat.tolist(),
        "samples": records,
        **execution_profile(args, device),
    }
    if variable_length:
        payload.update(
            thickness_mode="fixed" if fixed_bins is not None else "predicted",
            checkpoint_step=extra.get("global_optimizer_steps"),
            length_timing=summarize_length_timing(timing_rows, tmm_seconds),
        )
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    label = "joint layer DFM" if joint else "open-vocabulary depth-field"
    print(f"Saved {len(records)} {label} samples -> {save_path}")
    if mae is None:
        print("Exact TMM scoring skipped because at least one candidate is not represented by the current token/TMM catalog.")
    else:
        print(f"RAT MAE mean={float(mae.mean()):.6f}, best={float(mae.min()):.6f}")


if __name__ == "__main__":
    main()
