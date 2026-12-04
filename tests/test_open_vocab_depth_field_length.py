import json
import sys
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from optollama.model.open_vocab_depth_field import OpenVocabularyDepthFieldConfig
from optollama.model.open_vocab_depth_field_dfm import DiscreteFlowConfig
from optollama.model.open_vocab_depth_field_length import (
    LENGTH_DFM_PROCESS,
    REVISABLE_LENGTH_DFM_PROCESS,
    OpenVocabularyLengthDFM,
    OpenVocabularyRevisableLengthDFM,
    active_bins,
)
from scripts import inference_open_vocab_depth_field as inference
from scripts import train_open_vocab_depth_field as trainer


@pytest.fixture
def example():
    """Create a small Patch4 model with the real 2,000-bin depth grid."""
    model = OpenVocabularyLengthDFM(
        OpenVocabularyDepthFieldConfig(
            spectrum_shape=(3, 8),
            depth_bins=2000,
            depth_patch_size=4,
            d_model=16,
            n_heads=2,
            n_blocks=2,
            max_candidates=3,
            kernel_size=3,
            hybrid_dilations=(1, 2),
            spectrum_patch_size=2,
            spectrum_patch_stride=2,
            spectrum_encoder_blocks=1,
            spectrum_encoder_heads=2,
            query_spectrum=True,
            candidate_cross_attention=True,
            fp32_attention=True,
        ),
        DiscreteFlowConfig(
            source_mode="block",
            source_mask_prob=1.0,
            source_void_prob=0.0,
            source_material_prob=0.0,
            block_ranges=((8, 16), (16, 64), (64, 128)),
            block_scale_probs=(1 / 3, 1 / 3, 1 / 3),
        ),
        {"PATCH_BUCKETS": [8, 64, 256, 500]},
    ).eval()
    conditions = {
        "spectra": torch.rand(3, 3, 8),
        "wavelengths_nm": torch.linspace(350, 650, 8).expand(3, -1),
        "candidate_nk": torch.rand(3, 3, 8, 2),
        "candidate_mask": torch.tensor([[True, True, False]]).expand(3, -1),
        "incidence_angle_deg": torch.zeros(3),
        "polarization_id": torch.zeros(3, dtype=torch.long),
    }
    return model, conditions


def test_partial_patch_and_fully_padded_tokens_do_not_leak(example):
    """Verify both patch attention and convolution agree after extending padding."""
    model, conditions = example
    lengths = torch.tensor([5, 0, 7])
    times = torch.full((3,), 0.6)
    tight = torch.full((3, 8), model.mask_id)
    padded = torch.cat((tight, torch.zeros(3, 16, dtype=torch.long)), dim=1)
    padded.masked_fill_(~active_bins(lengths, 24), 1)
    logits, prior = model(**conditions, noised_fields=tight, lengths=lengths, timesteps=times)
    longer, longer_prior = model(**conditions, noised_fields=padded, lengths=lengths, timesteps=times)
    keep = active_bins(lengths, 8)
    torch.testing.assert_close(longer[:, :8][keep], logits[keep], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(longer_prior, prior, atol=0, rtol=0)
    assert prior.shape == (3, 2001)
    assert logits.isfinite().all()


def test_training_corrupts_and_supervises_only_active_prefix(example):
    """Exclude all padding, but still train the thickness head on empty stacks."""
    model, conditions = example
    lengths = torch.tensor([5, 0, 7])
    mask = active_bins(lengths, 8)
    clean = torch.zeros(3, 8, dtype=torch.long).masked_fill(~mask, model.void_id)
    for time in (0.0, 1.0):
        noised, corrupted = model.corrupt_prefix(clean, lengths, torch.full((3,), time), conditions["candidate_mask"])
        torch.testing.assert_close(corrupted, mask if time == 1 else torch.zeros_like(mask))
        assert (noised[~mask] == model.void_id).all()
        assert (noised[mask] == (model.mask_id if time == 1 else 0)).all()
    batch = {key: value for key, value in conditions.items() if key != "spectra"}
    batch.update(
        target_spectrum=conditions["spectra"].transpose(1, 2),
        clean_fields=torch.full_like(clean, model.void_id),
        sample_mask=torch.ones(3, dtype=torch.bool),
    )
    output = trainer.compute_length_loss(model.train(), model, batch, {"THICKNESS_LOSS_WEIGHT": 0.1})
    assert output["material_loss"] == 0
    assert output["thickness_loss"] > 0
    output["loss"].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)


def test_reproducible_bucketed_sampling_at_zero_short_and_cap(example):
    """Measure the real transformer input shapes for several sampled lengths."""
    model, conditions = example
    lengths = torch.tensor([5, 0, 2000])
    timing = []
    patches = []
    hook = model.blocks[0].register_forward_pre_hook(lambda _, args: patches.append(args[0].shape[:2]))
    with patch.object(model, "_sample_block_source", wraps=model._sample_block_source) as source:
        before = model.sample(**conditions, lengths=lengths, steps=3, timing=timing, generator=torch.Generator().manual_seed(4))
    hook.remove()
    assert patches == [(1, 2)] * 3 + [(1, 500)] * 3
    assert source.call_count == 2
    torch.testing.assert_close((before != model.void_id).sum(1), lengths)
    assert (before[0, :5] < 2).all() and (before[2] < 2).all()
    assert {(r["processed_patches"], r["candidates"]) for r in timing} == {(0, 1), (2, 1), (500, 1)}
    after = model.sample(**conditions, lengths=lengths, steps=3, generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(before, after, atol=0, rtol=0)


def test_predicted_length_head_controls_sampling(example):
    """Use one sampled depth and skip all material computation at zero depth."""
    model, conditions = example
    with torch.no_grad():
        final = model.length_head[-1]
        final.weight.zero_()
        final.bias.fill_(-100)
        final.bias[9] = 100
    fields = model.sample(**conditions, steps=2, generator=torch.Generator().manual_seed(17))
    assert ((fields != model.void_id).sum(1) == 9).all()
    with torch.no_grad():
        final.bias[0], final.bias[9] = 100, -100
    with patch.object(model, "_denoise", side_effect=AssertionError("Empty stacks must not be denoised.")):
        empty = model.sample(**conditions, deterministic=True)
    assert (empty == model.void_id).all()


@pytest.fixture
def revisable(example):
    """Use a small margin to exercise the exact capacity and tail labels."""
    base, conditions = example
    model = OpenVocabularyRevisableLengthDFM(
        base.open_vocab_config, base.flow_config,
        {"PATCH_BUCKETS": [8, 64, 256, 500], "REVISION": {"SLACK_BINS": 8, "HINT_JITTER_BINS": 8}},
    )
    return model, conditions


def test_hint_jitter_keeps_reference_bins_and_void_receives_gradient(revisable):
    """Jitter both ways without truncating the reference or exceeding the hard cap."""
    model, conditions = revisable
    references = torch.tensor([0, 40, 1999, 2000]).repeat(64)
    hints = model.training_length_hints(references)
    capacity = model.depth_capacity(hints)
    assert (hints[references == 40] < 40).any() and (hints[references == 40] > 40).any()
    assert ((references <= capacity) & (capacity <= 2000)).all()
    assert (hints - references).abs().max() <= 8

    batch = {key: value for key, value in conditions.items() if key != "spectra"}
    batch.update(
        target_spectrum=conditions["spectra"].transpose(1, 2),
        clean_fields=torch.full((3, model.depth_bins), model.void_id),
        sample_mask=torch.ones(3, dtype=torch.bool),
    )
    output = trainer.compute_length_loss(model.train(), model, batch, {"THICKNESS_LOSS_WEIGHT": 0.1})
    assert output["material_loss"] > 0  # Run 08 has no endpoint supervision for an empty row.
    assert output["thickness_loss"] > 0
    output["loss"].backward()
    assert model.special_embeddings.grad[0].abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)


def test_void_is_revisable_and_final_field_is_one_prefix(revisable):
    """Allow zero hints to grow, long hints to shrink, and the final cut to skip an isolated VOID."""
    model, conditions = revisable
    hints = torch.tensor([0, 5, 1997])
    final_lengths = torch.tensor([7, 3, 2000])
    observed = []

    def endpoint_logits(fields, hints, times, target, materials, candidate_mask):
        observed.append(fields.clone())
        size = fields.shape[1]
        logits = torch.full((len(hints), size, model.num_materials), -30.0)
        logits[..., model.void_id] = 4.0
        if float(times[0]) < 0.9:
            lookup = dict(zip([0, 5, 1997], final_lengths.tolist(), strict=True))
            for row, hint in enumerate(hints.tolist()):
                logits[row, : lookup[hint], 0] = 8.0
                if hint == 0:
                    logits[row, 0, model.void_id] = 9.0  # Not enough evidence to end the whole stack at bin 0.
        return logits

    timing, metadata = [], {}
    with patch.object(model, "_denoise", side_effect=endpoint_logits):
        sample = model.eval().sample(**conditions, lengths=hints, steps=3, deterministic=True, timing=timing, length_metadata=metadata)
    torch.testing.assert_close(metadata["hint_bins"], hints)
    torch.testing.assert_close(metadata["capacity_bins"], torch.tensor([8, 13, 2000]))
    assert (observed[0][0, :8] == model.mask_id).all() and (observed[1][0, :8] == model.void_id).all()
    assert (sample[active_bins(final_lengths, sample.shape[1])] == 0).all()
    assert (sample[~active_bins(final_lengths, sample.shape[1])] == model.void_id).all()
    assert {(r["processed_patches"], r["candidates"]) for r in timing} == {(4, 2), (500, 1)}


def test_stochastic_void_sampling_is_reproducible(revisable):
    """The synthesized fields contain only valid candidates in one bounded prefix."""
    model, conditions = revisable
    hints = torch.tensor([0, 5, 37])
    settings = {**conditions, "lengths": hints, "steps": 3, "temperature": 0.4}
    before = model.eval().sample(**settings, generator=torch.Generator().manual_seed(7))
    after = model.sample(**settings, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    occupied = before != model.void_id
    lengths = occupied.sum(dim=1)
    assert (lengths <= model.depth_capacity(hints)).all()
    assert torch.equal(occupied, active_bins(lengths, before.size(1)))
    assert (before[occupied] < 2).all()  # The third candidate is padded.


@pytest.mark.parametrize("grouping", ["off", "on", "resume", "void"])
def test_mid_epoch_resume_and_exact_tmm_inference(tmp_path, monkeypatch, grouping):
    """Resume mid-epoch bit exactly and exercise all three inference modes with TMM."""
    data = tmp_path / "data"
    (data / "materials").mkdir(parents=True)
    (data / "tokens.json").write_text(json.dumps(["A_15", "B_10", "<EOS>", "<PAD>", "<MSK>"]), encoding="utf-8")
    for name, index in (("A", 1.4), ("B", 2.4), ("EVA", 1.5)):
        (data / "materials" / f"{name}.csv").write_text(f"nm,n,k\n350,{index},0\n650,{index + 0.1},0\n", encoding="utf-8")
    spectra = torch.tensor([0.2, 0.0, 0.8])[None, :, None].expand(4, 3, 7).contiguous()
    tensors = {"thin_films": torch.tensor([[0, 1, 2], [2, 3, 3], [1, 0, 2], [0, 2, 3]]), "spectra": spectra}
    for split in ("train", "test"):
        save_file(tensors, data / f"{split}.safetensors")
    target = data / "target.csv"
    target.write_text("wl,R,A,T\n350,0.2,0,0.8\n650,0.2,0,0.8\n", encoding="utf-8")
    output = data / "output"
    config = {
        "EXPERIMENT": {"MODEL": "open_vocab_depth_field", "RUN": "length-smoke", "SEED": 17},
        "PATHS": {
            "DATA_PATH": str(data),
            "MATERIALS_PATH": str(data / "materials"),
            "TOKENS_PATH": str(data / "tokens.json"),
            "OUTPUT_PATH": str(output),
            "TRAIN": [str(data / "train.safetensors")],
            "TEST": [str(data / "test.safetensors")],
        },
        "DATA_LOADING": {
            "NUM_WORKERS": 0,
            "SHARDED_LOADING": True,
            "NUM_SAMPLES_TRAIN": 4,
            "NUM_SAMPLES_TEST": 4,
            "TRAIN_BATCH_SIZE": 2,
            "TEST_BATCH_SIZE": 2,
        },
        "SPECTRAL_GRID": {"WAVELENGTH_MIN": 350, "WAVELENGTH_MAX": 650, "WAVELENGTH_STEPS": 50},
        "OPEN_VOCAB_DEPTH_FIELD": {
            "OUT_DIR": str(output),
            "MAX_LAYERS": 5,
            "GRID": {"DZ_NM": 5, "MAX_THICKNESS_NM": 80},
            "LENGTH": {"PATCH_BUCKETS": [2, 4]},
            "QUERY": {"ENABLED": True, "POINTS": 8, "TRAIN_MODE": "mixed", "MAX_BAND_NM": 250},
            "MATERIAL_BANK": {"MAX_CANDIDATES": 4},
            "MODEL": {
                "D_MODEL": 16,
                "N_HEADS": 4,
                "N_BLOCKS": 1,
                "DEPTH_PATCH_SIZE": 4,
                "SPECTRUM_PATCH_SIZE": 2,
                "SPECTRUM_PATCH_STRIDE": 2,
                "SPECTRUM_ENCODER_HEADS": 4,
                "SPECTRUM_ENCODER_BLOCKS": 1,
                "HYBRID_DILATIONS": [1],
                "QUERY_SPECTRUM": True,
                "CANDIDATE_CROSS_ATTENTION": True,
            },
            "DENOISING": {
                "PROCESS": LENGTH_DFM_PROCESS,
                "FLOW": {
                    "SOURCE_MASK_PROB": 1,
                    "SOURCE_VOID_PROB": 0,
                    "SOURCE_MATERIAL_PROB": 0,
                    "SOURCE_MODE": "block",
                    "BLOCK_RANGES": [[8, 8], [8, 12], [12, 16]],
                    "BLOCK_SCALE_PROBS": [1 / 3] * 3,
                },
            },
            "TRAIN": {
                "EPOCHS": 1,
                "AMP": False,
                "CHECKPOINT_EVERY_STEPS": 1,
                "CONDITION_DROPOUT_PROB": 0.1,
                "THICKNESS_LOSS_WEIGHT": 0.1,
                "FP32_MATMUL_PRECISION": "high",
                "THICKNESS_GROUPING": {"ENABLED": grouping == "on", "WINDOW_BATCHES": 3},
                "EMA": {"UPDATE_EVERY_STEPS": 1},
            },
        },
    }
    if grouping == "void":
        block = config["OPEN_VOCAB_DEPTH_FIELD"]
        block["DENOISING"]["PROCESS"] = REVISABLE_LENGTH_DFM_PROCESS
        block["LENGTH"]["REVISION"] = {"SLACK_BINS": 4, "HINT_JITTER_BINS": 4}
        block["TRAIN"]["THICKNESS_GROUPING"]["ENABLED"] = True
    config_path = tmp_path / "length.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    train_args = ["train", "--config", str(config_path), "--device", "cpu"]
    saved = []
    original = trainer.optollama.utils.save_checkpoint

    def capture(path, **kwargs):
        original(path, **kwargs)
        if path.endswith("progress.pt") and not saved:
            progress = tmp_path / "progress.pt"
            progress.write_bytes((output / "open-vocab-depth-progress.pt").read_bytes())
            saved.append(progress)

    monkeypatch.setattr(sys, "argv", train_args)
    with patch.object(trainer.optollama.utils, "save_checkpoint", side_effect=capture):
        trainer.main()
    last = output / "open-vocab-depth-last.pt"
    before = torch.load(last, weights_only=False)
    if grouping == "resume":
        config["OPEN_VOCAB_DEPTH_FIELD"]["TRAIN"]["THICKNESS_GROUPING"]["ENABLED"] = True
        config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*train_args, "--resume", str(saved[0])])
    trainer.main()
    after = torch.load(last, weights_only=False)
    assert before["extra"]["global_optimizer_steps"] == after["extra"]["global_optimizer_steps"] == 2
    assert after["extra"]["fp32_matmul_precision"] == "high"
    assert after["extra"]["history"][0]["train"]["samples"] == 4
    if grouping == "void":
        assert after["extra"]["length_revision"] == {"slack_bins": 4, "hint_jitter_bins": 4}
        assert "void_accuracy" in after["extra"]["history"][0]["val"]
    active = torch.load(output / "open-vocab-depth-progress.pt", weights_only=False)["extra"]["resume_cursor"]
    if grouping == "off":
        assert "thickness_grouping" not in active
    else:
        assert active["thickness_grouping"]["start_batch"] == (1 if grouping == "resume" else 0)
    for key, value in before["model_state"].items():
        if grouping == "resume":
            # Changing the unread order preserves coverage, not bitwise training results.
            break
        torch.testing.assert_close(after["model_state"][key], value, rtol=0, atol=0)
        torch.testing.assert_close(after["extra"]["ema"]["shadow"][key], before["extra"]["ema"]["shadow"][key], rtol=0, atol=0)

    args = [
        "inference",
        "--config",
        str(config_path),
        "--checkpoint",
        str(last),
        "--device",
        "cpu",
        "--steps",
        "2",
        "--mc-samples",
        "2",
        "--record-fields",
        "--record-spectra",
        "--tmm-device",
        "cpu",
        "--fp32-matmul-precision",
        "highest",
    ]
    for mode in ("reference", "predicted"):
        report = tmp_path / f"{mode}.json"
        export = ["--record-all-fields", "--start-index", "1"] if mode == "predicted" else []
        monkeypatch.setattr(
            sys,
            "argv",
            [*args, "--split", "test", "--thickness-mode", mode, "--full-grid-metrics",
             "--batch-size", "2", "--save", str(report), *export],
        )
        inference.main()
        payload = json.loads(report.read_text())
        assert payload["thickness_mode"] == mode
        assert payload["execution_profile"] == {"model_device": "cpu", "tmm_device": "cpu", "fp32_matmul_precision": "highest"}
        assert payload["summary"]["num_samples"] == (3 if mode == "predicted" else 4)
        assert payload.get("record_all_fields", False) == (mode == "predicted")
        for sample in payload["samples"]:
            if mode == "predicted":
                assert sample["sample_index"] >= 1
                assert len(sample["candidate_field_runs"]) == 2
                assert [
                    sum(run["thickness_nm"] for run in stack) for stack in sample["candidate_field_runs"]
                ] == sample["candidate_total_thickness_nm"]
                assert sample["candidate_field_runs"][sample["full_grid"]["best_mc_index"]] == sample["full_grid"]["best_field_runs"]
            else:
                assert "candidate_field_runs" not in sample
            assert sample["full_grid"]["best_mae"] >= 0
            assert len(sample["full_grid"]["best_pred_spectra"][0]) == 7
            if grouping == "void":
                assert payload["denoising_process"] == REVISABLE_LENGTH_DFM_PROCESS
                assert payload["length_revision"] == {"slack_bins": 4, "hint_jitter_bins": 4}
                if mode == "reference":
                    assert sample["candidate_thickness_hint_nm"] == [sample["reference_thickness_nm"]] * 2
                for hint, limit, length in zip(sample["candidate_thickness_hint_nm"], sample["candidate_capacity_nm"],
                                               sample["candidate_total_thickness_nm"], strict=True):
                    assert limit == min(hint + 20, 80)
                    assert 0 <= length <= limit
            elif mode == "reference":
                assert sample["candidate_total_thickness_nm"] == [sample["reference_thickness_nm"]] * 2
    report = tmp_path / "fixed.json"
    monkeypatch.setattr(sys, "argv", [*args, "--target", str(target), "--thickness-nm", "25", "--save", str(report)])
    inference.main()
    payload = json.loads(report.read_text())
    assert payload["thickness_mode"] == "fixed"
    assert payload["execution_profile"]["tmm_device"] == "cpu"
    if grouping == "void":
        assert all(row["thickness_hint_nm"] == 25 and row["capacity_nm"] == 45 for row in payload["samples"])
        assert all(0 <= row["total_thickness_nm"] <= 45 and row["mae"] >= 0 for row in payload["samples"])
    else:
        assert all(row["total_thickness_nm"] == 25 and row["mae"] >= 0 for row in payload["samples"])
