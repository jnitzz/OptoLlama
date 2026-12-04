from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from optollama.evaluation.stack_editor import StackScorer, teach
from optollama.model.stack_editor import DELETE, KEEP, RELABEL, Stack, StackEditor, compact_stack, decode_edits, editor_loss
from scripts.stack_editor import collate, protocol, stack_from_runs


def test_aligned_edit_decoding_and_cap() -> None:
    """Keep edits on the native grid and merge repeated materials."""
    stack = ((0, 5), (1, 1), (0, 4))
    assert decode_edits(stack, [KEEP, DELETE, KEEP], [0, 0, 0], [1, 0, -1], 10) == ((0, 9),)
    assert decode_edits(stack, [KEEP, RELABEL, KEEP], [0, 0, 0], [100, 100, 100], 10) == ((0, 10),)
    assert decode_edits(stack, [DELETE] * 3, [0] * 3, [0] * 3, 10) == ()
    assert decode_edits((), [], [], [], 10) == ()
    with pytest.raises(ValueError, match="multiple"):
        stack_from_runs([{"material": "A", "thickness_nm": 6}], {"A": 0}, 5, 2000)


def test_teacher_uses_aligned_edits_and_bounded_search() -> None:
    """Teach a structural improvement unavailable to the boundary-only arm."""

    def simulate(stacks: Sequence[Stack]) -> torch.Tensor:
        return torch.tensor(
            [[[min(sum(bins for mat, bins in stack if mat == 1) / 10, 1)] * 4] * 3 for stack in stacks],
        )

    scorer = StackScorer(simulate, torch.zeros(3, 4), [400, 500, 600, 700], [(500, 600)])
    proposal = ((0, 5), (1, 1), (0, 5))

    def search(stack: Stack, evaluator: StackScorer) -> tuple[Stack, Stack, dict[str, float | int]]:
        return teach(
            stack,
            evaluator,
            cap=11,
            materials=2,
            seed=4,
            shared_rounds=1,
            extra_rounds=2,
            trials=6,
            step_bins=2,
            simplify_tolerance=0.001,
            guard_tolerance=0.002,
        )

    boundary, edited, metrics = search(proposal, scorer)
    assert len(edited) == len(proposal)
    assert tuple(mat for mat, _ in compact_stack(boundary)) == (0, 1, 0)
    assert sum(bins for _, bins in edited) <= 11
    assert metrics["teacher_mae"] <= metrics["boundary_mae"] <= metrics["original_mae"]
    assert metrics["teacher_mae"] == 0
    assert len(compact_stack(edited)) < len(proposal)
    assert metrics["shared_trials"] <= 6
    assert metrics["boundary_trials"] <= 12
    assert metrics["joint_trials"] <= 12
    empty = StackScorer(simulate, torch.zeros(3, 4), [400, 500, 600, 700], ())
    assert search((), empty)[:2] == ((), ())


def test_editor_learns_on_padded_aligned_pairs_and_round_trips(tmp_path: Path) -> None:
    """Check training and reload with padded and empty proposals."""
    torch.manual_seed(4)
    spectrum = [[0.4] * 5, [0.1] * 5, [0.5] * 5]
    original = ((0, 10), (1, 2), (0, 20))
    edited = ((0, 12), (1, 0), (1, 20))
    batch = collate([(spectrum, original, edited), (spectrum, (), ())])
    m, d, mask, target, em, ed = batch
    wavelengths = torch.linspace(400, 800, 5).expand(2, -1)
    nk = torch.rand(2, 2, 5, 2)
    optical = torch.zeros(2, 3)
    inputs = (m, d, mask, target, wavelengths, nk, optical)
    settings = dict(width=16, blocks=1, heads=2)
    model = StackEditor(**settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    objectives = []
    for _ in range(10):
        optimizer.zero_grad()
        objective, *_ = editor_loss(model(*inputs), m, d, mask, em, ed, delta_scale=10, thickness_weight=1)
        objective.backward()
        optimizer.step()
        objectives.append(float(objective.detach()))
    assert objectives[-1] < objectives[0]
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored = StackEditor(**settings).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.inference_mode():
        prediction = restored(*inputs)
        for observed, expected in zip(prediction, model.eval()(*inputs), strict=True):
            torch.testing.assert_close(observed, expected)
            assert torch.isfinite(observed).all()


def test_reject_incomplete_proposal_export() -> None:
    """Require the complete proposal set and full-grid targets."""
    with pytest.raises(ValueError, match="record-all-fields"):
        protocol({"record_spectra": True, "full_grid_metrics": True})
