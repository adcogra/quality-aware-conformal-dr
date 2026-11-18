"""Rules of the training code that must hold before the first base run."""

import pytest
import torch

from retdx.engine.train import check_training_partitions, compute_loss


def test_quality_loss_counts_only_undegraded_views_with_eyeq():
    torch.manual_seed(0)
    out = {"logit": torch.zeros(6), "quality_logits": torch.randn(6, 3)}
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    quality = torch.tensor([0, 1, -1, 2, -1, 1])
    degraded = torch.tensor([False, True, False, False, True, False])
    loss_c, quality_loss = compute_loss(out, labels, quality, degraded, "c", 0.5)
    usable = torch.tensor([True, False, False, True, False, True])
    expected = torch.nn.functional.cross_entropy(out["quality_logits"][usable], quality[usable])
    assert torch.allclose(quality_loss, expected)
    loss_b, none = compute_loss(out, labels, quality, degraded, "b", 0.5)
    assert none is None
    assert torch.allclose(loss_c, loss_b + 0.5 * expected)


def test_no_quality_loss_when_no_view_qualifies():
    out = {"logit": torch.zeros(2), "quality_logits": torch.randn(2, 3)}
    _, quality_loss = compute_loss(out, torch.zeros(2), torch.tensor([-1, 1]), torch.tensor([False, True]), "c", 0.5)
    assert quality_loss is None


def test_training_never_reads_calibration_or_sealed_partitions():
    check_training_partitions("train", "val")
    check_training_partitions("debug_train", "debug_val")
    for train, val in (("train", "calib_T"), ("calib_C", "val"), ("train", "test"), ("reserved_p4", "val")):
        with pytest.raises(ValueError):
            check_training_partitions(train, val)
