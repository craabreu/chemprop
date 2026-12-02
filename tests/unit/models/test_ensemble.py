import pytest
import torch
from torch.distributions import Bernoulli, Categorical, kl_divergence

from chemprop import nn
from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch
from chemprop.models import MPNN, EnsembleMPNN

SMIS = ["CCO", "CCN", "c1ccccc1", "CC(=O)O", "CCCC", "COC"]


def build_members(predictors):
    return [
        MPNN(nn.BondMessagePassing(d_h=32), nn.MeanAggregation(), predictor)
        for predictor in predictors
    ]


def build_ensemble(ffn_cls, n_members=3, **kwargs):
    return EnsembleMPNN(build_members(ffn_cls(input_dim=32, **kwargs) for _ in range(n_members)))


@pytest.fixture
def batch():
    return collate_batch(MoleculeDataset([MoleculeDatapoint.from_smi(smi) for smi in SMIS]))


@pytest.mark.parametrize(
    "ffn_cls,kwargs",
    [
        (nn.RegressionFFN, dict(n_tasks=2)),
        (nn.BinaryClassificationFFN, dict(n_tasks=2)),
        (nn.MulticlassClassificationFFN, dict(n_tasks=2, n_classes=3)),
    ],
)
def test_forward_is_mean_of_members(batch, ffn_cls, kwargs):
    ensemble = build_ensemble(ffn_cls, **kwargs)

    expected = torch.stack([member(batch.bmg) for member in ensemble.members]).mean(0)

    torch.testing.assert_close(ensemble(batch.bmg), expected)


def test_predict_step_takes_an_ordinary_batch(batch):
    ensemble = build_ensemble(nn.RegressionFFN)

    torch.testing.assert_close(ensemble.predict_step(batch, 0), ensemble(batch.bmg))


def test_agreement_regression():
    ensemble = build_ensemble(nn.RegressionFFN, n_tasks=2)
    preds = torch.randn(3, 6, 2)

    expected = sum((pred - preds.mean(0)).square().mean() for pred in preds)

    torch.testing.assert_close(ensemble.agreement(preds), expected)


def test_agreement_binary_classification():
    ensemble = build_ensemble(nn.BinaryClassificationFFN, n_tasks=2)
    logits = torch.randn(3, 6, 2)

    mean = Bernoulli(logits.sigmoid().mean(0))
    expected = sum(kl_divergence(mean, Bernoulli(logits=x)).mean() for x in logits)

    torch.testing.assert_close(ensemble.agreement(logits), expected)


def test_agreement_multiclass_classification():
    ensemble = build_ensemble(nn.MulticlassClassificationFFN, n_tasks=2, n_classes=4)
    logits = torch.randn(3, 6, 2, 4)

    mean = Categorical(logits.softmax(-1).mean(0))
    expected = sum(kl_divergence(mean, Categorical(logits=x)).mean() for x in logits)

    torch.testing.assert_close(ensemble.agreement(logits), expected)


def test_agreement_is_zero_for_identical_predictions():
    ensemble = build_ensemble(nn.BinaryClassificationFFN)
    logits = torch.randn(1, 6, 1).expand(3, 6, 1)

    torch.testing.assert_close(ensemble.agreement(logits), torch.tensor(0.0), atol=1e-7, rtol=0)


def test_agreement_pulls_each_member_toward_a_fixed_mean():
    """The mean of the members is a constant target: the gradient with respect to a member's logit
    is that of a cross-entropy against the mean probability, :math:`(q - \\bar{p}) / n`."""
    ensemble = build_ensemble(nn.BinaryClassificationFFN)
    logits = torch.randn(3, 6, 1, requires_grad=True)

    ensemble.agreement(logits).backward()

    probs = logits.detach().sigmoid()
    torch.testing.assert_close(logits.grad, (probs - probs.mean(0)) / 6)


@pytest.mark.parametrize(
    "predictors",
    [
        [nn.MveFFN(input_dim=32), nn.MveFFN(input_dim=32)],
        [nn.RegressionFFN(input_dim=32), nn.BinaryClassificationFFN(input_dim=32)],
        [nn.RegressionFFN(input_dim=32), nn.RegressionFFN(input_dim=32, n_tasks=2)],
        [
            nn.MulticlassClassificationFFN(input_dim=32, n_classes=3),
            nn.MulticlassClassificationFFN(input_dim=32, n_classes=4),
        ],
    ],
    ids=[
        "unsupported predictor",
        "mixed predictors",
        "mixed numbers of tasks",
        "mixed numbers of classes",
    ],
)
def test_invalid_members(predictors):
    with pytest.raises(ValueError):
        EnsembleMPNN(build_members(predictors))
