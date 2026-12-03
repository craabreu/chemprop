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


def test_forward_is_mean_of_members(batch):
    ensemble = build_ensemble(nn.RegressionFFN, n_tasks=2)

    expected = torch.stack([member(batch.bmg) for member in ensemble.members]).mean(0)

    torch.testing.assert_close(ensemble(batch.bmg), expected)


def test_save_members(batch, tmp_path):
    """The files are those of an ensemble of separately trained models."""
    ensemble = build_ensemble(nn.RegressionFFN)

    ensemble.save_members(tmp_path, ["y"])

    paths = [tmp_path / f"model_{i}" / "best.pt" for i in range(3)]
    preds = torch.stack([MPNN.load_from_file(path)(batch.bmg) for path in paths]).mean(0)
    torch.testing.assert_close(preds, ensemble(batch.bmg))
    assert torch.load(paths[0], weights_only=False)["output_columns"] == ["y"]


def test_agreement_regression():
    ensemble = build_ensemble(nn.RegressionFFN, n_tasks=2)
    preds = torch.randn(3, 6, 2)

    expected = sum((pred - preds.mean(0)).square().mean() for pred in preds)

    torch.testing.assert_close(ensemble.agreement_loss(preds), expected)


def test_agreement_binary_classification():
    ensemble = build_ensemble(nn.BinaryClassificationFFN, n_tasks=2)
    logits = torch.randn(3, 6, 2)

    mean = Bernoulli(logits.sigmoid().mean(0))
    expected = sum(kl_divergence(mean, Bernoulli(logits=x)).mean() for x in logits)

    torch.testing.assert_close(ensemble.agreement_loss(logits), expected)


def test_agreement_multiclass_classification():
    ensemble = build_ensemble(nn.MulticlassClassificationFFN, n_tasks=2, n_classes=4)
    logits = torch.randn(3, 6, 2, 4)

    mean = Categorical(logits.softmax(-1).mean(0))
    expected = sum(kl_divergence(mean, Categorical(logits=x)).mean() for x in logits)

    torch.testing.assert_close(ensemble.agreement_loss(logits), expected)


def test_agreement_pulls_each_member_toward_a_fixed_mean():
    """The mean of the members is a constant target: the gradient with respect to a member's logit
    is that of a cross-entropy against the mean probability, :math:`(q - \\bar{p}) / n`."""
    ensemble = build_ensemble(nn.BinaryClassificationFFN)
    logits = torch.randn(3, 6, 1, requires_grad=True)

    ensemble.agreement_loss(logits).backward()

    probs = logits.detach().sigmoid()
    torch.testing.assert_close(logits.grad, (probs - probs.mean(0)) / 6)


def test_load_from_checkpoint_not_strict(tmp_path):
    ensemble = build_ensemble(nn.RegressionFFN)
    state_dict = {
        key: value
        for key, value in ensemble.state_dict().items()
        if not key.startswith("members.0.message_passing")
    }
    torch.save({"hyper_parameters": ensemble.hparams, "state_dict": state_dict}, tmp_path / "ckpt")

    with pytest.raises(RuntimeError):
        EnsembleMPNN.load_from_checkpoint(tmp_path / "ckpt")
    loaded = EnsembleMPNN.load_from_checkpoint(tmp_path / "ckpt", strict=False)

    assert len(loaded.members) == 3


@pytest.mark.parametrize(
    "predictors",
    [
        [],
        [nn.MveFFN(input_dim=32), nn.MveFFN(input_dim=32)],
        [nn.RegressionFFN(input_dim=32), nn.BinaryClassificationFFN(input_dim=32)],
        [nn.RegressionFFN(input_dim=32), nn.RegressionFFN(input_dim=32, n_tasks=2)],
        [
            nn.MulticlassClassificationFFN(input_dim=32, n_classes=3),
            nn.MulticlassClassificationFFN(input_dim=32, n_classes=4),
        ],
        [
            nn.RegressionFFN(input_dim=32, output_transform=nn.UnscaleTransform([0.0], [1.0])),
            nn.RegressionFFN(input_dim=32, output_transform=nn.UnscaleTransform([0.0], [2.0])),
        ],
    ],
    ids=[
        "no members",
        "unsupported predictor",
        "mixed predictors",
        "mixed numbers of tasks",
        "mixed numbers of classes",
        "mixed target scalings",
    ],
)
def test_invalid_members(predictors):
    with pytest.raises(ValueError):
        EnsembleMPNN(build_members(predictors))
