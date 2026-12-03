"""These integration tests are designed to ensure that an :class:`EnsembleMPNN` trains and validates
each of its members on the member's own share of the data, as if the member were trained alone."""

import copy

from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from chemprop import nn
from chemprop.data import (
    EnsembleDataset,
    LabeledUnlabeledBatchSampler,
    MoleculeDatapoint,
    MoleculeDataset,
    collate_batch,
    collate_ensemble_batch,
)
from chemprop.models import MPNN, EnsembleMPNN, save_model

pytestmark = pytest.mark.integration

N_LABELED = 16
N_UNLABELED = 8


@pytest.fixture
def labeled_data(mol_regression_data):
    smis, Y = mol_regression_data

    return [MoleculeDatapoint.from_smi(smi, y) for smi, y in zip(smis[:N_LABELED], Y)]


@pytest.fixture
def unlabeled_data(mol_regression_data):
    smis, _ = mol_regression_data

    return [MoleculeDatapoint.from_smi(smi, [np.nan]) for smi in smis[-N_UNLABELED:]]


@pytest.fixture
def members():
    pl.seed_everything(0)

    return [
        MPNN(nn.BondMessagePassing(d_h=32), nn.MeanAggregation(), nn.RegressionFFN(input_dim=32))
        for _ in range(3)
    ]


class LossRecorder(pl.Callback):
    def __init__(self):
        self.losses = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.losses.append(outputs["loss"].detach())


def build_trainer(**kwargs):
    kwargs = dict(logger=False, enable_checkpointing=False) | kwargs

    return pl.Trainer(
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
        devices=1,
        **kwargs,
    )


def build_dataloader(data, folds, batch_size):
    dataset = EnsembleDataset(MoleculeDataset(data), folds)

    return DataLoader(dataset, batch_size, collate_fn=collate_ensemble_batch)


def supervised_loss(member, batch, rows):
    with torch.no_grad():
        return F.mse_loss(member(batch.bmg)[rows], batch.Y[rows])


@pytest.mark.parametrize(
    "folds",
    [np.full(N_LABELED, -1), np.arange(N_LABELED) % 4 - 1, np.zeros(N_LABELED, int)],
    ids=["no folds", "one fold per member", "a member without training data"],
)
def test_member_trains_on_data_outside_its_fold(members, labeled_data, folds):
    dataloader = build_dataloader(labeled_data, folds, N_LABELED)
    batch, fold = next(iter(dataloader))
    expected = sum(
        supervised_loss(member, batch, fold != i)
        for i, member in enumerate(members)
        if (fold != i).any()
    )

    recorder = LossRecorder()
    build_trainer(max_steps=1, callbacks=[recorder]).fit(EnsembleMPNN(members), dataloader)

    torch.testing.assert_close(recorder.losses[0], expected)


def test_batch_without_training_data_is_skipped(members, unlabeled_data):
    expected = copy.deepcopy(members)
    dataloader = build_dataloader(unlabeled_data, np.full(N_UNLABELED, -1), N_UNLABELED)

    build_trainer(max_epochs=1).fit(EnsembleMPNN(members), dataloader)

    for member, expected_member in zip(members, expected):
        for param, expected_param in zip(member.parameters(), expected_member.parameters()):
            torch.testing.assert_close(param, expected_param)


def test_agreement_on_unlabeled_data_is_added_to_the_loss(members, labeled_data, unlabeled_data):
    ensemble = EnsembleMPNN(members, agreement_weight=0.5, agreement_warmup_epochs=0)
    folds = np.r_[np.arange(N_LABELED) % 4 - 1, np.full(N_UNLABELED, -1)]
    dataloader = build_dataloader(labeled_data + unlabeled_data, folds, len(folds))
    batch, fold = next(iter(dataloader))
    labeled = batch.Y.isfinite().squeeze(1)
    with torch.no_grad():
        preds = torch.stack([member(batch.bmg) for member in members])
        expected = 0.5 * ensemble.agreement_loss(preds[:, ~labeled]) + sum(
            supervised_loss(member, batch, labeled & (fold != i))
            for i, member in enumerate(members)
        )

    recorder = LossRecorder()
    build_trainer(max_steps=1, callbacks=[recorder]).fit(ensemble, dataloader)

    torch.testing.assert_close(recorder.losses[0], expected)


def test_agreement_weight_warms_up_linearly(members, labeled_data, unlabeled_data):
    class WeightRecorder(pl.Callback):
        def __init__(self):
            self.weights = []

        def on_train_batch_end(self, trainer, *args):
            self.weights.append(trainer.callback_metrics["agreement_weight"].item())

    ensemble = EnsembleMPNN(members, agreement_weight=0.8, agreement_warmup_epochs=2)
    folds = np.full(N_LABELED + N_UNLABELED, -1)
    dataset = EnsembleDataset(MoleculeDataset(labeled_data + unlabeled_data), folds)
    sampler = LabeledUnlabeledBatchSampler(np.arange(len(folds)) >= N_LABELED, batch_size=8)
    dataloader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_ensemble_batch)

    recorder = WeightRecorder()
    build_trainer(max_epochs=3, callbacks=[recorder]).fit(ensemble, dataloader)

    assert recorder.weights == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 0.8])


def test_member_validates_on_its_fold_and_on_shared_data(members, labeled_data):
    folds = np.repeat([-1, 0, 1, 2], [2, 4, 5, 5])
    batch, fold = next(iter(build_dataloader(labeled_data, folds, N_LABELED)))
    expected = [
        supervised_loss(member, batch, (fold == i) | (fold == -1))
        for i, member in enumerate(members)
    ]

    ensemble = EnsembleMPNN(members)
    (results,) = build_trainer().validate(ensemble, build_dataloader(labeled_data, folds, 6))

    for i, loss in enumerate(expected):
        assert results[f"val_loss_{i}"] == pytest.approx(loss.item())
    assert results["val_loss"] == pytest.approx(torch.stack(expected).mean().item())


def test_member_without_validation_data_is_left_out_of_the_mean(members, labeled_data):
    """The validation data may not reach all members, e.g., in the sanity check of a trainer."""
    folds = np.repeat([0, 1, 2], [6, 5, 5])
    dataloader = build_dataloader(labeled_data, folds, 6)
    batch, _ = next(iter(dataloader))
    expected = supervised_loss(members[0], batch, slice(None))

    (results,) = build_trainer(limit_val_batches=1).validate(EnsembleMPNN(members), dataloader)

    assert results == pytest.approx({"val_loss_0": expected.item(), "val_loss": expected.item()})


def test_validation_loss_starts_afresh_each_epoch(members, labeled_data):
    folds = np.full(N_LABELED, -1)
    ensemble = EnsembleMPNN(members)
    trainer = build_trainer()

    trainer.validate(ensemble, build_dataloader(labeled_data[:8], folds[:8], 8))
    (results,) = trainer.validate(ensemble, build_dataloader(labeled_data[8:], folds[8:], 8))

    batch, _ = next(iter(build_dataloader(labeled_data[8:], folds[8:], 8)))
    expected = supervised_loss(members[0], batch, slice(None))
    assert results["val_loss_0"] == pytest.approx(expected.item())


def test_validation_with_a_loss_function_that_does_not_count_samples(labeled_data):
    """The Matthews correlation coefficient of a classifier is calculated from confusion matrices."""
    for i, datapoint in enumerate(labeled_data):
        datapoint.y = np.array([i % 2], float)
    predictors = [
        nn.BinaryClassificationFFN(input_dim=32, criterion=nn.BinaryMCCLoss()) for _ in range(3)
    ]
    members = [
        MPNN(nn.BondMessagePassing(d_h=32), nn.MeanAggregation(), predictor)
        for predictor in predictors
    ]
    dataloader = build_dataloader(labeled_data, np.arange(N_LABELED) % 3, 8)

    trainer = build_trainer(max_epochs=1)
    trainer.fit(EnsembleMPNN(members), dataloader, dataloader)

    assert {"val_loss", "val_loss_0", "val_loss_1", "val_loss_2"} <= set(trainer.callback_metrics)


def test_validation_keeps_input_transforms_off(labeled_data):
    """Like an :class:`MPNN`, an :class:`EnsembleMPNN` validates on data that are already scaled."""
    for datapoint in labeled_data:
        datapoint.x_d = datapoint.y
    members = [
        MPNN(
            nn.BondMessagePassing(d_h=32),
            nn.MeanAggregation(),
            nn.RegressionFFN(input_dim=33),
            X_d_transform=nn.ScaleTransform([1.0], [2.0]),
        )
        for _ in range(2)
    ]
    dataloader = build_dataloader(labeled_data, np.full(N_LABELED, -1), N_LABELED)
    (bmg, V_d, X_d, Y, *_), _ = next(iter(dataloader))
    with torch.no_grad():
        expected = [F.mse_loss(member(bmg, V_d, X_d), Y) for member in members]

    (results,) = build_trainer().validate(EnsembleMPNN(members), dataloader)

    for i, loss in enumerate(expected):
        assert results[f"val_loss_{i}"] == pytest.approx(loss.item())


def test_joint_training_matches_separate_training(members, labeled_data):
    loners = copy.deepcopy(members)
    dataset = MoleculeDataset(labeled_data)

    dataloader = build_dataloader(labeled_data, np.full(N_LABELED, -1), 8)
    build_trainer(max_epochs=2).fit(EnsembleMPNN(members), dataloader)
    for loner in loners:
        build_trainer(max_epochs=2).fit(loner, DataLoader(dataset, 8, collate_fn=collate_batch))

    for member, loner in zip(members, loners):
        for param, expected in zip(member.parameters(), loner.parameters()):
            torch.testing.assert_close(param, expected)


def test_member_trains_alone_afterwards_as_a_fresh_copy_would(members, labeled_data, tmp_path):
    """Training in an ensemble leaves nothing behind in a member's loss function."""
    dataloader = build_dataloader(labeled_data, np.full(N_LABELED, -1), 8)
    build_trainer(max_epochs=1).fit(EnsembleMPNN(members), dataloader)
    save_model(tmp_path / "member.pt", members[0])
    dataloader = DataLoader(MoleculeDataset(labeled_data), 8, collate_fn=collate_batch)
    losses = []
    for member in (members[0], MPNN.load_from_file(tmp_path / "member.pt")):
        trainer = build_trainer(max_epochs=1)
        trainer.fit(member, dataloader)
        losses.append(trainer.callback_metrics["train_loss_epoch"].item())

    assert losses[0] == pytest.approx(losses[1])


def test_load_from_checkpoint(members, labeled_data, tmp_path):
    """The checkpoint of the best epoch gives back the ensemble as it was at that epoch."""
    dataloader = build_dataloader(labeled_data, np.arange(N_LABELED) % 3, 8)
    checkpointing = ModelCheckpoint(tmp_path, monitor="val_loss")
    trainer = build_trainer(max_epochs=3, enable_checkpointing=True, callbacks=[checkpointing])
    trainer.fit(EnsembleMPNN(members, agreement_weight=0.5), dataloader, dataloader)
    expected = torch.load(checkpointing.best_model_path, weights_only=False)["state_dict"]

    ensemble = EnsembleMPNN.load_from_checkpoint(checkpointing.best_model_path)

    assert ensemble.agreement_weight == 0.5
    assert ensemble.state_dict().keys() == expected.keys()
    for key, value in ensemble.state_dict().items():
        torch.testing.assert_close(value, expected[key])


def test_quick(members, labeled_data, unlabeled_data, tmp_path):
    """Train with both a fold per member and unlabeled data, monitoring the mean validation loss."""
    dataset = MoleculeDataset(labeled_data + unlabeled_data)
    train_dataset, val_dataset = EnsembleDataset.split(dataset, 3, val_size=0.25)
    val_dataset.dataset.normalize_targets(train_dataset.dataset.normalize_targets())
    unlabeled = np.isnan(train_dataset.dataset.Y).all(1)
    sampler = LabeledUnlabeledBatchSampler(unlabeled, batch_size=8, seed=0)
    train_loader = DataLoader(
        train_dataset, batch_sampler=sampler, collate_fn=collate_ensemble_batch
    )
    val_loader = DataLoader(val_dataset, 8, collate_fn=collate_ensemble_batch)

    ensemble = EnsembleMPNN(members, agreement_weight=1.0, agreement_warmup_epochs=1)
    trainer = build_trainer(
        max_epochs=2,
        enable_checkpointing=True,
        callbacks=[EarlyStopping("val_loss"), ModelCheckpoint(tmp_path, monitor="val_loss")],
    )
    trainer.fit(ensemble, train_loader, val_loader)

    assert trainer.callback_metrics["val_loss"].isfinite()
    assert list(tmp_path.glob("*.ckpt"))

    test_loader = DataLoader(MoleculeDataset(labeled_data), 8, collate_fn=collate_batch)
    preds = torch.cat(trainer.predict(ensemble, test_loader))

    assert preds.shape == (N_LABELED, 1)
