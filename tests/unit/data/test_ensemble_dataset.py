import numpy as np
import pytest
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
import torch

from chemprop.data import (
    EnsembleDataset,
    EnsembleTrainingBatch,
    LabeledUnlabeledBatchSampler,
    MoleculeDatapoint,
    MoleculeDataset,
    ReactionDatapoint,
    ReactionDataset,
    TrainingBatch,
    build_dataloader,
    collate_batch,
    collate_ensemble_batch,
)


@pytest.fixture
def dataset(mols, targets):
    return MoleculeDataset([MoleculeDatapoint(mol, y) for mol, y in zip(mols, targets)])


@pytest.fixture
def folds(dataset):
    return np.arange(len(dataset)) % 4 - 1


@pytest.mark.parametrize(
    "change", [lambda folds: folds[:-1], lambda folds: folds + 0.5], ids=["length", "type"]
)
def test_invalid_folds(dataset, folds, change):
    with pytest.raises(ValueError):
        EnsembleDataset(dataset, change(folds))


def test_collate(dataset, folds):
    ensemble_dataset = EnsembleDataset(dataset, folds)
    idxs = [0, 1, 2, 3, 4]

    batch = collate_ensemble_batch([ensemble_dataset[i] for i in idxs])
    expected = collate_batch([dataset[i] for i in idxs])

    assert isinstance(batch, EnsembleTrainingBatch)
    assert isinstance(batch.data, TrainingBatch)
    torch.testing.assert_close(batch.data.Y, expected.Y)
    torch.testing.assert_close(batch.data.bmg.V, expected.bmg.V)
    assert batch.fold.dtype == torch.long
    assert batch.fold.tolist() == folds[idxs].tolist()


def test_build_dataloader(dataset, folds):
    dataloader = build_dataloader(EnsembleDataset(dataset, folds), batch_size=8, shuffle=False)

    batch = next(iter(dataloader))

    assert isinstance(batch, EnsembleTrainingBatch)
    assert batch.fold.tolist() == folds[:8].tolist()


def test_build_dataloader_batch_sampler(dataset, folds):
    sampler = LabeledUnlabeledBatchSampler(np.arange(len(dataset)) >= 80, batch_size=8, seed=0)

    dataloader = build_dataloader(EnsembleDataset(dataset, folds), batch_sampler=sampler)

    assert [len(batch.fold) for batch in dataloader] == [16] * 10


def ids(ensemble_dataset, fold=None):
    """the identities of the datapoints of an ensemble dataset, optionally those of a single fold"""
    datapoints = ensemble_dataset.dataset.data

    return [id(d) for d, f in zip(datapoints, ensemble_dataset.folds) if fold is None or f == fold]


def test_shared_batch_size(mols, targets):
    """Each of four members is held out from 2 of the 10 labeled data, so it trains on 4/5 of a
    batch. The unlabeled data do not count."""
    targets = np.concatenate([targets[:10], np.full((5, 1), np.nan)])
    dataset = MoleculeDataset([MoleculeDatapoint(mol, y) for mol, y in zip(mols[:15], targets)])
    folds = [0, 0, 1, 1, 2, 2, 3, 3, -1, -1, -1, -1, -1, -1, -1]

    assert EnsembleDataset(dataset, folds).shared_batch_size(64) == 80
    assert EnsembleDataset(dataset, np.full(15, -1)).shared_batch_size(64) == 64


def test_from_validation_indices_must_not_overlap(dataset):
    with pytest.raises(ValueError, match="overlap"):
        EnsembleDataset.from_validation_indices(dataset, [[0, 1, 2], [2, 3]])


def test_split_not_disjoint(dataset):
    train, val = EnsembleDataset.split(dataset, 4, disjoint=False, val_size=0.2)

    assert (len(train), len(val)) == (80, 20)
    assert set(train.folds) == set(val.folds) == {-1}
    assert sorted(ids(train) + ids(val)) == sorted(map(id, dataset.data))


def test_split_disjoint(dataset):
    train, val = EnsembleDataset.split(dataset, 4, val_size=0.2)

    assert ids(train) == list(map(id, dataset.data))
    assert np.bincount(train.folds + 1).tolist() == [20, 20, 20, 20, 20]
    assert list(val.folds) == [0] * 20 + [1] * 20 + [2] * 20 + [3] * 20
    for i in range(4):
        assert sorted(ids(val, i)) == sorted(ids(train, i))


def test_split_disjoint_can_hold_out_all_data(dataset):
    train, val = EnsembleDataset.split(dataset, 5, val_size=0.2)

    assert np.bincount(train.folds).tolist() == [20, 20, 20, 20, 20]
    assert len(val) == len(dataset)


@pytest.mark.parametrize("disjoint,n_val", [(False, 16), (True, 64)])
def test_split_keeps_unlabeled_data_for_training(mols, targets, disjoint, n_val):
    targets = targets.copy()
    targets[::5] = np.nan
    dataset = MoleculeDataset([MoleculeDatapoint(mol, y) for mol, y in zip(mols, targets)])
    unlabeled = set(map(id, dataset.data[::5]))

    train, val = EnsembleDataset.split(dataset, 4, disjoint, val_size=0.2)

    assert {i for i, fold in zip(ids(train), train.folds) if fold == -1} >= unlabeled
    assert not unlabeled & set(ids(val))
    assert len(val) == n_val


def test_split_passes_split_type_and_seed(dataset):
    """The scaffolds of 100 test molecules put a different number of them in the first set."""
    folds = [
        EnsembleDataset.split(dataset, 3, val_size=0.2, split_type=split_type, seed=seed)[0].folds
        for split_type, seed in [
            ("random", 0),
            ("random", 0),
            ("random", 1),
            ("scaffold_balanced", 0),
        ]
    ]

    np.testing.assert_array_equal(folds[0], folds[1])
    assert not np.array_equal(folds[0], folds[2])
    assert not np.array_equal(folds[0], folds[3])


def test_split_returns_datasets_to_scale_as_usual(dataset):
    train, val = EnsembleDataset.split(dataset, 4, val_size=0.2)

    scaler = train.dataset.normalize_targets()
    val.dataset.normalize_targets(scaler)

    np.testing.assert_array_equal(dataset.Y, dataset._Y)
    for i in range(4):
        np.testing.assert_allclose(
            np.sort(val.dataset.Y[val.folds == i], 0), np.sort(train.dataset.Y[train.folds == i], 0)
        )


def test_split_reactions_by_reactant(rxn_regression_data):
    smis, Y = rxn_regression_data
    dataset = ReactionDataset([ReactionDatapoint.from_smi(smi, y) for smi, y in zip(smis, Y)])

    train, _ = EnsembleDataset.split(dataset, 2, val_size=0.2, split_type="scaffold_balanced")

    scaffolds = [
        {MurckoScaffoldSmiles(mol=d.rct) for d, f in zip(dataset.data, train.folds) if f == i}
        for i in (-1, 0, 1)
    ]
    assert len(scaffolds[0] | scaffolds[1] | scaffolds[2]) == sum(map(len, scaffolds))
