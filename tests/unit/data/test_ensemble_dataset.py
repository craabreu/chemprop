import numpy as np
import pytest
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
import torch

from chemprop.data import (
    EnsembleDataset,
    EnsembleTrainingBatch,
    MoleculeDatapoint,
    MoleculeDataset,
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


def test_len(dataset, folds):
    assert len(EnsembleDataset(dataset, folds)) == len(dataset)


def test_getitem_pairs_datum_with_fold(dataset, folds):
    datum, fold = EnsembleDataset(dataset, folds)[5]

    np.testing.assert_array_equal(datum.y, dataset[5].y)
    assert fold == folds[5]


def test_length_mismatch(dataset, folds):
    with pytest.raises(ValueError):
        EnsembleDataset(dataset, folds[:-1])


def test_collate(dataset, folds):
    ensemble_dataset = EnsembleDataset(dataset, folds)
    idxs = [0, 1, 2, 3, 4]

    batch = collate_ensemble_batch([ensemble_dataset[i] for i in idxs])
    expected = collate_batch([dataset[i] for i in idxs])

    assert isinstance(batch, EnsembleTrainingBatch)
    assert isinstance(batch.batch, TrainingBatch)
    torch.testing.assert_close(batch.batch.Y, expected.Y)
    torch.testing.assert_close(batch.batch.bmg.V, expected.bmg.V)
    assert batch.fold.dtype == torch.long
    assert batch.fold.tolist() == folds[idxs].tolist()


def test_build_dataloader(dataset, folds):
    dataloader = build_dataloader(EnsembleDataset(dataset, folds), batch_size=8, shuffle=False)

    batch = next(iter(dataloader))

    assert isinstance(batch, EnsembleTrainingBatch)
    assert batch.fold.tolist() == folds[:8].tolist()


def ids(ensemble_dataset, fold=None):
    """the identities of the datapoints of an ensemble dataset, optionally those of a single fold"""
    datapoints = ensemble_dataset.dataset.data

    return [id(d) for d, f in zip(datapoints, ensemble_dataset.folds) if fold is None or f == fold]


def test_split_shared(dataset):
    train, val = EnsembleDataset.split(dataset, 4, "shared", val_size=0.2)

    assert (len(train), len(val)) == (80, 20)
    assert set(train.folds) == set(val.folds) == {-1}
    assert sorted(ids(train) + ids(val)) == sorted(map(id, dataset.data))


def test_split_disjoint(dataset):
    train, val = EnsembleDataset.split(dataset, 4, "disjoint", val_size=0.2)

    assert ids(train) == list(map(id, dataset.data))
    assert np.bincount(train.folds + 1).tolist() == [20, 20, 20, 20, 20]
    assert list(val.folds) == [0] * 20 + [1] * 20 + [2] * 20 + [3] * 20
    for i in range(4):
        assert sorted(ids(val, i)) == sorted(ids(train, i))


def test_split_disjoint_can_hold_out_all_data(dataset):
    train, val = EnsembleDataset.split(dataset, 5, "disjoint", val_size=0.2)

    assert np.bincount(train.folds).tolist() == [20, 20, 20, 20, 20]
    assert len(val) == len(dataset)


def test_split_disjoint_too_many_members(dataset):
    with pytest.raises(ValueError):
        EnsembleDataset.split(dataset, 6, "disjoint", val_size=0.2)


def test_split_disjoint_balances_small_validation_sets(mols, targets):
    dataset = MoleculeDataset([MoleculeDatapoint(mol, y) for mol, y in zip(mols[:15], targets)])

    train, _ = EnsembleDataset.split(dataset, 10, "disjoint", val_size=0.1)

    assert sorted(np.bincount(train.folds)) == [1] * 5 + [2] * 5


def test_split_disjoint_too_few_data(mols, targets):
    dataset = MoleculeDataset([MoleculeDatapoint(mol, y) for mol, y in zip(mols[:5], targets)])

    with pytest.raises(ValueError, match="Not enough labeled data"):
        EnsembleDataset.split(dataset, 10, "disjoint", val_size=0.1)


@pytest.mark.parametrize("validation,n_val", [("shared", 16), ("disjoint", 64)])
def test_split_keeps_unlabeled_data_for_training(mols, targets, validation, n_val):
    targets = targets.copy()
    targets[::5] = np.nan
    dataset = MoleculeDataset([MoleculeDatapoint(mol, y) for mol, y in zip(mols, targets)])
    unlabeled = set(map(id, dataset.data[::5]))

    train, val = EnsembleDataset.split(dataset, 4, validation, val_size=0.2)

    assert {i for i, fold in zip(ids(train), train.folds) if fold == -1} >= unlabeled
    assert not unlabeled & set(ids(val))
    assert len(val) == n_val


def test_split_disjoint_scaffold_balanced(dataset):
    _, val = EnsembleDataset.split(dataset, 3, val_size=0.2, split_type="scaffold_balanced")

    scaffolds = [
        {MurckoScaffoldSmiles(mol=d.mol) for d, f in zip(val.dataset.data, val.folds) if f == i}
        for i in range(3)
    ]

    assert np.bincount(val.folds).tolist() == [20, 20, 20]
    assert len(scaffolds[0] | scaffolds[1] | scaffolds[2]) == sum(map(len, scaffolds))


@pytest.mark.parametrize("split_type", ["kennard_stone", "kmeans"])
def test_split_disjoint_unsupported_split_type(dataset, split_type):
    with pytest.raises(ValueError):
        EnsembleDataset.split(dataset, 3, "disjoint", split_type=split_type)


def test_split_seed(dataset):
    folds = [EnsembleDataset.split(dataset, 4, seed=seed)[0].folds for seed in (0, 0, 1)]

    np.testing.assert_array_equal(folds[0], folds[1])
    assert not np.array_equal(folds[0], folds[2])


def test_split_returns_datasets_to_scale_as_usual(dataset):
    train, val = EnsembleDataset.split(dataset, 4, "disjoint", val_size=0.2)

    scaler = train.dataset.normalize_targets()
    val.dataset.normalize_targets(scaler)

    np.testing.assert_array_equal(dataset.Y, dataset._Y)
    for i in range(4):
        np.testing.assert_allclose(
            np.sort(val.dataset.Y[val.folds == i], 0), np.sort(train.dataset.Y[train.folds == i], 0)
        )
