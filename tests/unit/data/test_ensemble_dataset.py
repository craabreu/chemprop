import numpy as np
import pytest
import torch

from chemprop.data import (
    EnsembleDataset,
    EnsembleTrainingBatch,
    MoleculeDatapoint,
    MoleculeDataset,
    TrainingBatch,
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
