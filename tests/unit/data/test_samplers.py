import numpy as np
import pytest

from chemprop.data import (
    ClassBalanceSampler,
    LabeledUnlabeledBatchSampler,
    MoleculeDatapoint,
    MoleculeDataset,
    SeededSampler,
)
from chemprop.featurizers.molgraph import SimpleMoleculeMolGraphFeaturizer


@pytest.fixture(params=[0.0, 0.1, 0.5, 1.0])
def threshold(request):
    return request.param


@pytest.fixture
def bin_targets(targets, threshold):
    return targets <= threshold


@pytest.fixture
def featurizer():
    return SimpleMoleculeMolGraphFeaturizer()


@pytest.fixture
def dataset(mols, targets, featurizer):
    data = [MoleculeDatapoint(mol, y) for mol, y in zip(mols, targets)]
    return MoleculeDataset(data, featurizer)


@pytest.fixture(params=[0, 24, 100])
def seed(request):
    return request.param


@pytest.fixture
def class_sampler(mols, bin_targets, featurizer):
    data = [MoleculeDatapoint(mol, y) for mol, y in zip(mols, bin_targets)]
    dset = MoleculeDataset(data, featurizer)

    return ClassBalanceSampler(dset.Y, shuffle=True)


def test_seeded_no_seed(dataset):
    with pytest.raises(ValueError):
        SeededSampler(len(dataset), None)


def test_seeded_shuffle(dataset, seed):
    sampler = SeededSampler(len(dataset), seed)

    assert list(sampler) != list(sampler)


def test_seeded_fixed_shuffle(dataset, seed):
    sampler1 = SeededSampler(len(dataset), seed)
    sampler2 = SeededSampler(len(dataset), seed)

    idxs1 = list(sampler1)
    idxs2 = list(sampler2)

    assert idxs1 == idxs2


def test_class_balance_length(class_sampler, bin_targets: np.ndarray):
    n_actives = bin_targets.any(1).sum(0)
    n_inactives = len(bin_targets) - n_actives
    expected_length = 2 * min(n_actives, n_inactives)

    assert len(class_sampler) == expected_length


def test_class_balance_sample(class_sampler, bin_targets: np.ndarray):
    idxs = list(class_sampler)

    # sampled indices should be 50/50 actives/inacitves
    assert sum(bin_targets[idxs]) == len(idxs) // 2


def test_class_balance_shuffle(class_sampler):
    idxs1 = list(class_sampler)
    idxs2 = list(class_sampler)

    if len(class_sampler) == 0:
        pytest.skip("no indices to sample!")

    assert idxs1 != idxs2


def test_seed_class_balance_shuffle(mols, bin_targets, featurizer, seed):
    data = [MoleculeDatapoint(mol, y) for mol, y in zip(mols, bin_targets)]
    dset = MoleculeDataset(data, featurizer)

    sampler = ClassBalanceSampler(dset.Y, seed, True)

    if len(sampler) == 0:
        pytest.skip("no indices to sample!")

    assert list(sampler) != list(sampler)


def test_seed_class_balance_reproducibility(mols, bin_targets, featurizer, seed):
    data = [MoleculeDatapoint(mol, y) for mol, y in zip(mols, bin_targets)]
    dset = MoleculeDataset(data, featurizer)

    sampler1 = ClassBalanceSampler(dset.Y, seed, True)
    sampler2 = ClassBalanceSampler(dset.Y, seed, True)

    assert list(sampler1) == list(sampler2)


@pytest.fixture
def unlabeled():
    """a mask over 25 rows: 17 labeled rows followed by 8 unlabeled ones"""
    return np.arange(25) >= 17


def test_labeled_unlabeled_epoch(unlabeled):
    """An epoch is one pass over the labeled rows, with as many unlabeled rows in each batch."""
    sampler = LabeledUnlabeledBatchSampler(unlabeled, batch_size=4, seed=0)

    batches = [np.array(batch) for batch in sampler]
    idxs = np.concatenate(batches)

    assert len(sampler) == len(batches) == 5
    assert [(~unlabeled[batch]).sum() for batch in batches] == [4, 4, 4, 4, 1]
    assert [unlabeled[batch].sum() for batch in batches] == [4, 4, 4, 4, 4]
    assert sorted(idxs[~unlabeled[idxs]]) == list(range(17))


def test_labeled_unlabeled_batch_sizes_can_differ(unlabeled):
    sampler = LabeledUnlabeledBatchSampler(unlabeled, batch_size=4, unlabeled_batch_size=2, seed=0)

    batches = [np.array(batch) for batch in sampler]

    assert [(~unlabeled[batch]).sum() for batch in batches] == [4, 4, 4, 4, 1]
    assert [unlabeled[batch].sum() for batch in batches] == [2, 2, 2, 2, 2]


def test_labeled_unlabeled_cycles_unlabeled_rows_across_epochs(unlabeled):
    sampler = LabeledUnlabeledBatchSampler(unlabeled, batch_size=4, seed=0)

    idxs = np.concatenate(list(sampler) + list(sampler))
    drawn = idxs[unlabeled[idxs]].reshape(5, 8)

    for cycle in drawn:
        assert sorted(cycle) == list(range(17, 25))


def test_labeled_unlabeled_shuffle(unlabeled):
    sampler1 = LabeledUnlabeledBatchSampler(unlabeled, batch_size=4, seed=0)
    sampler2 = LabeledUnlabeledBatchSampler(unlabeled, batch_size=4, seed=0)

    epochs = [list(sampler1), list(sampler1)]

    assert epochs[0] != epochs[1]
    assert epochs[0] == list(sampler2)


@pytest.mark.parametrize("unlabeled", [np.zeros(5, bool), np.ones(5, bool)])
def test_labeled_unlabeled_needs_both_kinds(unlabeled):
    with pytest.raises(ValueError):
        LabeledUnlabeledBatchSampler(unlabeled, batch_size=4)
