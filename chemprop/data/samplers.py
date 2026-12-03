from itertools import chain
import math
from typing import Iterator, Optional

import numpy as np
from torch.utils.data import Sampler


class SeededSampler(Sampler):
    """A :class`SeededSampler` is a class for iterating through a dataset in a randomly seeded
    fashion"""

    def __init__(self, N: int, seed: int):
        if seed is None:
            raise ValueError("arg 'seed' was `None`! A SeededSampler must be seeded!")

        self.idxs = np.arange(N)
        self.rg = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[int]:
        """an iterator over indices to sample."""
        self.rg.shuffle(self.idxs)

        return iter(self.idxs)

    def __len__(self) -> int:
        """the number of indices that will be sampled."""
        return len(self.idxs)


class ClassBalanceSampler(Sampler):
    """A :class:`ClassBalanceSampler` samples data from a :class:`MolGraphDataset` such that
    positive and negative classes are equally sampled

    Parameters
    ----------
    dataset : MolGraphDataset
        the dataset from which to sample
    seed : int
        the random seed to use for shuffling (only used when `shuffle` is `True`)
    shuffle : bool, default=False
        whether to shuffle the data during sampling
    """

    def __init__(self, Y: np.ndarray, seed: Optional[int] = None, shuffle: bool = False):
        self.shuffle = shuffle
        self.rg = np.random.default_rng(seed)

        idxs = np.arange(len(Y))
        actives = Y.any(1)

        self.pos_idxs = idxs[actives]
        self.neg_idxs = idxs[~actives]

        self.length = 2 * min(len(self.pos_idxs), len(self.neg_idxs))

    def __iter__(self) -> Iterator[int]:
        """an iterator over indices to sample."""
        if self.shuffle:
            self.rg.shuffle(self.pos_idxs)
            self.rg.shuffle(self.neg_idxs)

        return chain(*zip(self.pos_idxs, self.neg_idxs))

    def __len__(self) -> int:
        """the number of indices that will be sampled."""
        return self.length


class LabeledUnlabeledBatchSampler(Sampler):
    """A :class:`LabeledUnlabeledBatchSampler` yields batches of indices with a fixed mix of labeled
    and unlabeled data, whatever their proportion in the dataset

    Each batch holds up to ``batch_size`` labeled indices followed by ``unlabeled_batch_size``
    unlabeled ones. One epoch is one shuffled pass over the labeled data. The unlabeled data are
    cycled through in shuffled passes that continue from one epoch to the next.

    Parameters
    ----------
    unlabeled : np.ndarray
        a boolean array of shape ``n`` that is `True` where a datapoint is unlabeled
    batch_size : int, default=64
        the number of labeled indices in each batch
    unlabeled_batch_size : int | None, default=None
        the number of unlabeled indices in each batch. If ``None``, it is ``batch_size``.
    seed : int | None, default=None
        the random seed to use for shuffling

    Raises
    ------
    ValueError
        if there are no labeled or no unlabeled datapoints
    """

    def __init__(
        self,
        unlabeled: np.ndarray,
        batch_size: int = 64,
        unlabeled_batch_size: Optional[int] = None,
        seed: Optional[int] = None,
    ):
        unlabeled = np.asarray(unlabeled, bool)
        self.labeled_idxs = np.flatnonzero(~unlabeled)
        self.unlabeled_idxs = np.flatnonzero(unlabeled)
        if len(self.labeled_idxs) == 0 or len(self.unlabeled_idxs) == 0:
            raise ValueError("arg 'unlabeled' must flag some, but not all, of the datapoints!")

        self.batch_size = batch_size
        self.unlabeled_batch_size = unlabeled_batch_size or batch_size
        self.rg = np.random.default_rng(seed)
        self.pool = np.array([], int)

    def __iter__(self) -> Iterator[list[int]]:
        """an iterator over batches of indices to sample."""
        labeled_idxs = self.rg.permutation(self.labeled_idxs)

        for i in range(0, len(labeled_idxs), self.batch_size):
            while len(self.pool) < self.unlabeled_batch_size:
                self.pool = np.concatenate([self.pool, self.rg.permutation(self.unlabeled_idxs)])
            unlabeled_idxs, self.pool = np.split(self.pool, [self.unlabeled_batch_size])

            yield [*labeled_idxs[i : i + self.batch_size].tolist(), *unlabeled_idxs.tolist()]

    def __len__(self) -> int:
        """the number of batches that will be sampled."""
        return math.ceil(len(self.labeled_idxs) / self.batch_size)
