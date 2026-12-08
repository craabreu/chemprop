from collections.abc import Iterable, Sequence, Sized
import copy
from enum import auto
import logging
import warnings

from astartes import train_test_split, train_val_test_split
from astartes.molecules import train_test_split_molecules, train_val_test_split_molecules
from astartes.utils.exceptions import InvalidConfigurationError
from astartes.utils.warnings import ImperfectSplittingWarning
import numpy as np
from rdkit import Chem

from chemprop.data.datapoints import LazyMoleculeDatapoint, MoleculeDatapoint, ReactionDatapoint
from chemprop.utils.utils import EnumMapping

logger = logging.getLogger(__name__)

Datapoints = Sequence[MoleculeDatapoint] | Sequence[ReactionDatapoint]
MulticomponentDatapoints = Sequence[Datapoints]


class SplitType(EnumMapping):
    SCAFFOLD_BALANCED = auto()
    RANDOM_WITH_REPEATED_SMILES = auto()
    RANDOM = auto()
    KENNARD_STONE = auto()
    KMEANS = auto()


def make_split_indices(
    mols: Sequence[Chem.Mol] | Sized,
    split: SplitType | str = "random",
    sizes: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    num_replicates: int = 1,
    num_folds: None = None,
) -> tuple[list[list[int]], ...]:
    """Splits data into training, validation, and test splits.

    Parameters
    ----------
    mols : Sequence[Chem.Mol] | Sized
        Sequence of RDKit molecules to use for structure based splitting or any object with a length
        equal to the number of datapoints if using random splitting
    split : SplitType | str, optional
        Split type, one of ~chemprop.data.utils.SplitType, by default "random"
    sizes : tuple[float, float, float], optional
        3-tuple with the proportions of data in the train, validation, and test sets, by default
        (0.8, 0.1, 0.1). Set the middle value to 0 for a two way split.
    seed : int, optional
        The random seed passed to astartes, by default 0
    num_replicates : int, optional
        Number of replicates, by default 1
    num_folds : None, optional
        This argument was removed in v2.1 - use `num_replicates` instead.

    Returns
    -------
    tuple[list[list[int]], ...]
        2- or 3-member tuple containing num_replicates length lists of training, validation, and testing indexes.

        .. important::
            Validation may or may not be present

    Raises
    ------
    ValueError
        Requested split sizes tuple not of length 3
    ValueError
        Unsupported split method requested
    """
    if num_folds is not None:
        raise RuntimeError("This argument was removed in v2.1 - use `num_replicates` instead.")
    if num_replicates == 1:
        logger.warning(
            "The return type of make_split_indices has changed in v2.1 - see help(make_split_indices)"
        )
    return _make_split_indices(mols, split, sizes, seed, num_replicates)


def _make_split_indices(
    mols: Sequence[Chem.Mol] | Sized,
    split: SplitType | str,
    sizes: tuple[float, float, float],
    seed: int,
    num_replicates: int,
) -> tuple[list[list[int]], ...]:
    if (num_splits := len(sizes)) != 3:
        raise ValueError(
            f"Specify sizes for train, validation, and test (got {num_splits} values)."
        )
    if sizes[0] == 1.0 and sizes[1] == 0.0 and sizes[2] == 0.0:
        return (
            [list(range(len(mols)))] * num_replicates,
            [[]] * num_replicates,
            [[]] * num_replicates,
        )
    # typically include a validation set
    include_val = True
    split_fun = train_val_test_split
    mol_split_fun = train_val_test_split_molecules
    # default sampling arguments for astartes sampler
    astartes_kwargs = dict(
        train_size=sizes[0], test_size=sizes[2], return_indices=True, random_state=seed
    )
    # if no validation set, reassign the splitting functions
    if sizes[1] == 0.0 or sizes[2] == 0.0:
        # flip val and test size if test size is 0 (to bypass astartes check)
        if sizes[2] == 0.0:
            astartes_kwargs["test_size"] = sizes[1]
        include_val = False
        split_fun = train_test_split
        mol_split_fun = train_test_split_molecules
    else:
        astartes_kwargs["val_size"] = sizes[1]

    n_datapoints = len(mols)
    train_replicates, val_replicates, test_replicates = [], [], []
    for _ in range(num_replicates):
        train, val, test = None, None, None
        match SplitType.get(split):
            case SplitType.SCAFFOLD_BALANCED:
                mols_without_atommaps = []
                for mol in mols:
                    copied_mol = copy.deepcopy(mol)
                    for atom in copied_mol.GetAtoms():
                        atom.SetAtomMapNum(0)
                    mols_without_atommaps.append(copied_mol)
                result = mol_split_fun(
                    np.array(mols_without_atommaps), sampler="scaffold", **astartes_kwargs
                )
                train, val, test = _unpack_astartes_result(result, include_val)

            # Use to constrain data with the same smiles go in the same split.
            case SplitType.RANDOM_WITH_REPEATED_SMILES:
                # get two arrays: one of all the smiles strings, one of just the unique
                all_smiles = np.array([Chem.MolToSmiles(mol) for mol in mols])
                unique_smiles = np.unique(all_smiles)

                # save a mapping of smiles -> all the indices that it appeared at
                smiles_indices = {}
                for smiles in unique_smiles:
                    smiles_indices[smiles] = np.where(all_smiles == smiles)[0].tolist()

                # randomly split the unique smiles
                result = split_fun(
                    np.arange(len(unique_smiles)), sampler="random", **astartes_kwargs
                )
                train_idxs, val_idxs, test_idxs = _unpack_astartes_result(result, include_val)

                # convert these to the 'actual' indices from the original list using the dict we made
                train = sum((smiles_indices[unique_smiles[i]] for i in train_idxs), [])
                val = sum((smiles_indices[unique_smiles[j]] for j in val_idxs), [])
                test = sum((smiles_indices[unique_smiles[k]] for k in test_idxs), [])

            case SplitType.RANDOM:
                result = split_fun(np.arange(n_datapoints), sampler="random", **astartes_kwargs)
                train, val, test = _unpack_astartes_result(result, include_val)

            case SplitType.KENNARD_STONE:
                result = mol_split_fun(
                    np.array(mols),
                    sampler="kennard_stone",
                    hopts=dict(metric="jaccard"),
                    fingerprint="morgan_fingerprint",
                    fprints_hopts=dict(n_bits=2048),
                    **astartes_kwargs,
                )
                train, val, test = _unpack_astartes_result(result, include_val)

            case SplitType.KMEANS:
                result = mol_split_fun(
                    np.array(mols),
                    sampler="kmeans",
                    hopts=dict(metric="jaccard"),
                    fingerprint="morgan_fingerprint",
                    fprints_hopts=dict(n_bits=2048),
                    **astartes_kwargs,
                )
                train, val, test = _unpack_astartes_result(result, include_val)

            case _:
                raise RuntimeError("Unreachable code reached!")

        # flip val and test back if test size is 0
        if sizes[2] == 0.0:
            val, test = test, val
        train_replicates.append(train)
        val_replicates.append(val)
        test_replicates.append(test)
        astartes_kwargs["random_state"] += 1
    return train_replicates, val_replicates, test_replicates


def make_fold_indices(
    mols: Sequence[Chem.Mol] | Sequence[int],
    n_folds: int,
    val_size: float = 0.1,
    split: SplitType | str = "random",
    seed: int = 0,
) -> list[list[int]]:
    """Draws disjoint validation sets, e.g., one for each member of an ensemble.

    Parameters
    ----------
    mols : Sequence[Chem.Mol] | Sequence[int]
        Sequence of RDKit molecules to draw the validation sets from, or any sequence with one item
        per datum if using random splitting. Any test data must have been removed from it.
    n_folds : int
        The number of validation sets
    val_size : float, optional
        The proportion of the data in each validation set, by default 0.1. The sizes of the
        validation sets of a random split differ by at most one datum.
    split : SplitType | str, optional
        Split type used to draw each validation set from the data that are not yet in one, by
        default "random"
    seed : int, optional
        The random seed passed to astartes, by default 0

    Returns
    -------
    list[list[int]]
        The indexes of the data in each validation set

    Raises
    ------
    ValueError
        The validation sets do not fit in the data
    ValueError
        Split type not supported for more than one validation set
    ValueError
        Not enough data to give each validation set a datum
    ValueError
        A validation set could not be drawn, e.g., because a scaffold is too common to fit in it
    """
    split = SplitType.get(split)
    if n_folds * val_size > 1 + 1e-8:
        raise ValueError(
            f"{n_folds} disjoint validation sets of size {val_size} do not fit in the data!"
        )
    # k-means keeps clusters whole, so sets drawn one after another differ widely in size.
    # Kennard-Stone is untested for more than one set.
    if n_folds > 1 and split in (SplitType.KENNARD_STONE, SplitType.KMEANS):
        raise ValueError(f"Unsupported split type for disjoint validation sets: {split}")
    n_val = round(n_folds * val_size * len(mols))
    if n_val < n_folds:
        raise ValueError(
            f"Not enough data for {n_folds} validation set(s) of size {val_size}. Got {len(mols)} data."
        )

    # astartes rounds the size of a validation set down in a split by scaffolds or clusters and
    # up in the others, so half a datum is added to or taken from the requested size to get it
    # exactly
    half = 0.5 if split in (SplitType.SCAFFOLD_BALANCED, SplitType.KMEANS) else -0.5
    rest = np.arange(len(mols))
    folds = []
    for i in range(n_folds):
        size = round(n_val / (n_folds - i))
        if size >= len(rest):
            idxs, rest = rest, np.array([], int)
        else:
            fraction = (size + half) / len(rest)
            sizes = (1 - fraction, fraction, 0.0)
            try:
                with warnings.catch_warnings():  # the half datum makes the split "imperfect"
                    warnings.simplefilter("ignore", ImperfectSplittingWarning)
                    _, (val,), _ = _make_split_indices(
                        [mols[j] for j in rest], split, sizes, seed, 1
                    )
            except InvalidConfigurationError as e:
                raise ValueError(
                    f"Could not draw a validation set of {size} data for fold {i} with a {split} "
                    "split! A scaffold may be too common to fit in the set."
                ) from e
            idxs, rest = rest[val], np.delete(rest, val)
        n_val -= len(idxs)
        folds.append(idxs.tolist())

    return folds


def _unpack_astartes_result(
    result: tuple, include_val: bool
) -> tuple[list[int], list[int], list[int]]:
    """Helper function to partition input data based on output of astartes sampler

    Parameters
    -----------
    result: tuple
        Output from call to astartes containing the split indices
    include_val: bool
        True if a validation set is included, False otherwise.

    Returns
    ---------
    train: list[int]
    val: list[int]
    .. important::
        validation possibly empty
    test: list[int]
    """
    train_idxs, val_idxs, test_idxs = [], [], []
    # astartes returns a set of lists containing the data, clusters (if applicable)
    # and indices (always last), so we pull out the indices
    if include_val:
        train_idxs, val_idxs, test_idxs = result[-3], result[-2], result[-1]
    else:
        train_idxs, test_idxs = result[-2], result[-1]
    return list(train_idxs), list(val_idxs), list(test_idxs)


def split_data_by_indices(
    data: Datapoints | MulticomponentDatapoints,
    train_indices: Iterable[Iterable[int]] | None = None,
    val_indices: Iterable[Iterable[int]] | None = None,
    test_indices: Iterable[Iterable[int]] | None = None,
):
    """Splits data into training, validation, and test groups based on split indices given."""

    train_data = _splitter_helper(data, train_indices)
    val_data = _splitter_helper(data, val_indices)
    test_data = _splitter_helper(data, test_indices)

    return train_data, val_data, test_data


def _splitter_helper(data, indices):
    if indices is None:
        return None

    if isinstance(data[0], (MoleculeDatapoint, LazyMoleculeDatapoint, ReactionDatapoint)):
        datapoints = data
        idxss = indices
        return [[datapoints[idx] for idx in idxs] for idxs in idxss]
    else:
        datapointss = data
        idxss = indices
        return [[[datapoints[idx] for idx in idxs] for datapoints in datapointss] for idxs in idxss]
