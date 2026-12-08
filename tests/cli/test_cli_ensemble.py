"""This tests the CLI functionality of training an ensemble with disjoint validation sets and with
agreement on unlabeled data.
"""

import json
from pathlib import Path

from configargparse import ArgumentError
import numpy as np
import pandas as pd
import pytest

from chemprop.cli.main import main
from chemprop.cli.train import _natural_key, normalize_inputs
from chemprop.data import EnsembleDataset
from chemprop.models import MPNN, save_model
from chemprop.nn import BondMessagePassing, MeanAggregation, RegressionFFN

pytestmark = pytest.mark.CLI


@pytest.fixture
def data_path(data_dir):
    return str(data_dir / "regression" / "mol" / "mol.csv")


@pytest.fixture
def input_fit_sizes(monkeypatch):
    """the sizes of the datasets that the input scalers are fit on"""
    sizes = []

    def spy(train_dset, val_dset, args):
        sizes.append(len(train_dset))
        return normalize_inputs(train_dset, val_dset, args)

    monkeypatch.setattr("chemprop.cli.train.normalize_inputs", spy)
    return sizes


def train(monkeypatch, data_path, save_dir, *extra_args):
    args = ["chemprop", "train", "-i", data_path, "--epochs", "3", "--num-workers", "0"]
    args += ["--message-hidden-dim", "32", "--ffn-hidden-dim", "32"]
    args += ["--save-dir", str(save_dir), "--ensemble-size", "3", *extra_args]
    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    with open(save_dir / "splits.json") as f:
        return json.load(f)


@pytest.mark.parametrize(
    "args, match",
    [
        (["--disjoint-validation", "--ensemble-size", "1"], "ensemble size"),
        (["--disjoint-validation", "--splits-column", "split"], "--splits-column"),
        (["--disjoint-validation", "--task-type", "regression-mve"], "regression-mve"),
        (["--disjoint-validation", "--use-cuikmolmaker-featurization"], "cuik"),
        (["--agreement-weight", "-1.0"], "--agreement-weight must not"),
        (["--disjoint-validation", "--agreement-warmup-epochs", "-1"], "--agreement-warmup"),
        (["--agreement-weight", "1.0"], "without target values"),
        (["--disjoint-validation", "--split-sizes", "0.9", "0", "0.1"], "need validation data"),
        (
            ["--disjoint-validation", "--split-sizes", "0.89", "0.01", "0.1", "--batch-norm"],
            "--batch-size",
        ),
    ],
)
def test_train_ensemble_refusals(monkeypatch, data_path, tmp_path, args, match):
    with pytest.raises(ArgumentError, match=match):
        train(monkeypatch, data_path, tmp_path, *args)


@pytest.mark.parametrize(
    "val, args, match",
    [
        ([list(range(80, 85)), list(range(85, 90))], [], "needs --disjoint-validation"),
        (list(range(80, 90)), ["--disjoint-validation"], "one list"),
        (
            [list(range(80, 84)), list(range(83, 87)), list(range(87, 90))],
            ["--disjoint-validation"],
            "disjoint",
        ),
    ],
)
def test_splits_file_refusals(monkeypatch, data_path, tmp_path, val, args, match):
    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps([{"train": list(range(90)), "val": val, "test": list(range(90, 100))}])
    )

    with pytest.raises(ArgumentError, match=match):
        train(monkeypatch, data_path, tmp_path / "out", "--splits-file", str(splits_file), *args)


def test_train_disjoint_validation(monkeypatch, data_path, tmp_path, input_fit_sizes):
    (splits,) = train(
        monkeypatch,
        data_path,
        tmp_path / "a",
        "--disjoint-validation",
        "--metrics",
        "r2",
        "--tracking-metric",
        "r2",
    )

    assert set(input_fit_sizes) == {90}  # inputs are scaled with all data outside the test set
    val = [set(idxs) for idxs in splits["val"]]
    assert [len(idxs) for idxs in val] == [10, 10, 10]
    assert len(val[0] | val[1] | val[2]) == 30
    assert len(splits["test"]) == 10
    assert sorted(splits["train"] + splits["test"]) == list(range(100))
    for i in range(3):
        assert (tmp_path / "a" / f"model_{i}" / "best.pt").exists()
    assert len(pd.read_csv(tmp_path / "a" / "test_predictions.csv")) == 10

    args = ["--disjoint-validation", "--splits-file", str(tmp_path / "a" / "splits.json")]
    (replayed,) = train(monkeypatch, data_path, tmp_path / "b", *args)
    assert replayed == splits


def test_train_disjoint_validation_sets_may_cover_all_data(monkeypatch, data_path, tmp_path):
    args = ["--disjoint-validation", "--ensemble-size", "5", "--split-sizes", "0.8", "0.2", "0"]
    (splits,) = train(monkeypatch, data_path, tmp_path, *args)

    assert sorted(sum(splits["val"], [])) == sorted(splits["train"]) == list(range(100))
    for i in range(5):
        assert (tmp_path / f"model_{i}" / "best.pt").exists()


def test_train_without_test_data_keeps_every_datum(monkeypatch, data_path, tmp_path):
    # 0.5 + 0.15 is not exactly 0.65 in floating point
    args = ["--disjoint-validation", "--split-sizes", "0.5", "0.15", "0"]
    (splits,) = train(monkeypatch, data_path, tmp_path, *args)

    assert sorted(splits["train"]) == list(range(100))


def test_train_agreement(monkeypatch, data_path, tmp_path, input_fit_sizes):
    df = pd.read_csv(data_path)
    unlabeled = df.iloc[:20].assign(lipo=float("nan"))
    pd.concat([df, unlabeled]).to_csv(tmp_path / "data.csv", index=False)

    args = ["--agreement-weight", "1.0", "--batch-size", "16"]
    (splits,) = train(monkeypatch, str(tmp_path / "data.csv"), tmp_path / "out", *args)

    assert set(input_fit_sizes) == {80}  # inputs are scaled with the training data only

    assert set(range(100, 120)) <= set(splits["train"])
    assert [len(splits[key]) for key in ("train", "val", "test")] == [100, 10, 10]
    assert sorted(splits["train"] + splits["val"] + splits["test"]) == list(range(120))
    for i in range(3):
        assert (tmp_path / "out" / f"model_{i}" / "best.pt").exists()


def test_train_continues_each_member_from_its_own_model(monkeypatch, data_path, tmp_path):
    train(monkeypatch, data_path, tmp_path / "a", "--disjoint-validation")
    scalers = []
    normalize_targets = EnsembleDataset.normalize_targets

    def spy(self, *args):
        result = normalize_targets(self, *args)
        scalers.extend(result)
        return result

    monkeypatch.setattr(EnsembleDataset, "normalize_targets", spy)
    args = ["--disjoint-validation", "--data-seed", "1", "--checkpoint", str(tmp_path / "a")]
    train(monkeypatch, data_path, tmp_path / "b", *args)

    for k, scaler in enumerate(scalers):  # each member keeps the target scaler of its own model
        model = MPNN.load_from_file(tmp_path / "a" / f"model_{k}" / "best.pt")
        np.testing.assert_allclose(
            scaler.mean_, model.predictor.output_transform.to_standard_scaler().mean_
        )
    assert len(scalers) == 3


def test_train_continues_from_models_without_target_scaling(monkeypatch, data_path, tmp_path):
    for k in range(3):
        (tmp_path / "a" / f"model_{k}").mkdir(parents=True)
        model = MPNN(BondMessagePassing(d_h=32), MeanAggregation(), RegressionFFN(input_dim=32))
        save_model(tmp_path / "a" / f"model_{k}" / "best.pt", model)

    train(
        monkeypatch,
        data_path,
        tmp_path / "b",
        "--disjoint-validation",
        "--checkpoint",
        str(tmp_path / "a"),
    )

    assert (tmp_path / "b" / "model_2" / "best.pt").exists()


def test_natural_key_orders_models_by_number():
    paths = [Path(f"model_{i}/best.pt") for i in (10, 2, 1)]
    assert sorted(paths, key=_natural_key) == [Path(f"model_{i}/best.pt") for i in (1, 2, 10)]


def test_hpopt_refuses_ensemble_options(monkeypatch, data_path, tmp_path):
    args = ["chemprop", "hpopt", "-i", data_path, "--epochs", "3", "--hpopt-save-dir"]
    args += [str(tmp_path), "--disjoint-validation"]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        with pytest.raises(ArgumentError, match="not supported in hpopt"):
            main()
