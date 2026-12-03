"""This tests the CLI functionality of training an ensemble with disjoint validation sets and with
agreement on unlabeled data.
"""

from argparse import ArgumentError
import json

import pandas as pd
import pytest

from chemprop.cli.main import main
from chemprop.data import build_dataloader

pytestmark = pytest.mark.CLI


@pytest.fixture
def data_path(data_dir):
    return str(data_dir / "regression" / "mol" / "mol.csv")


def train(monkeypatch, data_path, save_dir, *extra_args):
    args = ["chemprop", "train", "-i", data_path, "--epochs", "3", "--num-workers", "0"]
    args += ["--message-hidden-dim", "32", "--ffn-hidden-dim", "32"]
    args += ["--save-dir", str(save_dir), "--ensemble-size", "3", *extra_args]
    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    with open(save_dir / "splits.json") as f:
        return json.load(f)


def test_train_disjoint_validation(monkeypatch, data_path, tmp_path):
    batch_sizes = []

    def spy(dataset, batch_size, *args, **kwargs):
        batch_sizes.append(batch_size)
        return build_dataloader(dataset, batch_size, *args, **kwargs)

    monkeypatch.setattr("chemprop.cli.train.build_dataloader", spy)
    (splits,) = train(monkeypatch, data_path, tmp_path / "a", "--disjoint-validation")

    # each model trains on 80 of the 90 data, i.e., on 64 of the 72 data of a batch on average
    assert batch_sizes[:2] == [72, 64]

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


def test_train_agreement(monkeypatch, data_path, tmp_path):
    df = pd.read_csv(data_path)
    unlabeled = df.iloc[:20].assign(lipo=float("nan"))
    pd.concat([df, unlabeled]).to_csv(tmp_path / "data.csv", index=False)

    args = ["--agreement-weight", "1.0", "--batch-size", "16"]
    (splits,) = train(monkeypatch, str(tmp_path / "data.csv"), tmp_path / "out", *args)

    assert set(range(100, 120)) <= set(splits["train"])
    assert [len(splits[key]) for key in ("train", "val", "test")] == [100, 10, 10]
    assert sorted(splits["train"] + splits["val"] + splits["test"]) == list(range(120))
    for i in range(3):
        assert (tmp_path / "out" / f"model_{i}" / "best.pt").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--disjoint-validation", "--ensemble-size", "1"],
        ["--disjoint-validation", "--tracking-metric", "mse"],
        ["--disjoint-validation", "--class-balance"],
        ["--disjoint-validation", "--splits-column", "split"],
        ["--disjoint-validation", "--task-type", "regression-mve"],
        ["--disjoint-validation", "--checkpoint", "MODEL"],
        ["--agreement-weight", "1.0"],
        ["--agreement-weight", "-1.0"],
    ],
    ids=[
        "one member",
        "tracking metric",
        "class balance",
        "splits column",
        "task type",
        "fewer checkpoints than members",
        "no unlabeled data",
        "negative weight",
    ],
)
def test_train_ensemble_refusals(monkeypatch, data_dir, data_path, tmp_path, args):
    model_path = str(data_dir / "example_model_v2_regression_mol.pt")
    args = [model_path if arg == "MODEL" else arg for arg in args]

    with pytest.raises(ArgumentError):
        train(monkeypatch, data_path, tmp_path, *args)


def test_hpopt_refuses_ensemble_options(monkeypatch, data_path, tmp_path):
    args = ["chemprop", "hpopt", "-i", data_path, "--epochs", "3", "--hpopt-save-dir"]
    args += [str(tmp_path), "--ensemble-size", "3", "--disjoint-validation"]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        with pytest.raises(ArgumentError, match="not supported in hpopt"):
            main()
