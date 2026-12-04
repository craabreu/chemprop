"""This tests the CLI functionality of training an ensemble with disjoint validation sets and with
agreement on unlabeled data.
"""

from argparse import ArgumentError
import json

import pandas as pd
import pytest

from chemprop.cli.main import main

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


@pytest.mark.parametrize(
    "args",
    [
        ["--disjoint-validation", "--ensemble-size", "1"],
        ["--disjoint-validation", "--splits-column", "split"],
        ["--disjoint-validation", "--task-type", "regression-mve"],
        ["--disjoint-validation", "--use-cuikmolmaker-featurization"],
        ["--agreement-weight", "-1.0"],
        ["--agreement-weight", "1.0"],
        ["--disjoint-validation", "--split-sizes", "0.9", "0", "0.1"],
    ],
    ids=[
        "one member",
        "splits column",
        "task type",
        "cuik-molmaker",
        "negative weight",
        "no unlabeled data",
        "no validation data",
    ],
)
def test_train_ensemble_refusals(monkeypatch, data_path, tmp_path, args):
    with pytest.raises(ArgumentError):
        train(monkeypatch, data_path, tmp_path, *args)


@pytest.mark.parametrize(
    "val, args",
    [
        ([list(range(80, 85)), list(range(85, 90))], []),
        (list(range(80, 90)), ["--disjoint-validation"]),
    ],
    ids=["one list per member without the option", "one list with the option"],
)
def test_splits_file_must_match_the_option(monkeypatch, data_path, tmp_path, val, args):
    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps([{"train": list(range(80)), "val": val, "test": list(range(90, 100))}])
    )

    with pytest.raises(ArgumentError):
        train(monkeypatch, data_path, tmp_path / "out", "--splits-file", str(splits_file), *args)


def test_train_disjoint_validation(monkeypatch, data_path, tmp_path):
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


def test_hpopt_refuses_ensemble_options(monkeypatch, data_path, tmp_path):
    args = ["chemprop", "hpopt", "-i", data_path, "--epochs", "3", "--hpopt-save-dir"]
    args += [str(tmp_path), "--ensemble-size", "3", "--disjoint-validation"]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        with pytest.raises(ArgumentError, match="not supported in hpopt"):
            main()
