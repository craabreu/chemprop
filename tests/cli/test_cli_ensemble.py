"""This tests the CLI functionality of training an ensemble with disjoint validation sets and with
agreement on unlabeled data.
"""

from argparse import ArgumentError
import json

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
    ],
    ids=["one member", "splits column", "task type", "cuik-molmaker", "negative weight"],
)
def test_train_ensemble_refusals(monkeypatch, data_path, tmp_path, args):
    with pytest.raises(ArgumentError):
        train(monkeypatch, data_path, tmp_path, *args)


def test_hpopt_refuses_ensemble_options(monkeypatch, data_path, tmp_path):
    args = ["chemprop", "hpopt", "-i", data_path, "--epochs", "3", "--hpopt-save-dir"]
    args += [str(tmp_path), "--ensemble-size", "3", "--disjoint-validation"]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        with pytest.raises(ArgumentError, match="not supported in hpopt"):
            main()
