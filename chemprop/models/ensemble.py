from __future__ import annotations

import io
from os import PathLike
from pathlib import Path
from typing import Iterable

from lightning import pytorch as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from chemprop.data import BatchMolGraph, EnsembleTrainingBatch, TrainingBatch
from chemprop.models.model import MPNN
from chemprop.models.utils import save_model
from chemprop.nn.predictors import (
    BinaryClassificationFFN,
    MulticlassClassificationFFN,
    RegressionFFN,
)

_SUPPORTED_PREDICTORS = (RegressionFFN, BinaryClassificationFFN, MulticlassClassificationFFN)


class EnsembleMPNN(pl.LightningModule):
    r"""An :class:`EnsembleMPNN` trains the members of an ensemble of :class:`MPNN`\s together on
    the same batches and predicts the mean of their predictions.

    The batches come from an :class:`~chemprop.data.EnsembleDataset`, which gives each datum a fold
    index. Member ``i`` trains on the data whose fold is not ``i`` and validates on the data whose
    fold is ``i`` or ``-1``, so the members can have disjoint validation sets. The training loss is
    the sum of the members' losses, each calculated on the member's own training data. The members
    share no parameters, so each one is trained as if it were alone. The exceptions are batch
    normalization, whose statistics a member calculates on all data in a batch, including the
    inputs (but not the targets) of the data that it validates on, and gradient clipping by norm,
    which the trainer applies to the gradients of all members together.

    Optionally, the members are also trained to agree with each other on unlabeled data, i.e.,
    data whose targets are all missing. The :meth:`agreement_loss` of the unlabeled data in the
    batch, times a weight, is then added to the training loss. A
    :class:`~chemprop.data.LabeledUnlabeledBatchSampler` puts both labeled and unlabeled data in
    every batch.

    The validation loss of member ``i`` is logged as ``val_loss_i`` and the mean over the members
    as ``val_loss``. A member that gets no validation data in an epoch is left out of both. There
    is no test step: to evaluate the ensemble on test data, get its predictions with
    ``trainer.predict`` and a dataloader of the plain dataset, not of an
    :class:`~chemprop.data.EnsembleDataset`.

    After training, the members hold the weights of the last epoch. Use
    :meth:`load_from_checkpoint` to get the ensemble back as it was at a checkpoint, e.g., that of
    the epoch with the lowest ``val_loss``. Each member is an ordinary :class:`MPNN`, and
    :meth:`save_members` saves them as the models of an ensemble.

    Parameters
    ----------
    members : Iterable[MPNN]
        the members of the ensemble. They may differ in architecture, but must have the same type
        of predictor, one of :class:`~chemprop.nn.predictors.RegressionFFN`,
        :class:`~chemprop.nn.predictors.BinaryClassificationFFN` or
        :class:`~chemprop.nn.predictors.MulticlassClassificationFFN`, and the same number of tasks
        and classes and the same output transform, i.e., the same scaling of the targets. The
        learning rate settings of the members are not used, only those of the ensemble.
    agreement_weight : float, default=0.0
        the final weight of the agreement loss in the training loss. If 0, unlabeled data do not
        contribute to the loss.
    agreement_warmup_epochs : int, default=5
        the number of epochs over which the weight of the agreement loss rises linearly from 0
    warmup_epochs : int, default=2
        the number of epochs to use for the learning rate warmup
    init_lr : float, default=1e-4
        the initial learning rate
    max_lr : float, default=1e-3
        the maximum learning rate
    final_lr : float, default=1e-4
        the final learning rate

    Raises
    ------
    ValueError
        if there are no members or if their predictors are of an unsupported type, are not all of
        the same type or do not all have the same number of tasks and classes and the same output
        transform

    Examples
    --------
    Train three members with disjoint validation sets and with agreement on the unlabeled data of
    a dataset, then save the members as they were at the epoch with the lowest ``val_loss``:

    .. code-block:: python

        train, val = EnsembleDataset.split(dataset, n_members=3)
        scaler = train.dataset.normalize_targets()
        val.dataset.normalize_targets(scaler)
        members = ...  # three MPNNs with `UnscaleTransform.from_standard_scaler(scaler)`

        unlabeled = np.isnan(train.dataset.Y).all(1)
        # larger batches, so that each member trains on 32 labeled data per batch on average
        sampler = LabeledUnlabeledBatchSampler(unlabeled, train.shared_batch_size(32), 32)
        train_loader = build_dataloader(train, batch_sampler=sampler)
        val_loader = build_dataloader(val, shuffle=False)

        checkpointing = ModelCheckpoint(monitor="val_loss")
        trainer = pl.Trainer(callbacks=[checkpointing])
        trainer.fit(EnsembleMPNN(members, agreement_weight=0.1), train_loader, val_loader)

        ensemble = EnsembleMPNN.load_from_checkpoint(checkpointing.best_model_path)
        ensemble.save_members("ensemble")
    """

    def __init__(
        self,
        members: Iterable[MPNN],
        agreement_weight: float = 0.0,
        agreement_warmup_epochs: int = 5,
        warmup_epochs: int = 2,
        init_lr: float = 1e-4,
        max_lr: float = 1e-3,
        final_lr: float = 1e-4,
    ):
        super().__init__()

        self.members = nn.ModuleList(members)
        if len(self.members) == 0:
            raise ValueError("arg 'members' must not be empty!")
        self.save_hyperparameters(ignore=["members"])
        self.hparams["members"] = [member.hparams for member in self.members]
        self.agreement_weight = agreement_weight
        self.agreement_warmup_epochs = agreement_warmup_epochs
        self.warmup_epochs = warmup_epochs
        self.init_lr = init_lr
        self.max_lr = max_lr
        self.final_lr = final_lr

        predictors = [member.predictor for member in self.members]
        # the exact type, because subclasses such as `MveFFN` predict more than a value per task
        if type(predictors[0]) not in _SUPPORTED_PREDICTORS:
            raise ValueError(
                f"Unsupported predictor! got: {type(predictors[0]).__name__}. "
                f"expected one of: {[cls.__name__ for cls in _SUPPORTED_PREDICTORS]}"
            )
        if any(type(predictor) is not type(predictors[0]) for predictor in predictors):
            raise ValueError("All members must have the same type of predictor!")
        if any(predictor.n_tasks != predictors[0].n_tasks for predictor in predictors):
            raise ValueError("All members must have the same number of tasks!")
        if len({getattr(predictor, "n_classes", None) for predictor in predictors}) > 1:
            raise ValueError("All members must have the same number of classes!")
        transforms = [predictor.output_transform.state_dict() for predictor in predictors]
        if any(
            t.keys() != transforms[0].keys()
            or any(not torch.equal(t[key], transforms[0][key]) for key in t)
            for t in transforms[1:]
        ):
            raise ValueError("All members must have the same output transform!")

    def forward(
        self, bmg: BatchMolGraph, V_d: Tensor | None = None, X_d: Tensor | None = None
    ) -> Tensor:
        """Generate the mean of the members' predictions for the input molecules/reactions"""
        return torch.stack([member(bmg, V_d, X_d) for member in self.members]).mean(0)

    def agreement_loss(self, preds: Tensor) -> Tensor:
        r"""Calculate how much the members disagree in their predictions.

        This is the sum over the members of the mean distance between the member's prediction and
        the mean prediction of the ensemble, which is treated as a constant. For regression, the
        distance is the squared error :math:`(\hat{y}_i - \bar{y})^2`, where :math:`\hat{y}_i` is
        the prediction of member :math:`i` and :math:`\bar{y}` is the mean over the members. For
        classification, it is the Kullback-Leibler divergence

        .. math::
            D_\mathrm{KL}(\bar{p} \,\|\, p_i) = \sum_c \bar{p}_c \log \frac{\bar{p}_c}{p_{i,c}},

        where :math:`p_{i,c}` is the probability that member :math:`i` gives to class :math:`c`
        and :math:`\bar{p}_c` is its mean over the members.

        Parameters
        ----------
        preds : Tensor
            a tensor of shape ``m x b x t`` (regression and binary classification) or
            ``m x b x t x c`` (multiclass classification) containing the output of each member's
            :meth:`~chemprop.nn.predictors.Predictor.train_step`, where ``m`` is the number of
            members, ``b`` is the batch size, ``t`` is the number of tasks and ``c`` is the number
            of classes.

        Returns
        -------
        Tensor
            a scalar containing the disagreement
        """
        match self.members[0].predictor:
            case RegressionFFN():
                distances = (preds - preds.mean(0).detach()).square()
            case BinaryClassificationFFN():
                log_probs = F.logsigmoid(torch.stack([preds, -preds], dim=-1))
                distances = self._kl_div_from_mean(log_probs)
            case MulticlassClassificationFFN():
                distances = self._kl_div_from_mean(preds.log_softmax(-1))

        return distances.sum(0).mean()

    @staticmethod
    def _kl_div_from_mean(log_probs: Tensor) -> Tensor:
        mean_probs = log_probs.exp().mean(0).detach().expand_as(log_probs)

        return F.kl_div(log_probs, mean_probs, reduction="none").sum(-1)

    def training_step(self, batch: EnsembleTrainingBatch, batch_idx):
        (bmg, V_d, X_d, targets, weights, lt_mask, gt_mask), fold = batch

        mask = targets.isfinite()
        targets = targets.nan_to_num(nan=0.0)

        preds = [
            member.predictor.train_step(member.fingerprint(bmg, V_d, X_d))
            for member in self.members
        ]

        losses = []
        for i, (member, preds_i) in enumerate(zip(self.members, preds)):
            mask_i = mask & (fold != i).unsqueeze(1)
            if mask_i.any():
                losses.append(member.criterion(preds_i, targets, mask_i, weights, lt_mask, gt_mask))
                # an `MPNN` logs its criterion, which resets it, but here only the sum is logged
                member.criterion.reset()

        unlabeled = ~mask.any(1)
        if self.agreement_weight > 0 and unlabeled.any():
            warmup_steps = self.agreement_warmup_epochs * self.trainer.num_training_batches
            warmup = min(1.0, self.global_step / warmup_steps) if warmup_steps > 0 else 1.0
            weight = self.agreement_weight * warmup
            losses.append(weight * self.agreement_loss(torch.stack(preds)[:, unlabeled]))
            self.log("agreement_weight", weight, batch_size=len(bmg))

        if not losses:  # nothing to train on: skip the batch
            return None

        l = sum(losses)
        self.log("train_loss", l, batch_size=len(bmg), prog_bar=True, on_epoch=True)

        return l

    def on_validation_model_eval(self) -> None:
        self.eval()
        for member in self.members:
            member.on_validation_model_eval()

    def validation_step(self, batch: EnsembleTrainingBatch, batch_idx: int = 0):
        (bmg, V_d, X_d, targets, weights, lt_mask, gt_mask), fold = batch

        mask = targets.isfinite()
        targets = targets.nan_to_num(nan=0.0)

        for i, member in enumerate(self.members):
            mask_i = mask & ((fold == i) | (fold == -1)).unsqueeze(1)
            if mask_i.any():
                preds = member.predictor.train_step(member.fingerprint(bmg, V_d, X_d))
                member.metrics[-1].update(preds, targets, mask_i, weights, lt_mask, gt_mask)

    def on_validation_epoch_end(self) -> None:
        losses = []
        for i, member in enumerate(self.members):
            if member.metrics[-1].update_called:
                losses.append(member.metrics[-1].compute())
                self.log(f"val_loss_{i}", losses[-1])
            member.metrics[-1].reset()

        if losses:
            self.log("val_loss", torch.stack(losses).mean(), prog_bar=True)

    def predict_step(self, batch: TrainingBatch, batch_idx: int, dataloader_idx: int = 0) -> Tensor:
        bmg, V_d, X_d, *_ = batch

        return self(bmg, V_d, X_d)

    # the optimizer and learning rate schedule of an `MPNN`, over the parameters of all members
    configure_optimizers = MPNN.configure_optimizers

    def save_members(self, output_dir: PathLike, output_columns: list[str] | None = None) -> None:
        """Save each member as an ordinary model, in the layout of an ensemble of separately
        trained models.

        Member ``i`` is saved with :func:`~chemprop.models.save_model` to
        ``output_dir/model_i/best.pt``, as ``chemprop train`` does, so ``chemprop predict`` with
        ``--model-paths output_dir`` gives the predictions of the ensemble. The members are saved
        with their current weights, so load the checkpoint of the best epoch first.

        Parameters
        ----------
        output_dir : PathLike
            the directory to save the members in
        output_columns : list[str] | None, default=None
            the names of the targets
        """
        for i, member in enumerate(self.members):
            path = Path(output_dir) / f"model_{i}" / "best.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_model(path, member, output_columns)

    @classmethod
    def load_from_checkpoint(
        cls, checkpoint_path, map_location=None, *, strict: bool = True, **kwargs
    ) -> EnsembleMPNN:
        """Load an ensemble from a checkpoint written during training.

        Parameters
        ----------
        checkpoint_path : PathLike
            the path of the checkpoint
        map_location : optional
            where to load the tensors, as in :func:`torch.load`
        strict : bool, default=True
            whether the checkpoint must hold exactly the parameters of each member
        **kwargs
            hyperparameters of the ensemble to use instead of those in the checkpoint
        """
        d = torch.load(checkpoint_path, map_location, weights_only=False)
        hparams = d["hyper_parameters"]

        members = []
        for i, member_hparams in enumerate(hparams.pop("members")):
            prefix = f"members.{i}."
            state_dict = {
                key.removeprefix(prefix): value
                for key, value in d["state_dict"].items()
                if key.startswith(prefix)
            }
            # `MPNN.load_from_file` builds a model from a file, so write the member's to memory
            buffer = io.BytesIO()
            torch.save({"hyper_parameters": member_hparams, "state_dict": state_dict}, buffer)
            buffer.seek(0)
            members.append(MPNN.load_from_file(buffer, map_location, strict))

        return cls(members, **hparams | kwargs)
