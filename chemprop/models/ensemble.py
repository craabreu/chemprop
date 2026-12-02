from __future__ import annotations

from typing import Iterable

from lightning import pytorch as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from chemprop.data import BatchMolGraph, EnsembleTrainingBatch, TrainingBatch
from chemprop.models.model import MPNN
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
    share no parameters, so each one is trained as if it were alone.

    Optionally, the members are also trained to agree with each other on unlabeled data, i.e.,
    data whose targets are all missing. The :meth:`agreement` term for the unlabeled data in the
    batch, times a weight, is then added to the training loss.

    The validation loss of member ``i`` is logged as ``val_loss_i`` and the mean over the members
    as ``val_loss``. A member that gets no validation data in an epoch is left out of both. After
    training, each member is an ordinary :class:`MPNN` that can be saved with
    :func:`~chemprop.models.save_model`.

    Parameters
    ----------
    members : Iterable[MPNN]
        the members of the ensemble. They may differ in architecture, but must have the same type
        of predictor, one of :class:`~chemprop.nn.predictors.RegressionFFN`,
        :class:`~chemprop.nn.predictors.BinaryClassificationFFN` or
        :class:`~chemprop.nn.predictors.MulticlassClassificationFFN`, and the same number of tasks
        and classes. For regression, they must also share the scaling of their targets.
    agreement_weight : float, default=0.0
        the final weight of the agreement term in the training loss. If 0, unlabeled data do not
        contribute to the loss.
    agreement_warmup_epochs : int, default=5
        the number of epochs over which the weight of the agreement term rises linearly from 0
    warmup_epochs : int, default=2
        the number of epochs to use for the learning rate warmup
    init_lr : int, default=1e-4
        the initial learning rate
    max_lr : float, default=1e-3
        the maximum learning rate
    final_lr : float, default=1e-4
        the final learning rate

    Raises
    ------
    ValueError
        if the predictors of the members are of an unsupported type, are not all of the same type
        or do not all have the same number of tasks and classes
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
        self.agreement_weight = agreement_weight
        self.agreement_warmup_epochs = agreement_warmup_epochs
        self.warmup_epochs = warmup_epochs
        self.init_lr = init_lr
        self.max_lr = max_lr
        self.final_lr = final_lr

        predictors = [member.predictor for member in self.members]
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

    def forward(
        self, bmg: BatchMolGraph, V_d: Tensor | None = None, X_d: Tensor | None = None
    ) -> Tensor:
        """Generate the mean of the members' predictions for the input molecules/reactions"""
        return torch.stack([member(bmg, V_d, X_d) for member in self.members]).mean(0)

    def agreement(self, preds: Tensor) -> Tensor:
        r"""Calculate how much the members disagree in their predictions.

        This is the sum over the members of the mean distance between the member's prediction and
        the mean prediction of the ensemble, which is treated as a constant. The distance is the
        squared error for regression and the Kullback-Leibler divergence from the mean class
        probabilities to the member's for classification.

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

        l = 0.0
        for i, (member, preds_i) in enumerate(zip(self.members, preds)):
            mask_i = mask & (fold != i).unsqueeze(1)
            if mask_i.any():
                l = l + member.criterion(preds_i, targets, mask_i, weights, lt_mask, gt_mask)
                member.criterion.reset()

        unlabeled = ~mask.any(1)
        if self.agreement_weight > 0 and unlabeled.any():
            warmup_steps = self.agreement_warmup_epochs * self.trainer.num_training_batches
            warmup = min(1.0, self.global_step / warmup_steps) if warmup_steps > 0 else 1.0
            weight = self.agreement_weight * warmup
            l = l + weight * self.agreement(torch.stack(preds)[:, unlabeled])
            self.log("agreement_weight", weight, batch_size=len(bmg))

        if not isinstance(l, Tensor):  # nothing to train on: skip the batch
            return None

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
            if member.metrics[-1].num_samples > 0:
                losses.append(member.metrics[-1].compute())
                self.log(f"val_loss_{i}", losses[-1])
            member.metrics[-1].reset()

        if losses:
            self.log("val_loss", torch.stack(losses).mean(), prog_bar=True)

    def predict_step(self, batch: TrainingBatch, batch_idx: int, dataloader_idx: int = 0) -> Tensor:
        bmg, V_d, X_d, *_ = batch

        return self(bmg, V_d, X_d)

    configure_optimizers = MPNN.configure_optimizers
