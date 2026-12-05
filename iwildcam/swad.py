"""Dense, overfit-aware parameter averaging for SWAD.

The training loop samples parameters after every optimizer step.  At each validation
checkpoint those samples become one :class:`ParameterAverage` segment.  ``LossValley``
then joins the segments between the first stable validation-loss minimum and the point
where validation loss has remained above its tolerance for long enough.

This follows the LossValley selection rule from Cha et al., *SWAD: Domain
Generalization by Seeking Flat Minima* (NeurIPS 2021), while keeping the machinery
independent of the model architecture and training loop.

From wisenn/modelA/repo/iwildcam/swad.py (William); ``update_bn`` added for models with
BatchNorm, as ``update_bn`` in the SWAD code (khanrc/swad).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
import torch.nn as nn


class ParameterAverage:
    """An equal-weight running average of a model's trainable parameters."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device      # "cpu": keep the average off the GPU (Model A, memory)
        self.parameters: dict[str, torch.Tensor] = {}
        self.n_averaged = 0
        self.start_step: int | None = None
        self.end_step: int | None = None

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        """Add the parameters at one optimizer step to this average."""
        if not self.parameters:
            self.parameters = {
                name: value.detach().to(self.device or value.device, dtype=torch.float32,
                                        copy=True)
                for name, value in model.named_parameters()
            }
            self.start_step = step
        else:
            weight = 1.0 / (self.n_averaged + 1)
            for name, value in model.named_parameters():
                self.parameters[name].lerp_(value.detach().to(self.parameters[name].device),
                                            weight)
        self.n_averaged += 1
        self.end_step = step

    @torch.no_grad()
    def merge(self, other: "ParameterAverage") -> None:
        """Merge another average, weighting it by its number of sampled steps."""
        if other.n_averaged == 0:
            return
        if self.n_averaged == 0:
            self.parameters = {
                name: value.detach().clone()
                for name, value in other.parameters.items()
            }
            self.n_averaged = other.n_averaged
            self.start_step = other.start_step
            self.end_step = other.end_step
            return

        total = self.n_averaged + other.n_averaged
        weight = other.n_averaged / total
        for name, value in other.parameters.items():
            target = self.parameters[name]
            target.lerp_(value.to(target.device), weight)
        self.n_averaged = total
        self.end_step = other.end_step

    def cpu(self) -> "ParameterAverage":
        """Move the stored parameters to CPU and return ``self``."""
        self.parameters = {name: value.cpu() for name, value in self.parameters.items()}
        return self

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Load the averaged parameters into ``model``, leaving buffers untouched."""
        if self.n_averaged == 0:
            raise RuntimeError("cannot load an empty parameter average")
        for name, target in model.named_parameters():
            target.copy_(self.parameters[name].to(target.device))


@dataclass
class _Segment:
    average: ParameterAverage
    val_loss: float


class LossValley:
    """Select and average the dense SWAD validation-loss valley.

    Convergence is detected when the oldest loss in a window of ``n_converge``
    checkpoints is its minimum.  The valley ends once ``n_tolerance`` consecutive
    losses exceed the convergence-window mean by ``tolerance_ratio``.
    """

    def __init__(self, n_converge: int = 3, n_tolerance: int = 6,
                 tolerance_ratio: float = 0.3) -> None:
        if n_converge < 1 or n_tolerance < 1:
            raise ValueError("SWAD window sizes must be positive")
        if tolerance_ratio < 0:
            raise ValueError("SWAD tolerance_ratio must be non-negative")
        self.n_converge = n_converge
        self.n_tolerance = n_tolerance
        self.tolerance_ratio = tolerance_ratio
        self._recent: deque[_Segment] = deque(maxlen=n_converge)
        self._pending: deque[_Segment] = deque()
        self.average = ParameterAverage()
        self.converged = False
        self.dead = False
        self.threshold: float | None = None

    def update(self, segment: ParameterAverage, val_loss: float) -> None:
        """Observe a densely averaged segment and its validation loss."""
        if segment.n_averaged == 0 or self.dead:
            return
        item = _Segment(segment.cpu(), float(val_loss))

        if not self.converged:
            self._recent.append(item)
            if len(self._recent) < self.n_converge:
                return
            losses = [candidate.val_loss for candidate in self._recent]
            if losses[0] != min(losses):
                return
            self.converged = True
            self.threshold = (sum(losses) / len(losses)) * (1 + self.tolerance_ratio)
            self._pending.extend(self._recent)
            self._recent.clear()
        else:
            self._pending.append(item)

        self._flush_resolved()

    def _flush_resolved(self) -> None:
        """Commit segments once enough future losses determine they are in the valley."""
        assert self.threshold is not None
        if (len(self._pending) >= self.n_tolerance
                and all(item.val_loss > self.threshold
                        for item in list(self._pending)[-self.n_tolerance:])):
            keep = len(self._pending) - self.n_tolerance
            for _ in range(keep):
                self.average.merge(self._pending.popleft().average)
            self._pending.clear()
            self.dead = True
            return

        while len(self._pending) > self.n_tolerance:
            self.average.merge(self._pending.popleft().average)

    def finalize(self) -> ParameterAverage:
        """Return the chosen average, including an unfinished non-overfit tail.

        If the short run never contains a detectable valley, the last segment is used
        as a safe fallback, matching the reference implementation's behavior.
        """
        if not self.converged:
            if not self._recent:
                raise RuntimeError("SWAD received no parameter segments")
            fallback = self._recent[-1].average
            self.average.merge(fallback)
            self._recent.clear()
            return self.average

        if not self.dead:
            while self._pending:
                self.average.merge(self._pending.popleft().average)
        return self.average

    def summary(self) -> dict:
        """Return JSON-serializable details of the selected averaging interval."""
        return {
            "start_step": self.average.start_step,
            "end_step": self.average.end_step,
            "n_averaged": self.average.n_averaged,
            "threshold": self.threshold,
            "converged": self.converged,
            "stopped_for_overfit": self.dead,
        }


@torch.no_grad()
def update_bn(model: nn.Module, loader, device, n_steps: int = 500, amp: bool = False,
              amp_dtype: torch.dtype = torch.bfloat16) -> int:
    """Re-estimate BatchNorm running statistics for the averaged weights.

    The averaged parameters never produced the stored running statistics, so they are
    reset and recomputed as a cumulative mean over ``n_steps`` training batches.  A model
    without BatchNorm (a ViT), or whose BatchNorm stays in eval mode under ``model.train()``
    (``freeze_bn``), is left unchanged.  Returns the number of batches used.
    """
    model.train()
    bns = [m for m in model.modules()
           if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training]
    if not bns:
        return 0
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                   # cumulative mean over all batches seen
    steps = 0
    for xb, *_ in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
            model(xb.to(device, non_blocking=True))
        steps += 1
        if steps >= n_steps:
            break
    for m, momentum in zip(bns, momenta):
        m.momentum = momentum
    return steps
