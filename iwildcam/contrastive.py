"""SupCon loss and its batch samplers (config key `supcon`), class-balanced weights (`cb_beta`).

    supcon:
      batches: camera        # or family
      positives: all         # camera batches only: also same-camera crops (default other_camera)
      weight: 0.5
      tau: 0.1

Loss = cross-entropy + weight * SupCon (Khosla et al. 2020) on a small projection of
`model.features()`. Each batch is built so that it holds useful positives and negatives:

* family: 64 random crops + 64 crops from 4 families with at least 2 of our species (up to
  4 species per family, 4 crops per species, from different cameras where possible);
* camera: 8 train cameras with at least 2 species; for up to 4 species of each camera, 2 crops
  from that camera and 2 of the same species from other cameras; random crops fill the rest.
  With `positives: other_camera` (the default, as the first B runs) a positive must come from
  another camera, and a crop of the same species from the same camera counts as a negative;
  with `positives: all` every crop of the same species is a positive.

`cb_beta`: class weights from the effective number of samples (Cui et al. 2019), as in the
teammates' code.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import load_taxonomy


def cb_weights(counts: np.ndarray, beta: float) -> np.ndarray:
    """Class weights (1 - beta) / (1 - beta^n), normalised to sum to the number of classes."""
    effective = 1.0 - np.power(beta, counts)
    effective = np.where(effective == 0, 1.0, effective)
    w = (1.0 - beta) / effective
    return w / w.sum() * len(counts)


def projection_head(d_feat: int) -> nn.Module:
    return nn.Sequential(nn.Linear(d_feat, 512), nn.ReLU(), nn.Linear(512, 128))


def supcon(z: torch.Tensor, y: torch.Tensor, tau: float = 0.1,
           cam: torch.Tensor | None = None) -> torch.Tensor:
    """SupCon over the batch; with `cam`, a positive must come from another camera."""
    z = F.normalize(z.float(), dim=1)
    sim = z @ z.T / tau
    eye = torch.eye(len(y), device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    if cam is not None:
        pos &= cam[:, None] != cam[None, :]
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    has = pos.any(1)
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


class FamilyBatches:
    """Index batches for `batches: family`: random crops + 64 grouped by family."""

    def __init__(self, y: np.ndarray, cams: np.ndarray, classes, batch_size: int, steps: int,
                 seed: int):
        tax = load_taxonomy()
        fam = np.array([tax["family"].get(c, c) for c in classes])
        self.fams = [np.flatnonzero(fam == f) for f in np.unique(fam) if (fam == f).sum() >= 2]
        self.crops = {k: {} for k in range(len(classes))}
        for i, (k, c) in enumerate(zip(y, cams)):
            self.crops[k].setdefault(c, []).append(i)
        self.n, self.bs, self.steps = len(y), batch_size, steps
        self.rng = random.Random(seed)            # keeps going across epochs

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        rng = self.rng
        for _ in range(self.steps):
            batch = []
            for f in rng.sample(self.fams, 4):
                for k in rng.sample(list(f), min(4, len(f))):
                    cams = list(self.crops[k])
                    if not cams:
                        continue
                    if len(cams) >= 4:
                        picks = rng.sample(cams, 4)
                    else:
                        picks = [rng.choice(cams) for _ in range(4)]
                    batch += [rng.choice(self.crops[k][c]) for c in picks]
            batch = batch[:64]
            yield [rng.randrange(self.n) for _ in range(self.bs - len(batch))] + batch


class CameraBatches:
    """Index batches for `batches: camera`: species of one camera and the same species elsewhere."""

    def __init__(self, y: np.ndarray, cams: np.ndarray, classes, batch_size: int, steps: int,
                 seed: int):
        self.crops = {}
        for i, (k, c) in enumerate(zip(y, cams)):
            self.crops.setdefault(c, {}).setdefault(k, []).append(i)
        self.cams = [c for c, s in self.crops.items() if len(s) >= 2]
        self.other = {}
        for c, s in self.crops.items():
            for k, ii in s.items():
                self.other.setdefault(k, []).append((c, ii))
        self.n, self.bs, self.steps = len(y), batch_size, steps
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        rng = self.rng
        for _ in range(self.steps):
            batch = []
            for c in rng.sample(self.cams, 8):
                for k in rng.sample(list(self.crops[c]), min(4, len(self.crops[c]))):
                    batch += [rng.choice(self.crops[c][k]) for _ in range(2)]
                    elsewhere = [ii for cc, ii in self.other[k] if cc != c]
                    if elsewhere:
                        batch += [rng.choice(rng.choice(elsewhere)) for _ in range(2)]
            batch = batch[:self.bs]
            yield batch + [rng.randrange(self.n) for _ in range(self.bs - len(batch))]


BATCHES = {"family": FamilyBatches, "camera": CameraBatches}
