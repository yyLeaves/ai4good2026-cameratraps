"""SupCon positives: with cameras, a crop of the same species from the same camera is no positive."""

from __future__ import annotations

import torch

from iwildcam.contrastive import supcon


def test_supcon_camera_rule_changes_positives():
    # crops 0 and 1: same species, same camera; crop 2: same species, other camera; crop 3: other species
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    y = torch.tensor([0, 0, 0, 1])
    cam = torch.tensor([5, 5, 7, 5])
    # crop 1 aligned with crop 0: a positive without cameras (lower loss), a negative with them
    assert supcon(z, y, 0.1) < supcon(z, y, 0.1, cam)
    # no camera information is the same as every crop on its own camera
    assert torch.isclose(supcon(z, y, 0.1), supcon(z, y, 0.1, torch.arange(4)))
