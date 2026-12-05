"""SWAD: the loss valley averages the segments from the first stable minimum until the loss stays high."""

from __future__ import annotations

import torch
import torch.nn as nn

from iwildcam.swad import LossValley, ParameterAverage


def test_loss_valley_stops_and_averages_the_valley():
    model, valley, step = nn.Linear(2, 1), LossValley(3, 3, 0.3), 0
    losses = [1.0, 0.9, 0.8, 0.7, 0.72, 0.71, 1.2, 1.3, 1.4, 1.5]
    for loss in losses:
        segment = ParameterAverage()
        for _ in range(5):                      # 5 optimizer steps per checkpoint
            step += 1
            with torch.no_grad():
                model.weight.fill_(step)
            segment.update(model, step)
        valley.update(segment, loss)
        if valley.dead:
            break
    avg = valley.finalize()
    # converged at the 0.7 window (steps 16-30), dead after three losses above 1.3 x its mean
    assert valley.dead and (avg.start_step, avg.end_step, avg.n_averaged) == (16, 30, 15)
    assert torch.allclose(avg.parameters['weight'], torch.tensor([[23.0, 23.0]]))


def test_update_bn_recomputes_statistics_and_skips_models_without_bn():
    from iwildcam.swad import update_bn
    torch.manual_seed(0)
    batches = [(torch.randn(8, 3) * 2 + 5, torch.zeros(8)) for _ in range(4)]
    model = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(3))
        model[0].bias.zero_()
    assert update_bn(model, batches, 'cpu', n_steps=3) == 3
    x = torch.cat([b[0] for b in batches[:3]])
    assert torch.allclose(model[1].running_mean, x.mean(0), atol=1e-5)   # cumulative mean, not momentum
    assert model[1].momentum == 0.1
    assert update_bn(nn.Sequential(nn.Linear(3, 3), nn.LayerNorm(3)), batches, 'cpu') == 0
