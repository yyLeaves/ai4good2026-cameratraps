"""Test-time tricks that need no training, as the iWildCam 2021 winners apply them.

    uv run python -m iwildcam.posthoc --config configs/lpft_dinov2g_vitg14.yaml --alpha 0.5
    uv run python -m iwildcam.posthoc --config configs/<box model>.yaml --alpha a \
        --full-config configs/lpft_dinov2_vitl14.yaml --full-alpha 0.5

Replicates the prediction side of github.com/alcunha/iwildcam2021ufam (1st place iWildCam 2021,
following the 2020 winners):

* flip TTA (`classification/predict_bbox_n_full.py`, `use_flip_image`): the softmax outputs of
  the image and its mirror, weighted equally;
* sequence averaging (`classification/iwildcamlib.py`, `_get_average_prediction`): the mean
  softmax over all images of a camera sequence (`seq_id`), argmax, given to every image of the
  sequence; `_get_majority_vote_prediction` (voting) is scored too, their ablation baseline;
* box + full-image fusion (`predict_bbox_n_full.py`), with `--full-config`: `--config` is then
  the box model (a `crops:` config) and the fused probabilities are
  `w·(box + box flipped)/2 + (1-w)·(full + full flipped)/2`, w = 0.7 (`bbox_model_weight`),
  followed by sequence averaging.

Our additions:

* for box models, sequence averaging over the frames with a MegaDetector box only. Labels are
  per sequence, so a frame where the detector found nothing often shows no animal; its
  full-frame prediction is mostly wrong (accuracy ~0.26) yet confident, and drags the sequence
  mean. Sequences with no box at all keep the plain mean;
* burst averaging and voting: the same over `burst_id` instead of `seq_id`. A burst joins a
  camera's sequences less than 60 s apart (built from camera and time alone, no labels), so one
  visit cut into several 10-frame sequences gets one label, and a sequence without a box can
  borrow the boxes of its neighbours.

Nothing is tuned, so val is only reported. The model's class log-probabilities on val and test
(plain and mirrored) are saved to `results/posthoc/<run_name>-a<alpha>.npz`, and the test change
against the plain model gets a 95% CI from resampling test cameras.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .data import (ImageDataset, build_transform, class_texts, crop_task, image_dir_for,
                   load_fold, load_task)
from .models import build_model
from .train import AMP_DTYPE
from .train_utils import RESULTS, load_config, run_name

OUT = RESULTS / "posthoc"


def load_trained(cfg: dict, task, ckpt_dir: str, alpha: float = 1.0):
    """The checkpointed model of `cfg`, WiSE-FT interpolated with weight `alpha` if alpha < 1.

    theta_0 is the pretrained model with the head training started from: the linear-probe head
    for LP-FT runs (`init_head` in the checkpoint), the zero-shot head for CLIP-style runs.
    """
    kw = {k: v for k, v in cfg.get("model_kwargs", {}).items() if k != "drop_path_rate"}
    if kw.get("zeroshot_head"):
        kw["classnames"] = class_texts(task.classes, kw.pop("text_type", "common"))
    model = build_model(cfg["model"], task.n_classes, pretrained=True, **kw)
    ck = torch.load(Path(ckpt_dir) / f"{run_name(cfg)}.pt", map_location="cpu", weights_only=False)
    if alpha < 1:
        if "init_head" in ck:
            model.head.load_state_dict(ck["init_head"])
        theta0 = model.state_dict()
        model.load_state_dict({k: ((1 - alpha) * theta0[k].float() + alpha * v.float()).to(v.dtype)
                               if v.is_floating_point() else v for k, v in ck["model"].items()})
    else:
        model.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def log_probs(model, task, idx, size: int, flip: bool, batch_size: int = 128,
              num_workers: int = 8) -> np.ndarray:
    """Class log-probabilities `(len(idx), n_classes)`, of the mirrored images if `flip`."""
    loader = DataLoader(ImageDataset(task, idx, build_transform(size, False, model.mean, model.std)),
                        batch_size=batch_size, num_workers=num_workers)
    out = []
    for xb, _, _ in loader:
        xb = xb.cuda(non_blocking=True)
        if flip:
            xb = xb.flip(-1)
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            out.append(model(xb).float().log_softmax(1).cpu())
    return torch.cat(out).numpy()


def sequence_average(p: np.ndarray, seq: np.ndarray, only: np.ndarray | None = None) -> np.ndarray:
    """Argmax of the mean probabilities over each sequence, given to all its images.

    With `only` (a boolean mask), the mean is over the sequence's frames where `only` holds; a
    sequence with none of them keeps the mean over all its frames.
    """
    _, inv = np.unique(seq, return_inverse=True)
    sums = np.zeros((inv.max() + 1, p.shape[1]))
    np.add.at(sums, inv, p)
    if only is not None:
        part = np.zeros_like(sums)
        np.add.at(part, inv, p * only[:, None])
        sums = np.where((np.bincount(inv, weights=only, minlength=len(sums)) > 0)[:, None],
                        part, sums)
    return sums.argmax(1)[inv]


def sequence_vote(pred: np.ndarray, seq: np.ndarray) -> np.ndarray:
    """Most frequent prediction of each sequence, given to all its images."""
    _, inv = np.unique(seq, return_inverse=True)
    votes = np.zeros((inv.max() + 1, pred.max() + 1), dtype=int)
    np.add.at(votes, (inv, pred), 1)
    return votes.argmax(1)[inv]


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true))


def cached_log_probs(config: str, split: str | None, alpha: float, ckpt_dir: str,
                     seed: int | None = None, batch_size: int = 128):
    """`(cfg, task, fold, log_probs)` of a trained model on val and test, cached on disk."""
    cfg = load_config(config, {"split": split, "seed": seed})
    task = load_task(cfg.get("min_per_camera", 10), cfg.get("min_cameras", 5),
                     image_dir=cfg.get("image_dir") or image_dir_for(cfg["height"]),
                     require_files=True)
    if cfg.get("crops"):
        task = crop_task(task, cfg["split"], cfg["crops"])
    fold = load_fold(task, cfg["split"])
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"{run_name(cfg)}-a{alpha}.npz"
    if cache.exists():
        return cfg, task, fold, dict(np.load(cache))
    model = load_trained(cfg, task, ckpt_dir, alpha).cuda().eval()
    lp = {f"{s}{'_flip' if f else ''}": log_probs(model, task, fold[s], cfg.get("size", 448), f,
                                                  batch_size, cfg.get("num_workers", 8))
          for s in ("val", "test") for f in (False, True)}
    np.savez_compressed(cache, **lp)
    return cfg, task, fold, lp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", help="override the config's split")
    ap.add_argument("--seed", type=int, help="override the config's seed")
    ap.add_argument("--batch-size", type=int, default=128, help="inference batch size")
    ap.add_argument("--alpha", type=float, default=1.0, help="WiSE-FT weight of the fine-tuned model")
    ap.add_argument("--full-config", help="a full-image model to fuse with (--config the box model)")
    ap.add_argument("--full-alpha", type=float, default=1.0, help="WiSE-FT weight for --full-config")
    ap.add_argument("--weight", type=float, default=0.7,
                    help="weight of the box model in the fusion (their bbox_model_weight)")
    ap.add_argument("--ckpt-dir", default="../checkpoints")
    a = ap.parse_args()
    cfg, task, fold, lp = cached_log_probs(a.config, a.split, a.alpha, a.ckpt_dir, a.seed,
                                           a.batch_size)
    y = {s: task.y[fold[s]] for s in ("val", "test")}
    seq = {s: task.df["seq_id"].to_numpy()[fold[s]] for s in ("val", "test")}
    burst = {s: task.df["burst_id"].to_numpy()[fold[s]] for s in ("val", "test")}
    box = None                     # box models: which frames have a MegaDetector box
    if cfg.get("crops"):
        has_box = task.df["file_name"].str.startswith(Path(cfg["crops"]).name + "/").to_numpy()
        box = {s: has_box[fold[s]] for s in ("val", "test")}
    if a.full_config:
        _, ftask, ffold, flp = cached_log_probs(a.full_config, cfg["split"], a.full_alpha,
                                                a.ckpt_dir)
        for s in ("val", "test"):    # fusion is row by row: same images, same order
            assert (ftask.df["image_id"].to_numpy()[ffold[s]]
                    == task.df["image_id"].to_numpy()[fold[s]]).all()

    def variants(s):
        p, pf = np.exp(lp[s]), np.exp(lp[f"{s}_flip"])
        tta = (p + pf) / 2
        out = {"plain": p.argmax(1),
               "flip TTA": tta.argmax(1),
               "flip TTA + seq voting": sequence_vote(tta.argmax(1), seq[s]),
               "flip TTA + seq averaging": sequence_average(tta, seq[s]),
               "flip TTA + burst voting": sequence_vote(tta.argmax(1), burst[s]),
               "flip TTA + burst averaging": sequence_average(tta, burst[s])}
        if box:
            out["flip TTA + seq averaging over boxes"] = sequence_average(tta, seq[s], box[s])
            out["flip TTA + burst averaging over boxes"] = sequence_average(tta, burst[s], box[s])
        if a.full_config:
            # predict_bbox_n_full.py: w/2 box + w/2 box flipped + (1-w)/2 full + (1-w)/2 flipped
            full = (np.exp(flp[s]) + np.exp(flp[f"{s}_flip"])) / 2
            fused = a.weight * tta + (1 - a.weight) * full
            out["full model, flip TTA"] = full.argmax(1)
            out[f"fused {a.weight}/{1 - a.weight:.1f}, flip TTA"] = fused.argmax(1)
            out[f"fused + seq averaging"] = sequence_average(fused, seq[s])
            out[f"fused + seq averaging over boxes"] = sequence_average(fused, seq[s], box[s])
            out[f"fused + burst averaging"] = sequence_average(fused, burst[s])
            out[f"fused + burst averaging over boxes"] = sequence_average(fused, burst[s], box[s])
        return out

    cams = task.camera[fold["test"]]
    rng = np.random.default_rng(0)
    ucams = np.unique(cams)
    boot = [np.concatenate([np.flatnonzero(cams == c) for c in rng.choice(ucams, len(ucams))])
            for _ in range(1000)]
    val, test = variants("val"), variants("test")
    print(f"{run_name(cfg)}  alpha={a.alpha}  split={cfg['split']}"
          + (f"  fused with {a.full_config} alpha={a.full_alpha}" if a.full_config else ""))
    summary = []
    for name, pred in test.items():
        d = np.array([macro_f1(y["test"][b], pred[b]) - macro_f1(y["test"][b], test["plain"][b])
                      for b in boot])
        ci = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
        row = {"variant": name, "val": macro_f1(y["val"], val[name]),
               "test": macro_f1(y["test"], pred), "test_ci_vs_plain": ci}
        print(f"  {name:38s} val {row['val']:.3f}  test {row['test']:.3f}  "
              f"vs plain 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        summary.append(row)
    tag = f"-fused-{Path(a.full_config).stem}-a{a.full_alpha}-w{a.weight}" if a.full_config else ""
    (OUT / f"{run_name(cfg)}-a{a.alpha}{tag}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
