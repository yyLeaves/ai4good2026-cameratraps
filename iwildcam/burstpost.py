"""Weighted burst averaging for box models; the weights are chosen on val.

    uv run python -m iwildcam.burstpost --config configs/lpft_crops_deepfaune_vitl14.yaml
    uv run python -m iwildcam.burstpost --config configs/lpft_crops_deepfaune_vitl14.yaml \
        configs/lpft_crops_dinov2g_vitg14.yaml --split random_burst

Starts from `posthoc`'s burst averaging over the frames with a MegaDetector box (flip TTA; a
burst without any box uses all its frames). Each method changes one thing:

* detection-confidence weighting: a boxed frame counts MegaDetector confidence^a;
* class-frequency correction: the burst mean is divided by the train class frequencies^tau;
* repeated-box downweighting: a boxed frame counts 1/n, where n is the number of boxed frames
  in its burst whose top box has IoU >= 0.9 with its own (MegaDetector sometimes boxes the
  same leaf or log in most frames of a burst);
* model-confidence weighting: a boxed frame counts the model's top probability^b.

With several `--config`s their probabilities are averaged first (an ensemble).

a, tau and b are chosen on the val part of the same split (macro F1 over frames). Test is
scored on all bursts and without the bursts that hold several species, each over frames
(every frame gets its burst's prediction) and over bursts (one prediction per burst against
its most frequent label).

Writes `scores.csv`, `chosen_on_val.json`, `predictions_per_frame.csv`,
`predictions_per_burst.csv` and `multi_species_bursts.csv` to `--out`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA
from .posthoc import cached_log_probs, macro_f1
from .train_utils import RESULTS

GRIDS = {"a": (1, 4, 16), "tau": (0.1, 0.2, 0.3, 0.5, 0.75, 1.0), "b": (1, 2, 4, 8)}
IOU = 0.9


def burst_mean(p: np.ndarray, inv: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean probabilities per burst (`inv` = burst index of each frame); a burst whose
    weights are all 0 keeps the plain mean over its frames."""
    n = inv.max() + 1
    num = np.zeros((n, p.shape[1]))
    np.add.at(num, inv, p * w[:, None])
    den = np.bincount(inv, weights=w, minlength=n)
    plain = np.zeros_like(num)
    np.add.at(plain, inv, p)
    return np.where(den[:, None] > 0, num / np.maximum(den, 1e-12)[:, None], plain)


def repeat_counts(xywh: np.ndarray, inv: np.ndarray, box: np.ndarray, t: float = IOU) -> np.ndarray:
    """For each boxed frame, the boxed frames of its burst whose top box (`xywh`) has IoU >= t with
    its own, itself included; 1 for frames without a box."""
    out = np.ones(len(inv))
    order = np.argsort(inv, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(inv[order]) != 0])
    for a, b in zip(starts, np.r_[starts[1:], len(order)]):
        k = order[a:b][box[order[a:b]] > 0]
        if len(k) < 2:
            continue
        X = xywh[k]
        x0 = np.maximum(X[:, None, 0], X[None, :, 0])
        y0 = np.maximum(X[:, None, 1], X[None, :, 1])
        x1 = np.minimum(X[:, None, 0] + X[:, None, 2], X[None, :, 0] + X[None, :, 2])
        y1 = np.minimum(X[:, None, 1] + X[:, None, 3], X[None, :, 1] + X[None, :, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        area = X[:, 2] * X[:, 3]
        out[k] = (inter / (area[:, None] + area[None, :] - inter) >= t).sum(1)
    return out


def methods(d: dict, prior: np.ndarray, a: float, tau: float, b: float) -> dict[str, np.ndarray]:
    """Burst probabilities of every method on one part (`d` from `load_part`)."""
    p, box, inv = d["p"], d["box"], d["inv"]
    return {"equal-weight burst averaging": burst_mean(p, inv, box),
            "detection-confidence weighting": burst_mean(p, inv, box * d["conf"] ** a),
            "class-frequency correction": burst_mean(p, inv, box) / prior ** tau,
            "repeated-box downweighting": burst_mean(p, inv, box / d["repeats"]),
            "model-confidence weighting": burst_mean(p, inv, box * p.max(1) ** b)}


def load_part(configs: list[str], split: str | None, part: str, ckpt_dir: str,
              seed: int | None = None, alpha: float = 1.0):
    """Mean flip-TTA probabilities of the configs on `part` ("val" or "test"), plus the box
    mask, burst index, MegaDetector confidence and repeat counts the methods need."""
    ps, ref = [], None
    for config in configs:
        cfg, task, fold, lp = cached_log_probs(config, split, alpha, ckpt_dir, seed)
        ids = task.df["image_id"].to_numpy()[fold[part]]
        assert ref is None or (ids == ref).all(), "configs must score the same images"
        ref = ids
        ps.append((np.exp(lp[part]) + np.exp(lp[f"{part}_flip"])) / 2)
    crops = Path(cfg["crops"])
    df = task.df.iloc[fold[part]].reset_index(drop=True)
    top = pd.read_csv(DATA / crops / "index.csv").query("rank == 0").set_index("image_id")
    box = df["file_name"].str.startswith(crops.name + "/").to_numpy().astype(float)
    _, inv = np.unique(df["burst_id"].to_numpy(), return_inverse=True)
    xywh = top.reindex(df["image_id"])[["x", "y", "w", "h"]].to_numpy(float)
    d = {"p": np.mean(ps, 0), "df": df, "y": df["y"].to_numpy(), "box": box, "inv": inv,
         "conf": df["image_id"].map(top["conf"]).fillna(0).to_numpy(),
         "repeats": repeat_counts(xywh, inv, box)}
    prior = np.bincount(task.y[fold["train"]], minlength=task.n_classes) / len(fold["train"])
    return d, prior, task, cfg["split"]


def choose_on_val(v: dict, prior: np.ndarray) -> dict[str, float]:
    """a, tau and b maximising val macro F1 counted over frames, each on its own method."""
    p, box, inv = v["p"], v["box"], v["inv"]

    def f1(q):
        return macro_f1(v["y"], q.argmax(1)[inv])

    return {"a": max(GRIDS["a"], key=lambda a: f1(burst_mean(p, inv, box * v["conf"] ** a))),
            "tau": max(GRIDS["tau"], key=lambda t: f1(burst_mean(p, inv, box) / prior ** t)),
            "b": max(GRIDS["b"], key=lambda b: f1(burst_mean(p, inv, box * p.max(1) ** b)))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", nargs="+", required=True,
                    help="box-model configs; several are averaged")
    ap.add_argument("--split", help="override the configs' split (random_burst = ID)")
    ap.add_argument("--seed", type=int, help="override the configs' seed")
    ap.add_argument("--alpha", type=float, default=1.0, help="WiSE-FT weight of the fine-tuned model")
    ap.add_argument("--out", type=Path, help="default results/burstpost/<config stems>-<split>")
    ap.add_argument("--ckpt-dir", default="../checkpoints")
    a = ap.parse_args()
    v, prior, _, split = load_part(a.config, a.split, "val", a.ckpt_dir, a.seed, a.alpha)
    t, _, task, _ = load_part(a.config, a.split, "test", a.ckpt_dir, a.seed, a.alpha)
    stems = "+".join(Path(c).stem for c in a.config)
    seed = f"-seed{a.seed}" if a.seed is not None else ""
    out = a.out or RESULTS / "burstpost" / f"{stems}-{split}{seed}"
    chosen = choose_on_val(v, prior)
    names = np.array(task.classes)
    y, inv, df = t["y"], t["inv"], t["df"]
    burst_label = pd.Series(y).groupby(inv).agg(lambda s: s.value_counts().index[0]).to_numpy()
    species = pd.Series(y).groupby(inv).agg(lambda s: sorted(set(s)))
    multi = species.map(len).to_numpy() > 1
    keep = ~multi[inv]
    burst_ids = pd.Series(df["burst_id"].to_numpy()).groupby(inv).first().to_numpy()
    pf = t["p"].argmax(1)
    frame = pd.DataFrame({"image_id": df["image_id"], "burst_id": df["burst_id"],
                          "true_species": names[y], "in_multi_species_burst": multi[inv],
                          "single frame": names[pf]})
    rows = [{"method": "single frame", "full_over_frames": macro_f1(y, pf),
             "filtered_over_frames": macro_f1(y[keep], pf[keep])}]
    bursts = []
    for name, q in methods(t, prior, **chosen).items():
        pb = q.argmax(1)
        pf = pb[inv]
        rows.append({"method": name, "full_over_frames": macro_f1(y, pf),
                     "filtered_over_frames": macro_f1(y[keep], pf[keep]),
                     "full_over_bursts": macro_f1(burst_label, pb),
                     "filtered_over_bursts": macro_f1(burst_label[~multi], pb[~multi])})
        frame[name] = names[pf]
        bursts.append(pd.DataFrame({"burst_id": burst_ids, "method": name,
                                    "predicted_species": names[pb],
                                    "true_species_most_frequent": names[burst_label],
                                    "multi_species": multi}))
    scores = pd.DataFrame(rows).round(5)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "scores.csv", index=False)
    (out / "chosen_on_val.json").write_text(json.dumps(chosen, indent=1))
    frame.to_csv(out / "predictions_per_frame.csv", index=False)
    pd.concat(bursts).to_csv(out / "predictions_per_burst.csv", index=False)
    pd.DataFrame({"burst_id": burst_ids[multi],
                  "species": [" | ".join(names[s]) for s in species[multi]],
                  "frames": np.bincount(inv)[multi]}).to_csv(out / "multi_species_bursts.csv",
                                                             index=False)
    print(f"{' + '.join(a.config)}  split={split}  chosen on val: "
          f"MegaDetector confidence^{chosen['a']}, tau {chosen['tau']}, "
          f"model confidence^{chosen['b']}")
    print(scores.to_string(index=False))
    print(f"test frames {len(y)}, kept {int(keep.sum())} | bursts {len(burst_label)}, "
          f"multi-species {int(multi.sum())}  -> {out}")


if __name__ == "__main__":
    main()
