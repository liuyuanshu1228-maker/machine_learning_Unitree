"""Supervised training with exact, time-budgeted resumption.

The execution environment kills processes after a few minutes, so training runs in
chunks: ``train_chunk`` trains until ``max_seconds`` elapse, saves a checkpoint (possibly
mid-epoch) and returns. Calling it again continues where it stopped. Shuffling and
augmentation randomness are derived from (seed, epoch, batch), so a resumed run follows
the same sample order and augmentations as an uninterrupted one.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.transforms import augment, to_tensor


@torch.no_grad()
def predict_logits(model: nn.Module, x_u8: np.ndarray, mean, std, batch_size: int = 500) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x_u8), batch_size):
        out.append(model(to_tensor(x_u8[i:i + batch_size], mean, std)).numpy())
    return np.concatenate(out) if out else np.zeros((0, 10), dtype=np.float32)


def _make_optimizer(model: nn.Module, tcfg: dict, total_steps: int):
    opt = torch.optim.SGD(model.parameters(), lr=tcfg["lr_max"], momentum=tcfg["momentum"],
                          nesterov=tcfg["nesterov"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg["lr_max"], total_steps=total_steps,
                                                pct_start=0.25, anneal_strategy="cos")
    return opt, sched


def train_chunk(model: nn.Module, data: dict, tcfg: dict, epochs: int, seed: int,
                ckpt_path: str | Path, max_seconds: float = 150.0) -> dict:
    """Train for up to ``max_seconds``. Returns ``{"status": "paused"|"done", ...}``.

    ``data`` holds ``x_train, y_train, x_val, y_val`` (uint8 NHWC / int64) and ``mean, std``.
    """
    t0 = time.time()
    ckpt_path = Path(ckpt_path)
    bs = tcfg["batch_size"]
    n = len(data["y_train"])
    steps_per_epoch = math.ceil(n / bs)
    opt, sched = _make_optimizer(model, tcfg, epochs * steps_per_epoch)
    state = {"epoch": 0, "batch": 0, "history": [], "best_val_acc": -1.0, "best_state": None,
             "run_loss": 0.0, "run_correct": 0, "run_seen": 0, "wall_seconds": 0.0}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
    if state["epoch"] >= epochs:
        return {"status": "done", **state}

    xtr = to_tensor(data["x_train"], data["mean"], data["std"])
    ytr = torch.as_tensor(data["y_train"])

    def save():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "state": state}, tmp)
        tmp.replace(ckpt_path)

    while state["epoch"] < epochs:
        ep = state["epoch"]
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100_003 + ep))
        model.train()
        for b in range(state["batch"], steps_per_epoch):
            idx = perm[b * bs:(b + 1) * bs]
            g = torch.Generator().manual_seed(seed * 1_000_003 + ep * 10_007 + b)
            xb, yb = augment(xtr[idx], g), ytr[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            sched.step()
            state["run_loss"] += float(loss.detach()) * len(yb)
            state["run_correct"] += int((logits.argmax(1) == yb).sum())
            state["run_seen"] += len(yb)
            state["batch"] = b + 1
            if time.time() - t0 > max_seconds and b + 1 < steps_per_epoch:
                state["wall_seconds"] += time.time() - t0
                save()
                return {"status": "paused", **state}
        # end of epoch: validation
        vlog = predict_logits(model, data["x_val"], data["mean"], data["std"])
        vy = data["y_val"]
        vloss = float(F.cross_entropy(torch.from_numpy(vlog), torch.as_tensor(vy)))
        vacc = float((vlog.argmax(1) == vy).mean())
        state["history"].append({
            "epoch": ep + 1,
            "train_loss": state["run_loss"] / state["run_seen"],
            "train_acc": state["run_correct"] / state["run_seen"],
            "val_loss": vloss, "val_acc": vacc,
            "lr_end": float(sched.get_last_lr()[0]),
        })
        if vacc > state["best_val_acc"]:
            state["best_val_acc"] = vacc
            state["best_state"] = copy.deepcopy(model.state_dict())
            state["best_epoch"] = ep + 1
        state.update(epoch=ep + 1, batch=0, run_loss=0.0, run_correct=0, run_seen=0)
        elapsed = time.time() - t0
        if state["epoch"] < epochs and elapsed > max_seconds:
            state["wall_seconds"] += elapsed
            save()
            return {"status": "paused", **state}
    state["wall_seconds"] += time.time() - t0
    save()
    return {"status": "done", **state}


def export_best(ckpt_path: str | Path, model: nn.Module, out_path: str | Path, history_path: str | Path) -> dict:
    """Load the best-validation weights into ``model`` and save weights + history."""
    ck = torch.load(ckpt_path, weights_only=False)
    st = ck["state"]
    model.load_state_dict(st["best_state"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    meta = {"best_epoch": st.get("best_epoch"), "best_val_acc": st["best_val_acc"],
            "train_wall_seconds": st["wall_seconds"], "history": st["history"]}
    Path(history_path).write_text(json.dumps(meta, indent=2))
    return meta
