"""Evaluate all six translations. Single device or torchrun, same images and noise."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .data import Packed, check_ready, require, tensors, write
from .infer import AXES, Codec, noise, pixels, restore
from .metrics import RGB, angle, depth, unit
from .model import transfer


def references(root, part):
    if part == "nyu":
        with np.load(root / "nyu.npz") as f:
            ny = {k: f[k] for k in f.files}

        def load(ix, device):
            r = (
                torch.as_tensor(ny["R"][ix], device=device).permute(0, 3, 1, 2).float()
                / 127.5
                - 1
            )
            d = torch.as_tensor(ny["D"][ix], device=device)
            n = torch.as_tensor(ny["N"][ix], device=device)
            lo, hi = torch.quantile(d.flatten(1), d.new_tensor([0.01, 0.99]), dim=1)[
                :, :, None, None
            ]
            rel = 1 - ((d - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
            refs = dict(R=r, D=(rel * 2 - 1)[:, None].expand(-1, 3, -1, -1), N=n)
            src = {
                k: F.interpolate(v, (384, 384), mode="bilinear", align_corners=False)
                for k, v in refs.items()
            }
            return src, refs, d, torch.as_tensor(ny["mask"][ix], device=device)

        return ny["ids"].tolist(), load
    ds = Packed(root, part)
    with (root / (part + ".tsv")).open() as f:
        ids = [line.split("\t")[0] for line in list(f)[1:]]

    def load(ix, device):
        def block(size):
            return dict(
                zip(AXES, tensors([ds.at(i, size) for i in ix], size, device).unbind(1))
            )

        ref = block(224)
        d = (ref["D"][:, 0] + 1) / 2
        return block(384), ref, d, torch.ones_like(d, dtype=torch.bool)

    return ids, load


def summarize(rows, out):
    keys = sorted({k for r in rows for k in r})
    with (out / "per_image.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    ret = {}
    for task in sorted({r["task"] for r in rows}):
        subset = [r for r in rows if r["task"] == task]
        ret[task] = {
            k: float(np.mean([r[k] for r in subset]))
            for k in subset[0]
            if k not in ("id", "index", "task")
        }
    return ret


@torch.no_grad()
def evaluate(
    model, codec, metric, cfg, root, output, part, step, steps, n, batch=4, visuals=12
):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    device = codec.mu.device
    opt = cfg["evaluation"]
    ids, load = references(root, part)
    n = n or len(ids)
    require(0 < n <= len(ids), "Bad evaluation count")
    out = output / f"{part}_{step}_{steps}"
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    start = time.monotonic()
    rows = []
    for off in range(0, n, world * batch):
        # Pad last distributed call to ensure all FSDP ranks execute the same collectives.
        indices = list(range(off + rank * batch, off + (rank + 1) * batch))
        ix = [j % n for j in indices]
        src, refs, d, mask = load(ix, device)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            zs = {k: codec.enc(v, k) for k, v in src.items()}
            eps = noise(ix, opt["fixed_noise_seed"], zs["R"].shape[1:], device)
            predictions = {}
            cycles = {}
            for task in opt["directions"]:
                a, b = task
                y, cycles[task] = transfer(model, zs[a], eps, task, steps, cycle=True)
                predictions[task] = codec.dec(y, b)
            mid = codec.enc(predictions["RD"], "D")
            predictions["RDN"] = codec.dec(transfer(model, mid, eps, "DN", steps), "N")
        low = {
            k: F.interpolate(v.float(), (224, 224), mode="area")
            for k, v in predictions.items()
        }
        for task, y in low.items():
            b = task[-1]
            if b == "R":
                values = metric(y, refs["R"], -d if part == "nyu" else d)
            if b == "D":
                values = depth((y[:, 0] + 1) / 2, d, part == "nyu")
            if b == "N":
                values = angle(unit(y), refs["N"], mask)
            if task == "RDN":
                values["direct_vs_via_deg"] = angle(y, low["RN"], mask)["mean_deg"]
            if task in cycles:
                values["cycle_rmse"] = cycles[task]
            for j, i in enumerate(indices):
                if i >= n:
                    continue
                record = {k: float(v[j]) for k, v in values.items()}
                require(
                    np.isfinite(list(record.values())).all(), f"Non-finite {task} #{i}"
                )
                rows.append(dict(index=i, id=str(ids[i]), task=task, **record))
                if i < visuals:
                    cv2.imwrite(
                        str(out / f"{i}_{task}.png"), pixels(predictions[task][j], b)
                    )
        for j, i in enumerate(indices):
            if i < min(n, visuals):
                for k, v in src.items():
                    cv2.imwrite(str(out / f"{i}_{k}.png"), pixels(v[j], k))
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, rows)
        rows = sum(parts, [])
    if rank == 0:
        rows.sort(key=lambda r: (r["index"], r["task"]))
        require(
            len(rows) == len({(r["index"], r["task"]) for r in rows}) == n * 7,
            "Duplicate/missing predictions",
        )
        summary = dict(
            audit=check_ready(root, cfg),
            model=cfg["id"],
            step=step,
            dataset=part,
            n=n,
            nfe=steps,
            seed=opt["fixed_noise_seed"],
            ids=ids[:n],
            visuals=min(visuals, n),
            seconds=time.monotonic() - start,
            metrics=summarize(rows, out),
        )
        write(out / "metrics.json", summary)
        print(out, json.dumps(summary["metrics"]), flush=True)
    if world > 1:
        dist.barrier()


def main():
    p = argparse.ArgumentParser()
    for k in ["sd", "data", "weights", "teacher", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--split", choices=["val", "test", "nyu"], default="val")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--visuals", type=int, default=12)
    a = p.parse_args()
    rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
    m, v, cache, cfg, step = restore(a.weights, a.sd, "cuda")
    require(
        check_ready(a.data, cfg) == cache["audit"],
        "Checkpoint and dataset audit differ",
    )
    require(
        a.split == "val" or step == cfg["training"]["optimizer_steps"],
        "Test sets are final-only",
    )
    evaluate(
        m,
        Codec(v, cache),
        RGB("cuda", a.teacher),
        cfg,
        a.data,
        a.out,
        a.split,
        step,
        a.steps,
        a.count,
        a.batch,
        a.visuals,
    )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
