"""Four-GPU full-parameter SD3.5 training. Checkpoints use a fixed shard layout."""

import argparse
import json
import math
import os
import shutil
import time
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .data import TrainSet, check_ready, config, read, require, schedule, sha, write
from .evaluate import evaluate
from .infer import Codec
from .metrics import RGB
from .model import encode, fm_batch, load_field, load_vae


def wrapped(field, device):
    policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={type(field.base.transformer_blocks[0])},
    )
    return FSDP(
        field,
        auto_wrap_policy=policy,
        use_orig_params=True,
        device_id=device,
        sync_module_states=True,
        limit_all_gathers=True,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        ),
    )


@torch.no_grad()
def update_ema(ps, ema, decay):
    for name, p in ps.items():
        ema[name].lerp_(p.detach(), 1 - decay)


@contextmanager
def use_ema(ps, ema):
    # Swap local FP32 shards without corrupting the optimizer's parameter objects.
    backup = {k: p.detach().clone() for k, p in ps.items()}
    with torch.no_grad():
        for k, p in ps.items():
            p.copy_(ema[k])
    try:
        yield
    finally:
        with torch.no_grad():
            for k, p in ps.items():
                p.copy_(backup[k])


def save_pt(f, obj):
    tmp = f.with_suffix(".pending")
    torch.save(obj, tmp)
    tmp.replace(f)


def save_restart(run, step, ps, opt, ema, signature):
    rank = dist.get_rank()
    folder = run / f"resume_{step}"
    folder.mkdir(exist_ok=True)
    save_pt(
        folder / f"rank{rank}.pt",
        dict(
            signature=signature,
            step=step,
            params={k: v.detach().cpu().clone() for k, v in ps.items()},
            opt=opt.state_dict(),
            ema=ema,
            rng=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state(),
        ),
    )
    dist.barrier()
    if rank == 0:
        pointer = run / "latest.json"
        old = read(pointer)["step"] if pointer.exists() else None
        write(pointer, {"step": step})
        if old is not None and old != step:
            shutil.rmtree(run / f"resume_{int(old)}")
    dist.barrier()


def restart(run, ps, opt, signature):
    step = read(run / "latest.json")["step"]
    obj = torch.load(
        run / f"resume_{step}" / f"rank{dist.get_rank()}.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    require(
        obj["signature"] == signature and obj["step"] == step,
        "Resume signature mismatch",
    )
    require(list(ps) == list(obj["params"]), "Parameter order mismatch")
    with torch.no_grad():
        for k, p in ps.items():
            require(p.shape == obj["params"][k].shape, "FSDP sharding changed")
            p.copy_(obj["params"][k])
    opt.load_state_dict(obj["opt"])
    torch.set_rng_state(obj["rng"])
    torch.cuda.set_rng_state(obj["gpu"])
    return step, {k: x.cuda() for k, x in obj["ema"].items()}


def export(model, run, cfg, step, cache):
    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        state = model.state_dict()
    if dist.get_rank() == 0:
        save_pt(
            run / f"ema_{step}.pt", dict(ema=state, step=step, config=cfg, cache=cache)
        )
    dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["A", "B"], required=True)
    for k in ["sd", "data", "teacher", "out"]:
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int)
    parser.add_argument("--micro", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-batch", type=int, default=4)
    args = parser.parse_args()
    cfg = config(args.arm)
    t = cfg["training"]
    opt_eval = cfg["evaluation"]
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=90))
    world = dist.get_world_size()
    torch.manual_seed(t["seed"])
    torch.set_num_threads(1)
    gb = t["global_batch"]
    micro = args.micro or t["microbatch_per_gpu"]
    require(
        world == t["gpus"] and micro > 0 and gb % (world * micro) == 0,
        "Invalid GPU or micro batch count",
    )
    accum = gb // (world * micro)
    total = t["optimizer_steps"]
    end = args.until or total
    run = args.out / cfg["id"]
    run.mkdir(exist_ok=True, parents=True)
    require(
        args.resume or not (run / "latest.json").exists(),
        "Use --resume for existing run",
    )
    fingerprint = check_ready(args.data, cfg)
    cache = torch.load(
        args.data / "conditioning.pt", map_location="cpu", weights_only=True
    )
    require(
        cache["audit"] == fingerprint
        and cache["sd_config"] == sha(args.sd / "transformer/config.json"),
        "Cache, model or dataset changed",
    )
    signature = dict(
        cfg=cfg,
        cache=sha(args.data / "conditioning.pt"),
        world=world,
        micro=micro,
        torch=str(torch.__version__),
    )
    if rank == 0:
        write(run / "experiment.json", signature)
    data = TrainSet(args.data, 384)
    require(
        len(data) == cfg["data"]["train_n"] == t["steps_epoch"] * gb
        and t["steps_epoch"] * t["epochs"] == total,
        "Dataset or training length mismatch",
    )
    mode = cfg["architecture"]["mode"]
    field = load_field(args.sd, mode, cache["empty"])
    fresh = {
        id(p)
        for name, p in field.named_parameters()
        if name.startswith(("edge.", "slot"))
        or (
            not field.separate
            and name.startswith(("base.pos_embed.proj.", "base.proj_out."))
        )
    }
    if rank == 0:
        print(
            "Trainable",
            sum(x.numel() for x in field.parameters() if x.requires_grad),
            flush=True,
        )
    net = wrapped(field, device)
    ps = dict(net.named_parameters())
    groups = [
        dict(
            params=[p for p in ps.values() if (id(p) in fresh) == is_new],
            lr=lr,
            initial_lr=lr,
        )
        for is_new, lr in [(False, t["backbone_lr"]), (True, t["new_param_lr"])]
    ]
    require(all(g["params"] for g in groups), "Empty parameter group")
    opt = torch.optim.AdamW(
        groups, betas=tuple(t["betas"]), weight_decay=t["weight_decay"], fused=True
    )
    vae = load_vae(args.sd, device)
    codec = Codec(vae, cache)
    metric = RGB(device, args.teacher)
    if args.resume:
        start, ema = restart(run, ps, opt, signature)
    else:
        start, ema = 0, {k: p.detach().clone() for k, p in ps.items()}
    require(start <= end <= total, "Invalid stopping step")
    if start == end:
        dist.destroy_process_group()
        return
    step = start
    gen = torch.Generator(device=device)
    last = time.monotonic()
    meter = torch.zeros(1, device=device)
    nlog = 0
    for epoch in range(start // t["steps_epoch"], t["epochs"]):
        sampler = schedule(
            len(data), t["seed"], epoch, step % t["steps_epoch"], rank, world, gb
        )
        it = iter(
            torch.utils.data.DataLoader(
                data,
                batch_size=micro,
                num_workers=args.workers,
                pin_memory=True,
                sampler=sampler,
                drop_last=True,
            )
        )
        for _ in range(step % t["steps_epoch"], t["steps_epoch"]):
            net.train()
            step += 1
            frac = max(0.0, (step - t["warmup"]) / (total - t["warmup"]))
            lr_factor = min(1.0, step / t["warmup"]) * (
                0.55 + 0.45 * math.cos(math.pi * frac)
            )
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * lr_factor
            opt.zero_grad(set_to_none=True)
            gen.manual_seed(12345678 + rank * total + step)
            times = torch.rand(gb // world, device=device, generator=gen)
            noise = torch.randn(gb // world, 32, 48, 48, device=device, generator=gen)
            for j in range(accum):
                raw, edge = next(it)
                sl = slice(j * micro, (j + 1) * micro)
                edge = edge.to(device, non_blocking=True)
                with torch.no_grad():
                    x = (
                        raw.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
                        / 127.5
                        - 1
                    )
                    n = torch.nn.functional.normalize(
                        x[:, 4:] * x.new_tensor([-1, 1, 1])[None, :, None, None], dim=1
                    )
                    x = torch.stack([x[:, :3], x[:, 3:4].expand(-1, 3, -1, -1), n], 1)
                    h = encode(vae, x.flatten(0, 1)).unflatten(0, (micro, 3))
                    z, target = fm_batch(
                        (h - codec.mu) / codec.sd, edge, times[sl], noise[sl]
                    )
                with net.no_sync() if j + 1 < accum else nullcontext():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        velocity = net(z, times[sl], edge)
                    loss = (velocity.float() - target).square().mean() / accum
                    loss.backward()
                    meter += loss.detach()
            norm = net.clip_grad_norm_(t["grad_clip"])
            require(torch.isfinite(norm), "Nonfinite gradient norm")
            opt.step()
            update_ema(ps, ema, t["ema"])
            nlog += 1
            if step % 50 == 0 or step == end or step == start + 1:
                dist.all_reduce(meter)
                torch.cuda.synchronize()
                sec = (time.monotonic() - last) / nlog
                if rank == 0:
                    record = dict(
                        step=step,
                        epoch=epoch + 1,
                        loss=meter.item() / world / nlog,
                        grad=float(norm),
                        lr=groups[0]["lr"],
                        sec_per_step=sec,
                        examples_sec=gb / sec,
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                    )
                    print(record, flush=True)
                    with (run / "train.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                meter.zero_()
                last = time.monotonic()
                nlog = 0
            full = step in opt_eval["full_val_steps"]
            val = full or step in opt_eval["quick_val_steps"]
            if val or step == end:
                with use_ema(ps, ema):
                    if full or step == 5000 or step == end:
                        export(net, run, cfg, step, cache)
                    if val:
                        evaluate(
                            net,
                            codec,
                            metric,
                            cfg,
                            args.data,
                            run / "eval",
                            "val",
                            step,
                            4,
                            0 if full else opt_eval["quick_val_n"],
                            args.eval_batch,
                        )
                        if step == total:
                            for k in opt_eval["additional_val_nfe"]:
                                evaluate(
                                    net,
                                    codec,
                                    metric,
                                    cfg,
                                    args.data,
                                    run / "eval",
                                    "val",
                                    step,
                                    k,
                                    opt_eval["additional_val_n"],
                                    args.eval_batch,
                                )
            if step % t["checkpoint_interval"] == 0 or full or step == end:
                save_restart(run, step, ps, opt, ema, signature)
            if val or step % t["checkpoint_interval"] == 0:
                last = time.monotonic()
            if step == end:
                break
        del it
        if step == end:
            break
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
