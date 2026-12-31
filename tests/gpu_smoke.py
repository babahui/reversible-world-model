"""Run with torchrun --standalone --nproc-per-node=4 -m tests.gpu_smoke."""

import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers import SD3Transformer2DModel

from s6.model import Field, fm_batch, transfer
from s6.train import export, restart, save_restart, update_ema, use_ema, wrapped


def tiny(mode):
    m = SD3Transformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=64,
        caption_projection_dim=32,
        pooled_projection_dim=24,
        out_channels=16,
        pos_embed_max_size=8,
        dual_attention_layers=(0,),
        qk_norm="rms_norm",
    )
    return Field(m, mode, (torch.zeros(1, 4, 64), torch.zeros(1, 24)))


def main():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    with tempfile.TemporaryDirectory() as temp:
        path = [temp]
        dist.broadcast_object_list(path, 0)
        run = Path(path[0])
        for mode in ("channel_concat", "token_separation"):
            torch.manual_seed(43)
            field = tiny(mode)
            ids = {id(field.edge.weight)}
            net = wrapped(field, device)
            ps = dict(net.named_parameters())
            assert any(id(p) in ids for p in ps.values())
            opt = torch.optim.AdamW(ps.values(), lr=1.0e-4, fused=True)
            ema = {k: p.detach().clone() for k, p in ps.items()}
            torch.manual_seed(211 + rank)
            x = torch.randn((3, 3, 16, 8, 8), device=device)
            edge = torch.arange(3, device=device)
            t = torch.rand(3, device=device)
            z, y = fm_batch(x, edge, t, torch.randn(3, 32, 8, 8, device=device))
            for i in range(2):
                net.train()
                opt.zero_grad(set_to_none=True)
                with net.no_sync(), torch.autocast("cuda", dtype=torch.bfloat16):
                    (net(z, t, edge) - y).square().mean().backward()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = (net(z, t, edge) - y).square().mean()
                loss.backward()
                assert net.clip_grad_norm_(1.0).isfinite()
                opt.step()
                update_ema(ps, ema, 0.9)
                with (
                    use_ema(ps, ema),
                    torch.no_grad(),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    net.eval()
                    export(net, run, {}, i, {})
                    for direction in ("DR", "RD", "NR", "RN", "ND", "DN"):
                        out, err = transfer(net, x[:, 0], x[:, 1], direction, 2, True)
                        assert err.isfinite().all() and out.shape == x[:, 0].shape
                save_restart(run, i, ps, opt, ema, mode)
                saved = {k: v.detach().clone() for k, v in ps.items()}
                with torch.no_grad():
                    for p in ps.values():
                        p.zero_()
                step, e = restart(run, ps, opt, mode)
                assert step == i and all(
                    torch.equal(saved[k], p) and torch.equal(ema[k], e[k])
                    for k, p in ps.items()
                )
                clone = tiny(mode)
                clone.load_state_dict(
                    torch.load(
                        run / f"ema_{i}.pt", map_location="cpu", weights_only=True
                    )["ema"]
                )
            if rank == 0:
                print(mode, "OK", float(loss.detach()), flush=True)
            dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
