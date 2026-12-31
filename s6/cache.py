"""Build empty prompt embeddings once; online VAE code stats are train-only."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import Packed, check_ready, config, require, sha, tensors
from .model import encode, load_vae


def empty(path):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5EncoderModel

    xs, ps = [], []
    for suffix in ("", "_2"):
        tok = CLIPTokenizer.from_pretrained(
            str(path / ("tokenizer" + suffix)), local_files_only=True
        )
        m = (
            CLIPTextModelWithProjection.from_pretrained(
                str(path / ("text_encoder" + suffix)),
                torch_dtype=torch.float16,
                local_files_only=True,
            )
            .cuda()
            .eval()
        )
        y = m(
            tok(
                [""],
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            ).input_ids.cuda(),
            output_hidden_states=True,
        )
        xs.append(y.hidden_states[-2].float().cpu())
        ps.append(y.text_embeds.float().cpu())
        del m, y
    m = (
        T5EncoderModel.from_pretrained(
            str(path / "text_encoder_3"),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    ids = torch.full((1, 256), m.config.pad_token_id, device="cuda", dtype=torch.long)
    ids[0, 0] = m.config.eos_token_id
    t5 = m(ids)[0].float().cpu()
    x = torch.cat([F.pad(torch.cat(xs, -1), (0, 2048)), t5], 1)
    y = torch.cat(ps, -1)
    require(x.shape == (1, 333, 4096) and y.shape == (1, 2048), "Use SD3.5 Medium")
    require(torch.isfinite(x).all() and torch.isfinite(y).all(), "Nonfinite prompt")
    return x, y


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--sd", type=Path, required=True)
    p.add_argument("--samples", type=int, default=8192)
    args = p.parse_args()
    cfg = config("A")
    fingerprint = check_ready(args.data, cfg, deep=True)
    emb = empty(args.sd)
    gc.collect()
    torch.cuda.empty_cache()
    ds = Packed(args.data, "train")
    vae = load_vae(args.sd, "cuda")
    indexes = np.random.default_rng(43).choice(len(ds), args.samples, replace=False)
    sums = squares = count = 0
    for start in range(0, len(indexes), 4):
        inp = tensors([ds.at(i, 384) for i in indexes[start : start + 4]], 384, "cuda")
        z = encode(vae, inp.flatten(0, 1)).unflatten(0, (-1, 3)).double()
        sums += z.sum((0, 3, 4))
        squares += z.square().sum((0, 3, 4))
        count += len(z) * z.size(-1) * z.size(-2)
    mu = sums / count
    std = (squares / count - mu.square()).sqrt()
    require(torch.isfinite(std).all() and std.min() > 1e-6, "Invalid train statistics")
    target = args.data / "conditioning.pt"
    tmp = target.with_suffix(".pending")
    torch.save(
        dict(
            empty=emb,
            mu=mu.float().cpu()[..., None, None],
            std=std.float().cpu()[..., None, None],
            audit=fingerprint,
            sd_config=sha(args.sd / "transformer/config.json"),
            samples=args.samples,
        ),
        tmp,
    )
    tmp.replace(target)
    print("Cached", target)


if __name__ == "__main__":
    main()
