"""Single-image inference. Conditions never contain a paired target."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .data import img, require, resize
from .model import decode, encode, load_field, load_vae, transfer

AXES = "RDN"


def restore(path, sd, device):
    pack = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cache = pack["cache"]
    model = load_field(sd, pack["config"]["architecture"]["mode"], cache["empty"])
    model.load_state_dict(pack["ema"], strict=True)
    return (
        model.to(device).eval(),
        load_vae(sd, device),
        cache,
        pack["config"],
        pack["step"],
    )


class Codec:
    def __init__(self, vae, cache):
        self.vae = vae
        self.mu = cache["mu"].to(vae.device)
        self.sd = cache["std"].to(vae.device)

    def enc(self, x, k):
        j = AXES.index(k)
        return (encode(self.vae, x) - self.mu[j]) / self.sd[j]

    def dec(self, z, k):
        j = AXES.index(k)
        x = decode(self.vae, z * self.sd[j] + self.mu[j])
        if k == "N":
            return F.normalize(x.float(), dim=1)
        if k == "D":
            return x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        return x


def noise(ids, seed, shape, device):
    # UID-independent ordering is fixed by the benchmark index; batching never changes noise.
    return torch.stack(
        [
            torch.randn(
                shape, generator=torch.Generator().manual_seed(int(i) + seed * 1000003)
            )
            for i in ids
        ]
    ).to(device)


def pixels(x, k):
    a = (
        ((x.detach().float().clamp(-1, 1) + 1) * 127.5)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return (
        cv2.applyColorMap(255 - a[:, :, 0], cv2.COLORMAP_VIRIDIS)
        if k == "D"
        else a[:, :, ::-1]
    )


def user_input(path, k, normal_modus=False):
    a = resize(img(path.read_bytes(), k == "D"), 384)
    if k == "D":
        a = np.repeat(a[:, :, None], 3, axis=2)
    t = torch.from_numpy(a.copy()).float().permute(2, 0, 1) / 127.5 - 1
    if k == "N":
        if normal_modus:
            t[0] *= -1
        t = F.normalize(t, dim=0)
    return t.unsqueeze(0)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for k in ["sd", "weights", "input", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--task", choices=["DR", "RD", "NR", "RN", "DN", "ND"], required=True
    )
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=4444)
    p.add_argument(
        "--modus-normal",
        action="store_true",
        help="Flip x for original MODUS normal input",
    )
    args = p.parse_args()
    m, v, c, _, _ = restore(args.weights, args.sd, "cuda")
    codec = Codec(v, c)
    a, b = args.task
    x = user_input(args.input, a, args.modus_normal).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = codec.enc(x, a)
        eps = noise([0], args.seed, z.shape[1:], z.device)
        y = codec.dec(transfer(m, z, eps, args.task, args.steps), b)[0]
    require(torch.isfinite(y).all(), "Non-finite prediction")
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "prediction.npy", y.float().cpu().numpy())
    if b == "D":
        cv2.imwrite(
            str(args.out / "relative_depth.png"),
            ((y[0].cpu().numpy() + 1) * 127.5).round().astype("uint8"),
        )
    require(
        cv2.imwrite(str(args.out / "prediction.png"), pixels(y, b)),
        "Image write failed",
    )


if __name__ == "__main__":
    main()
