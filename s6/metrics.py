"""Image-wise metrics on a common 224 grid; no per-test tuning."""

import torch
import torch.nn.functional as F

from .data import require


def unit(x):
    return F.normalize(x, dim=1, eps=1e-7)


def angle(a, b, mask):
    dots = (unit(a) * unit(b)).sum(1).clamp(-1, 1)
    err = dots.acos().rad2deg()

    def mean(x):
        return (x * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)

    return {"mean_deg": mean(err), "within_22_5_pct": mean((err < 22.5).float()) * 100}


def corr(a, b):
    def centered(x):
        return F.normalize(x - x.mean(1, keepdim=True), dim=1)

    return (centered(a.flatten(1)) * centered(b.flatten(1))).sum(1)


def depth(a, b, nyu):
    if not nyu:
        diff = (a - b).flatten(1)
        return dict(mae=diff.abs().mean(1), rmse=diff.square().mean(1).sqrt())
    # Input/model depth is near-bright; NYU reference is in meters.
    vals = []
    for x, y in zip(1 - a, b):
        ok = (y > 0.001) & (y <= 10) & torch.isfinite(y)
        x, y = x[ok], y[ok]
        require(x.numel() > 0, "Empty reference")
        x = x - x.mean()
        ratio = (x * (y - y.mean())).sum() / x.square().sum().clamp_min(1e-8)
        pred = (x * ratio.clamp_min(0) + y.mean()).clamp(0.001, 10)
        vals.append(
            torch.stack(
                (
                    (torch.maximum(y / pred, pred / y) < 1.25).float().mean() * 100,
                    ((y - pred).abs() / y).mean(),
                )
            )
        )
    v = torch.stack(vals)
    return dict(aligned_delta1_pct=v[:, 0], aligned_absrel=v[:, 1])


def ssim(x, y):
    p = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    k = torch.softmax(-0.5 * (p / 1.5) ** 2, 0)
    w = torch.outer(k, k).expand(3, 1, 11, 11).contiguous()

    def blur(z):
        return F.conv2d(z, w, groups=3)

    a, b = blur(x), blur(y)
    cov = blur(x * y) - a * b
    var = blur(x * x) + blur(y * y) - a * a - b * b
    return (
        ((2 * a * b + 0.01**2) * (2 * cov + 0.03**2))
        / ((a * a + b * b + 0.01**2) * (var + 0.03**2))
    ).mean((1, 2, 3))


class RGB:
    def __init__(self, device, teacher):
        import lpips
        from transformers import AutoModelForDepthEstimation

        self.percept = (
            lpips.LPIPS(net="alex", verbose=False)
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        self.teacher = (
            AutoModelForDepthEstimation.from_pretrained(
                str(teacher), local_files_only=True
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    def __call__(self, x, y, near):
        a, b = (x + 1) / 2, (y + 1) / 2
        z = F.interpolate(a, (518, 518), mode="bilinear", align_corners=False)
        z = (
            z - z.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / z.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        est = self.teacher(pixel_values=z).predicted_depth
        est = F.interpolate(
            est[:, None], near.shape[-2:], mode="bilinear", align_corners=False
        )[:, 0]
        return dict(
            lpips=self.percept(x, y).flatten(),
            psnr=-10 * torch.log10((a - b).square().mean((1, 2, 3)).clamp_min(1e-12)),
            ssim=ssim(a, b),
            layout_corr=corr(est, near),
        )
