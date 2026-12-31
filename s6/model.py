"""Three undirected edges; every direction uses the same time-dependent field."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

EDGES = ("DR", "NR", "ND")


def endpoints(h, edge, eps):
    # h is [B,3,C,H,W] ordered RGB, depth, normals.
    rgb, dep, normal = h.unbind(1)
    q, r = eps.chunk(2, 1)
    e = edge[:, None, None, None]
    return (
        torch.cat((q, torch.where(e == 0, dep, normal)), 1),
        torch.cat((torch.where(e == 2, dep, rgb), r), 1),
    )


def fm_batch(h, edge, t, eps):
    left, right = endpoints(h, edge, eps)
    return torch.lerp(left, right, t[:, None, None, None]), right - left


def integrate(model, x, edge, reverse, steps):
    if steps < 1:
        raise ValueError("steps must be positive")
    dt = (-1.0 if reverse else 1.0) / steps
    for i in range(steps):
        t = x.new_full((len(x),), float(reverse) + i * dt)
        x = x + dt * model(x, t, edge)
    return x


def transfer(model, source, noise, direction, steps, cycle=False):
    """No target is accepted. Only the optional cycle retains the auxiliary slot."""
    rev = direction not in EDGES
    code = EDGES.index(direction[::-1] if rev else direction)
    edge = torch.full((len(source),), code, device=source.device, dtype=torch.long)
    z = torch.cat((source, noise) if rev else (noise, source), dim=1)
    out = integrate(model, z, edge, rev, steps)
    y = out.chunk(2, 1)[int(rev)]
    if not cycle:
        return y
    back = integrate(model, out, edge, not rev, steps)
    return y, (back - z).square().flatten(1).mean(1).sqrt()


class Field(nn.Module):
    """SD3.5 MMDiT with two possible spatial token layouts. No direction ID."""

    def __init__(self, base, mode, empty, use_checkpoint=True):
        super().__init__()
        self.base = base
        self.separate = mode == "token_separation"
        if mode not in ("token_separation", "channel_concat"):
            raise ValueError(mode)
        self.use_checkpoint = use_checkpoint
        self.register_buffer("ctx", empty[0].float())
        self.register_buffer("pooled", empty[1].float())
        self.edge = nn.Embedding(3, self.pooled.size(-1))
        nn.init.normal_(self.edge.weight, std=0.1)
        a, b = base.pos_embed.proj, base.proj_out
        self.channels = a.in_channels
        self.patch = base.config.patch_size
        if b.out_features != self.channels * self.patch**2:
            raise ValueError("SD3 I/O widths incompatible")
        if self.separate:
            self.slot = nn.Parameter(torch.randn(1, 2, 1, a.out_channels) * 0.02)
        else:
            # Match S3's sign convention: SD native sigma = 1-t.
            proj = nn.Conv2d(2 * a.in_channels, a.out_channels, a.kernel_size, a.stride)
            out = nn.Linear(b.in_features, 2 * b.out_features)
            with torch.no_grad():
                proj.weight.copy_(torch.cat((a.weight, 0.05 * a.weight), 1))
                proj.bias.copy_(a.bias)
                for old, new in [(b.weight, out.weight), (b.bias, out.bias)]:
                    src = old.view(self.patch**2, self.channels, -1)
                    new.copy_(torch.cat((-src, 0.05 * src), 1).reshape_as(new))
            base.pos_embed.proj, base.proj_out = proj, out
        self.requires_grad_(True)

    def forward(self, x, t, edge):
        b, c, h, w = x.shape
        p = self.patch
        m = self.base
        if self.separate:
            # Apply PatchEmbed twice as a batch. Both slots use identical 2D coordinates.
            z = m.pos_embed(x.reshape(b * 2, c // 2, h, w))
            z = (z.reshape(b, 2, z.size(1), -1) + self.slot.to(z.dtype)).flatten(1, 2)
        else:
            z = m.pos_embed(x)
        cond = self.pooled + self.edge(edge)
        time_emb = m.time_text_embed((1.0 - t) * 1000, cond)
        context = m.context_embedder(self.ctx.expand(b, -1, -1))
        for block in m.transformer_blocks:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                context, z = checkpoint(
                    block, z, context, time_emb, use_reentrant=False
                )
            else:
                context, z = block(z, context, time_emb)
        v = m.proj_out(m.norm_out(z, time_emb))
        slots = 2 if self.separate else 1
        v = v.reshape(b, slots, h // p, w // p, p, p, c // slots)
        v = v.permute(0, 1, 6, 2, 4, 3, 5).reshape_as(x).float()
        # B uses native projection for both streams; slot 1 goes noise -> data,
        # slot 2 data -> noise. Reverse integration still uses this same field.
        if self.separate:
            a, b = v.chunk(2, 1)
            return torch.cat((-a, b), dim=1)
        return v


def load_field(path, mode, empty):
    from diffusers import SD3Transformer2DModel

    base = SD3Transformer2DModel.from_pretrained(
        str(path),
        subfolder="transformer",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    return Field(base, mode, empty)


def load_vae(path, device):
    from diffusers import AutoencoderKL

    return (
        AutoencoderKL.from_pretrained(
            str(path),
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .requires_grad_(False)
        .eval()
        .to(device)
    )


def encode(vae, x):
    h = vae.encode(x.to(vae.dtype)).latent_dist.mode().float()
    return (h - vae.config.shift_factor) * vae.config.scaling_factor


def decode(vae, h):
    x = h / vae.config.scaling_factor + vae.config.shift_factor
    return vae.decode(x.to(vae.dtype)).sample.float().clamp(-1, 1)
