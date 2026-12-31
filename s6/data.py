import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
cv2.setNumThreads(1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def require(flag, message):
    if not flag:
        raise ValueError(message)


def config(key):
    return read(ROOT / "configs" / ("S6-" + key + ".json"))


def img(buf, gray=False):
    x = cv2.imdecode(np.frombuffer(buf, np.uint8), 0 if gray else 1)
    require(x is not None, "Image decode failed")
    return x if gray else x[:, :, ::-1].copy()


def resize(x, size):
    return cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)


def tensors(raw, size, device):
    x = (
        torch.from_numpy(np.stack(raw)).permute(0, 3, 1, 2).to(device).float() / 127.5
        - 1
    )
    n = F.normalize(x[:, 4:] * x.new_tensor([-1, 1, 1])[None, :, None, None], dim=1)
    return torch.stack((x[:, :3], x[:, 3:4].expand(-1, 3, -1, -1), n), 1)


class Packed:
    """Records are byte ranges, not millions of individual files or random Parquet reads."""

    def __init__(self, root, part):
        self.root = Path(root)
        self.part = part
        self.index = np.load(self.root / (part + ".npy"), mmap_mode="r")
        self.fd = None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if self.fd is None:
            self.fd = os.open(self.root / (self.part + ".bin"), os.O_RDONLY)
        off, *sizes = self.index[i]
        raw = os.pread(self.fd, int(sum(sizes)), int(off))
        parts = []
        off = 0
        for j, n in enumerate(sizes):
            parts.append(img(raw[off : off + n], j == 1))
            off += n
        return parts

    def at(self, i, size):
        r, d, n = self[i]
        return np.concatenate(
            [resize(r, size), resize(d, size)[:, :, None], resize(n, size)], 2
        )

    def __del__(self):
        if getattr(self, "fd", None) is not None:
            os.close(self.fd)


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, root, size):
        self.data = Packed(root, "train")
        self.size = size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        idx, edge = key
        return self.data.at(idx, self.size), edge


def schedule(n, seed, epoch, skip, rank, world, gb):
    require(n % gb == 0 and gb % world == 0, "Batch and dataset must divide exactly")
    order = np.random.default_rng(seed + epoch).permutation(n)
    for i in order[skip * gb + rank :: world]:
        yield int(i), int((i + epoch) % 3)


def check_ready(path, cfg, deep=False):
    root = Path(path)
    a = read(root / "audit.json")
    require(a["data"] == cfg["data"], "Config/split mismatch; prepare dataset first")
    for f, x in a["sha256"].items():
        if deep or not f.endswith(".bin"):
            require(sha(root / f) == x, "Changed file: " + f)
    for f, n in a["sizes"].items():
        require((root / f).stat().st_size == n, "Unexpected length: " + f)
    return sha(root / "audit.json")
