import cv2
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def down(x):
    return cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA)


def ref(dep, mask):
    h, w = dep.shape
    u, v = np.meshgrid(np.arange(w, dtype="d"), np.arange(h, dtype="d"))
    # Plane fitting in inverse depth: 1/Z = a * u + b * v + c.
    x = (u - 324.58244941) / 518.85790117
    y = (v - 252.73616696) / 519.46961112
    inv = 1.0 / np.maximum(dep.astype("d"), 0.1)

    def fit(r):
        size = 2 * r + 1
        pos = np.arange(-r, r + 1, dtype="d")
        grad = pos / (pos @ pos)
        ones = np.ones(size, dtype="d") / size
        a = cv2.sepFilter2D(inv, -1, grad, ones) * 518.85790117
        b = cv2.sepFilter2D(inv, -1, ones, grad) * 519.46961112
        c = cv2.blur(inv, (size, size)) - x * a - y * b
        return unit(np.stack([a, b, c], 2))

    def flat(radius):
        win = np.ones((2 * radius + 1,) * 2, np.uint8)
        return (cv2.dilate(dep, win) - cv2.erode(dep, win)) < np.maximum(
            0.04, 0.055 * dep
        )

    n = fit(3)
    for r in [7, 13]:
        n = np.where(flat(r)[..., None], fit(r), n)
    n = unit(down(n)).transpose(2, 0, 1).astype("f")
    mask = mask & flat(3) & (u >= 13) & (u < w - 13) & (v >= 13) & (v < h - 13)
    m = down(mask.astype("f")) > 0.85
    return n, m
