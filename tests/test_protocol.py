import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from s6.data import ROOT, config, read, schedule
from s6.evaluate import evaluate
from s6.metrics import angle, depth, ssim
from s6.model import EDGES, endpoints, transfer
from s6.report import report


class Protocol(unittest.TestCase):
    def test_split(self):
        h = read(ROOT / "splits/holdout.json")
        self.assertEqual(len({row[2] for rows in h.values() for row in rows}), 4000)
        self.assertEqual(len(set(read(ROOT / "splits/nyuv2_test_ids.json"))), 654)

    def test_schedule(self):
        n = 1024
        seen = np.zeros((n, 3), dtype=int)
        for epoch in range(3):
            for rank in range(4):
                full = list(schedule(n, 43, epoch, 0, rank, 4, 128))
                self.assertEqual(
                    full[64:], list(schedule(n, 43, epoch, 2, rank, 4, 128))
                )
                for i, e in full:
                    seen[i, e] += 1
        self.assertTrue((seen == 1).all())

    def test_bidirectional(self):
        h = torch.randn(3, 3, 2, 4, 4)
        a, b = endpoints(h, torch.arange(3), torch.randn(3, 4, 4, 4))
        for i, key in enumerate(EDGES):
            for direction, x in [(key, a), (key[::-1], b)]:
                reverse = direction != key
                src, eps = x[i : i + 1].chunk(2, 1)[:: 1 if reverse else -1]

                def exact(z, t, e):
                    self.assertEqual(i, int(e[0]))
                    return b[i : i + 1] - a[i : i + 1]

                pred, err = transfer(exact, src, eps, direction, 4, True)
                torch.testing.assert_close(
                    pred, h[i : i + 1, "RDN".index(direction[1])]
                )
                self.assertLess(err.item(), 1e-5)

    def test_metrics(self):
        a = torch.rand(2, 3, 16, 16)
        self.assertTrue(torch.allclose(ssim(a, a), torch.ones(2), atol=0.0001))
        m = torch.ones(2, 16, 16, dtype=torch.bool)
        self.assertLess(angle(a, a, m)["mean_deg"].max(), 0.1)
        self.assertGreater(angle(a, -a, m)["mean_deg"].min(), 179.9)
        self.assertEqual(
            depth(a[:, 0], 2 - a[:, 0], True)["aligned_delta1_pct"].min(), 100.0
        )

    def test_export(self):
        from unittest.mock import patch

        class Identity:
            mu = torch.zeros(3, 1, 1, 1)

            def enc(self, x, k):
                return x

            def dec(self, x, k):
                return x

        class Constant(torch.nn.Module):
            def forward(self, x, t, e):
                return torch.zeros_like(x)

        def fixture(ix, device):
            z = {k: torch.rand(len(ix), 3, 224, 224) for k in "RDN"}
            return z, z, z["R"][:, 0], torch.ones(len(ix), 224, 224, dtype=torch.bool)

        def metric(x, y, d):
            return dict(error=(x - y).abs().flatten(1).mean(1))

        with (
            TemporaryDirectory() as tmp,
            patch("s6.evaluate.references", return_value=([1, 2, 3], fixture)),
            patch("s6.evaluate.check_ready", return_value="smoke"),
        ):
            p = Path(tmp)
            for name in "AB":
                evaluate(
                    Constant(),
                    Identity(),
                    metric,
                    config(name),
                    p,
                    p / name,
                    "val",
                    5,
                    1,
                    3,
                    2,
                    1,
                )
            report(p / "A/val_5_1", p / "B/val_5_1", p / "report")
            self.assertTrue((p / "report.zip").is_file())
            self.assertTrue((p / "report/A/0_DR.png").is_file())
            self.assertIn("RDN", (p / "report/comparison.csv").read_text())


if __name__ == "__main__":
    unittest.main()
