import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from s6.data import Packed, check_ready
from s6.prepare import Exclusions, build


class DataTest(unittest.TestCase):
    def test_phash(self):
        q = Exclusions()
        q.add("a", 0)
        self.assertEqual(
            q.match("b", sum(1 << i for i in (0, 13, 26, 39))), "heldout_near"
        )
        self.assertFalse(q.match("b", sum(1 << i for i in (0, 13, 26, 39, 52))))

    def test_pack(self):
        import h5py

        rng = np.random.default_rng(23)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with h5py.File(base / "fake.mat", "w") as f:
                f.create_dataset(
                    "images",
                    shape=(1449, 3, 640, 480),
                    dtype="u1",
                    chunks=(1, 3, 640, 480),
                )
                for k in ("depths", "rawDepths"):
                    f.create_dataset(
                        k, shape=(1449, 640, 480), dtype="f", fillvalue=1.0
                    )
            cfg = dict(train_n=5, val_n=1, test_n=1, selection_seed=1729)
            hold = dict(val=[["a", 0, "0"]], test=[["a", 1, "1"]])
            raw = [
                cv2.imencode(".png", rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))[
                    1
                ].tobytes()
                for _ in range(11)
            ]
            raw[3] = raw[1]  # different UID, same pixels as test
            ids = [str(i) if i != 4 else "0" for i in range(len(raw))]
            pq.write_table(
                pa.table(dict(uid=ids, rgb=raw, depth=raw, normal=raw)),
                base / "a.parquet",
                row_group_size=2,
            )
            out = base / "output"
            build(
                base, out, base / "fake.mat", cfg, {"a": base / "a.parquet"}, hold, [1]
            )
            check_ready(out, {"data": cfg}, True)
            self.assertEqual(Packed(out, "train").at(1, 32).shape, (32, 32, 7))
            rows = (out / "train.tsv").read_text().splitlines()[1:]
            self.assertEqual(len(rows), 5)
            self.assertFalse(set(i.split("\t")[0] for i in rows) & {"0", "1", "3"})
            (out / "train.npy").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                check_ready(out, {"data": cfg})
