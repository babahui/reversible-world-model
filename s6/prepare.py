"""Build an immutable, random-access three-modality pack and audit its splits."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from .data import ROOT, config, img, read, require, sha, write
from .nyu import down, ref


def fingerprint(rgb):
    # Decode before hashing to catch identical pixels under different containers.
    x = np.ascontiguousarray(rgb)
    exact = hashlib.sha256(str(x.shape).encode() + x.tobytes()).hexdigest()
    g = cv2.resize(
        cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA
    )
    low = cv2.dct(g.astype("f"))[:8, :8]
    ph = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")
    return exact, ph


class Exclusions:
    # At Hamming distance <=4, at least one of the 5 disjoint chunks matches.
    def __init__(self):
        self.exact = set()
        self.idx = defaultdict(list)

    def keys(self, h):
        for i in range(5):
            yield i, (h >> (13 * i)) & 8191

    def add(self, s, h):
        self.exact.add(s)
        for key in self.keys(h):
            self.idx[key].append(h)

    def match(self, s, h):
        if s in self.exact:
            return "heldout_pixels"
        if any(
            (v ^ h).bit_count() <= 4 for k in self.keys(h) for v in self.idx.get(k, ())
        ):
            return "heldout_near"
        return None


def nyu(path, ids, out, block):
    import h5py

    rows = []
    with h5py.File(path, "r") as f:
        require(f["images"].shape == (1449, 3, 640, 480), "Expected NYUv2 labeled .mat")
        for i in ids:
            rgb = f["images"][i - 1].transpose(2, 1, 0).copy()
            dep = f["depths"][i - 1].T.astype("f").copy()
            mask = (f["rawDepths"][i - 1].T > 0) & (dep > 0) & (dep <= 10)
            require(np.isfinite(dep).all() and mask.any(), "Bad NYU reference")
            normal, valid = ref(dep, mask)
            require(valid.any(), "Empty NYU normal mask")
            block.add(*fingerprint(rgb))
            rows.append(
                (
                    down(rgb),
                    cv2.resize(
                        (dep * 1000).astype("uint16").astype("f") / 1000,
                        (224, 224),
                        interpolation=cv2.INTER_NEAREST,
                    ),
                    normal,
                    valid,
                )
            )
    r, d, n, m = map(np.stack, zip(*rows))
    np.savez(out / "nyu.npz", R=r, D=d, N=n, mask=m, ids=np.array(ids))


def records(file, wanted):
    pf = pq.ParquetFile(file)
    pos = 0
    for j in range(pf.num_row_groups):
        end = pos + pf.metadata.row_group(j).num_rows
        if any(i in wanted for i in range(pos, end)):
            tab = pf.read_row_group(j, columns=["uid", "rgb", "depth", "normal"])
            for k in range(pos, end):
                if k not in wanted:
                    continue
                v = tab.slice(k - pos, 1).to_pylist()[0]
                row = [v[x] for x in ("rgb", "depth", "normal")]
                yield (
                    k,
                    v["uid"],
                    [x.get("bytes") if isinstance(x, dict) else x for x in row],
                )
        pos = end


def inspect(blobs):
    require(all(blobs), "Missing image")
    r, d, n = [img(x, i == 1) for i, x in enumerate(blobs)]
    require(min(*r.shape[:2], *d.shape, *n.shape[:2]) >= 32, "Bad map size")
    # The three MODUS fields can have different native resolutions; apply the
    # same full-frame resize as S3 rather than assuming pixel counts match.
    require(np.ptp(d) > 0 and np.ptp(n) > 0, "Constant depth/normal")
    return fingerprint(r)


def put(f, raw):
    entry = [f.tell()] + list(map(len, raw))
    for x in raw:
        f.write(x)
    return entry


def finish(out, part, rows):
    rows.sort(key=lambda x: x[0])
    np.save(out / (part + ".npy"), np.array([x[1] for x in rows], dtype=np.int64))
    with (out / (part + ".tsv")).open("w") as file:
        file.write("uid\tshard\trow\trgb_sha256\n")
        for _, _, uid, stem, index, s in rows:
            file.write(f"{uid}\t{stem}\t{index}\t{s}\n")


def build(raw, out, nyu_mat, cfg, files, held, nyuids):
    require(not (out / "audit.json").exists(), "Use a fresh output directory")
    out.mkdir(exist_ok=True, parents=True)
    block = Exclusions()
    nyu(nyu_mat, nyuids, out, block)
    held_uid = set()
    for part in ["val", "test"]:
        rows = []
        wanted = defaultdict(dict)
        for j, (k, i, u) in enumerate(held[part]):
            require(u not in held_uid and i not in wanted[k], "Duplicate heldout key")
            held_uid.add(u)
            wanted[k][i] = (j, u)
        with (out / (part + ".bin")).open("wb") as f:
            for k, keys in wanted.items():
                for i, u, rawdata in records(files[k], keys):
                    j, uid = keys[i]
                    require(uid == u, "Held-out row does not match locked revision")
                    sig, h = inspect(rawdata)
                    block.add(sig, h)
                    rows.append((j, put(f, rawdata), u, k, i, sig))
        require(len(rows) == cfg[part + "_n"], "Incomplete " + part)
        finish(out, part, rows)
    n = cfg["train_n"]
    # Lowest hash wins, independent of Parquet grouping. Extra rows replace bad candidates.
    inventory = []
    for j, path in enumerate(files.values()):
        uids = pq.ParquetFile(path).read(columns=["uid"]).column(0).to_pylist()

        def priority(uid):
            return int.from_bytes(
                hashlib.blake2b(
                    f"{cfg['selection_seed']}/{uid}".encode(), digest_size=8
                ).digest(),
                "little",
            )

        arr = np.empty(
            len(uids), dtype=[("key", "<u8"), ("file", "<i4"), ("row", "<i4")]
        )
        arr["key"] = [priority(u) for u in uids]
        arr["file"] = j
        arr["row"] = np.arange(len(uids))
        inventory.append(arr)
    pool = np.concatenate(inventory)
    del inventory
    keys = list(files)
    order = np.argsort(pool["key"], kind="stable")
    seen_uid = set()
    seen_rgb = set()
    errors = Counter()
    accepted = []
    offset = 0
    with (out / "train.bin").open("wb") as f:
        while len(accepted) < n:
            require(offset < len(order), "Insufficient independent clean samples")
            end = min(len(order), offset + int((n - len(accepted)) * 1.08) + 1024)
            jobs = defaultdict(dict)
            for pos, item in enumerate(pool[order[offset:end]], offset):
                jobs[int(item["file"])][int(item["row"])] = pos
            offset = end
            for j, idx in enumerate(sorted(jobs)):
                k = keys[idx]
                for i, u, data in records(files[k], jobs[idx]):
                    if not u or u in held_uid or u in seen_uid:
                        errors["excluded_uid"] += 1
                        continue
                    try:
                        sig, h = inspect(data)
                    except (ValueError, TypeError, cv2.error):
                        errors["invalid"] += 1
                        continue
                    issue = block.match(sig, h)
                    if issue or sig in seen_rgb:
                        errors[issue or "duplicate_rgb"] += 1
                        continue
                    seen_uid.add(u)
                    seen_rgb.add(sig)
                    accepted.append((jobs[idx][i], put(f, data), u, k, i, sig))
                if j % 25 == 0:
                    print(k, len(accepted), dict(errors), flush=True)
    accepted.sort(key=lambda x: x[0])
    selected = accepted[:n]
    require(not (seen_uid & held_uid or seen_rgb & block.exact), "Leakage detected")
    finish(out, "train", selected)
    artifacts = [
        out / (k + "." + ext)
        for k in ["train", "val", "test"]
        for ext in ["bin", "tsv", "npy"]
    ] + [out / "nyu.npz"]
    audit = dict(
        data=cfg,
        discarded=dict(errors),
        eligible_in_pack=len(accepted),
        training_count=n,
        heldout_overlap=0,
        nyu_source_sha256=sha(nyu_mat),
        sha256={f.name: sha(f) for f in artifacts},
        sizes={f.name: f.stat().st_size for f in artifacts},
    )
    write(out / "audit.json", audit)
    print("READY", out, "train", n, "val/test", len(held["val"]), len(held["test"]))


def main():
    a = argparse.ArgumentParser()
    for k in ["raw", "out", "nyu"]:
        a.add_argument("--" + k, type=Path, required=True)
    args = a.parse_args()
    cfg = config("A")["data"]
    s = ROOT / "splits"
    lock = read(s / "cc12m.lock.json")
    require(lock["revision"] == cfg["revision"], "Unexpected revision")
    require(
        sha(s / "holdout.json") == cfg["holdout_sha256"]
        and sha(s / "nyuv2_test_ids.json") == cfg["nyuv2_ids_sha256"],
        "Changed holdout manifests",
    )
    files = {}
    for rel, size, digest in lock["items"]:
        f = args.raw / Path(rel).name
        require(
            f.stat().st_size == size and sha(f) == digest,
            "Missing or modified: " + str(f),
        )
        files[f.stem] = f
    build(
        args.raw,
        args.out,
        args.nyu,
        cfg,
        files,
        read(s / "holdout.json"),
        read(s / "nyuv2_test_ids.json"),
    )


if __name__ == "__main__":
    main()
