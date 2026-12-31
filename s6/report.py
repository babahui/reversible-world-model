"""Create a standalone zip containing HTML, paired metrics, fixed examples and run logs."""

import argparse
import csv
import html
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

LABELS = {"R": "RGB", "D": "Depth", "N": "Normal"}


def report(a, b, out):
    out.mkdir(parents=True, exist_ok=True)
    left, right = [json.loads((p / "metrics.json").read_text()) for p in (a, b)]
    for k in ["step", "dataset", "n", "nfe", "seed", "ids", "audit"]:
        if left[k] != right[k]:
            raise ValueError("Unpaired reports: " + k)
    if (left["model"], right["model"]) != ("S6-A", "S6-B"):
        raise ValueError("Expected A then B")
    d = left["dataset"]
    title = f"S6 · {d} · {left['n']} 张 · {left['step']} steps · Euler {left['nfe']}"
    page = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <style>body{max-width:1120px;margin:30px auto;padding:0 14px;color:#172f47;font:16px/1.6 system-ui}h2, a{color:#006d67}
    table{border-collapse:collapse;width:100%}th,td{padding:6px;border-bottom:1px solid #cbdadd;text-align:right}th:first-child,td:first-child{text-align:left}
    figure{margin:0}img{display:block;width:100%}.pair{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}figcaption{text-align:center}
    nav{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:2px solid #088}nav a{margin-right:15px}section{scroll-margin-top:55px}
    </style><title>"""
        + title
        + "</title><h1>"
        + title
        + "</h1>",
        "<p>A：通道拼接　 B：分开编码图像 token。差值为 B−A；括号中为按图片配对抽样的 95% bootstrap 区间。相关性是重估深度的代理指标，非人工真实感评分。</p>",
        "<p>CC12M 使用伪标签；NYUv2 法线从深度拟合。RDN 使用模型预测的深度中转。彩色深度图仅用于展示。</p>",
    ]
    tasks = list(left["metrics"])
    page.append("<nav>" + "".join(f'<a href="#{k}">{k}</a>' for k in tasks) + "</nav>")
    entries = []
    for name, p in [("A", a), ("B", b)]:
        target = out / name
        target.mkdir(exist_ok=True)
        for f in ["metrics.json", "per_image.csv"]:
            shutil.copy2(p / f, target / f)
        for f in ["experiment.json", "train.jsonl"]:
            if (p.parent.parent / f).exists():
                shutil.copy2(p.parent.parent / f, target / f)
        with (p / "per_image.csv").open() as f:
            entries.append({(r["task"], int(r["index"])): r for r in csv.DictReader(f)})
    nvis = min(left["visuals"], right["visuals"])
    rng = np.random.default_rng(43)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "metric", "A", "B", "B-A", "CI2.5", "CI97.5"])
        for k in tasks:
            page.append(
                f'<section id="{k}"><h2>'
                + " → ".join(LABELS[j] for j in k)
                + "</h2><table><tr><th>指标</th><th>A</th><th>B</th><th>B−A（95% CI）</th></tr>"
            )
            for metric, v in left["metrics"][k].items():
                w = right["metrics"][k][metric]
                diff = np.array(
                    [
                        float(entries[1][k, i][metric])
                        - float(entries[0][k, i][metric])
                        for i in range(left["n"])
                    ]
                )
                lo, hi = np.quantile(
                    rng.choice(diff, (1000, len(diff))).mean(1), [0.025, 0.975]
                )
                writer.writerow([k, metric, v, w, w - v, lo, hi])
                up = metric in (
                    "psnr",
                    "ssim",
                    "layout_corr",
                    "aligned_delta1_pct",
                    "within_22_5_pct",
                )
                page.append(
                    f"<tr><td>{metric} {'↑' if up else '↓'}</td><td>{v:.4f}</td><td>{w:.4f}</td><td>{w - v:+.4f} ({lo:+.4f}, {hi:+.4f})</td></tr>"
                )
            page.append("</table>")
            for i in range(nvis):
                page.append(
                    "<h4>#"
                    + html.escape(str(left["ids"][i]))
                    + '</h4><div class="pair">'
                )
                for label, src, name, mod in [
                    ("输入", a, "A", k[0]),
                    ("参考", a, "A", k[-1]),
                    ("S6-A", a, "A", k),
                    ("S6-B", b, "B", k),
                ]:
                    file = f"{i}_{mod}.png"
                    dest = out / name / file
                    shutil.copy2(src / file, dest)
                    page.append(
                        f'<figure><img loading="lazy" src="{name}/{file}"><figcaption>{label}</figcaption></figure>'
                    )
                page.append("</div>")
            page.append("</section>")
    (out / "index.html").write_text("".join(page) + "</html>", encoding="utf-8")
    with zipfile.ZipFile(
        out.with_suffix(".zip"), "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out))
    print(out / "index.html", out.with_suffix(".zip"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["a", "b", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    report(args.a, args.b, args.out)
