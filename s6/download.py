"""Download only requested assets. HF authorization is read by huggingface_hub."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from .data import ROOT, read, require, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["models", "cc12m"])
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    if args.what == "models":
        snapshot_download(
            repo_id="stabilityai/stable-diffusion-3.5-medium",
            local_dir=args.root / "sd35",
            allow_patterns=[
                "transformer/*",
                "vae/*",
                "text_encoder/*",
                "text_encoder_2/*",
                "text_encoder_3/*",
                "tokenizer/*",
                "tokenizer_2/*",
                "model_index.json",
            ],
            ignore_patterns=["*.fp16.*", "*.bf16.*", "*.bin", "*.onnx"],
        )
        snapshot_download(
            repo_id="depth-anything/Depth-Anything-V2-Base-hf",
            local_dir=args.root / "dav2",
            allow_patterns=["*.json", "*.safetensors"],
        )
        import lpips

        lpips.LPIPS(net="alex", verbose=False)
    else:
        lock = read(ROOT / "splits/cc12m.lock.json")
        for k, (name, size, digest) in enumerate(lock["items"]):
            f = args.root / name
            if not f.exists():
                hf_hub_download(
                    repo_id="epfl-vilab-modus/MODUS-15Modality",
                    repo_type="dataset",
                    revision=lock["revision"],
                    filename=name,
                    local_dir=args.root,
                )
            require(f.stat().st_size == size and sha(f) == digest, f"Mismatch: {f}")
            print(k + 1, "/", len(lock["items"]), name, flush=True)


if __name__ == "__main__":
    main()
