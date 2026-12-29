# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.6", "numpy"]
# ///
"""Installs Stem Fission into Ultimate Vocal Remover 6.

    uv run install.py <UVR folder> [vocals | 4stem | small | all]     (default: vocals)
    uv run install.py <UVR folder> code                               only the code, after a UVR update removed it
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://huggingface.co/facebook/stem-fission/resolve/ae009a93ae9a4eeecc05568b55ce9f13056ca335/"
LARGE_ENCODER = ("stem-fission-v1-Large-encoder-8045edcd.pt", "8045edcdb23bb2c459b9a8ffc6d4654a3938d0bc255d7e64f1b551ba56318269")
VOCALS = ("stem-fission-v1-Large-vocals-9b7b98a7.pt", "9b7b98a72ad7f755ece33f4487fbeaedb1675a5706ea5548097a0d4332ce6331")
DRUMS = ("stem-fission-v1-Large-drums-d6cba0a7.pt", "d6cba0a7d0a549e09a0ade99a0e9678b76b4d3e05b6840b868324fe23a35fac2")
BASS = ("stem-fission-v1-Large-bass-ebeedc44.pt", "ebeedc44bbda1b64a4640c20b218326ae4bb34ce2ac99e070b604f1d72b54f5d")
SMALL_ENCODER = ("stem-fission-v1-Small-encoder-da2aaa09.pt", "da2aaa09c546e89a4cb7329797e0dc8c7430befb42652e62fe184f6b71b3ceee")
SMALL = ("stem-fission-v1-Small-separator-967e9642.pt", "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3")
MODELS = {                                              # the separators in the order the network expects
    "vocals": ("stem_fission_v1_large_vocals", LARGE_ENCODER, (VOCALS,)),
    "4stem": ("stem_fission_v1_large_4stem", LARGE_ENCODER, (VOCALS, DRUMS, BASS)),
    "small": ("stem_fission_v1_small", SMALL_ENCODER, (SMALL,)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def fetch(folder: Path, name: str, expected: str) -> Path:
    path = folder / name
    if path.is_file() and sha256(path) == expected:
        return path
    print("downloading", name, flush=True)
    part = path.with_name(name + ".part")
    with urllib.request.urlopen(URL + name) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f, 1 << 22)
    if sha256(part) != expected:
        sys.exit(f"{name} did not download correctly (wrong checksum). Run the installer again.")
    os.replace(part, path)
    return path


def install_code(uvr: Path) -> None:
    for source in sorted((HERE / "uvr6").rglob("*")):
        if source.is_file() and "__pycache__" not in source.parts:
            target = uvr / source.relative_to(HERE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    print("code installed in", uvr / "uvr6")


def install_model(uvr: Path, downloads: Path, name: str, encoder, separators) -> None:
    import torch

    parts = [("encoder.", fetch(downloads, *encoder))]
    parts += [(f"separators.{i}.", fetch(downloads, *file)) for i, file in enumerate(separators)]
    print("merging", name, flush=True)
    state = {}
    for prefix, path in parts:
        for key, value in torch.load(path, map_location="cpu", weights_only=True, mmap=True).items():
            state[prefix + key] = value.half().contiguous().clone()
    folder = uvr / "models" / "MDX_Net_Models"
    target, temporary = folder / f"{name}.ckpt", folder / f"{name}.tmp"
    torch.save(state, temporary)
    os.replace(temporary, target)

    with open(target, "rb") as f:                       # UVR's model hash: the md5 of the last 10000 KiB
        f.seek(max(0, target.stat().st_size - 10000 * 1024))
        digest = hashlib.md5(f.read()).hexdigest()
    data = folder / "model_data"
    (data / "mdx_c_configs").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "configs" / f"{name}.yaml", data / "mdx_c_configs" / f"{name}.yaml")
    entry = {"config_yaml": f"{name}.yaml", "model_type": "StemFission", "is_roformer": False, "is_karaoke": False}
    (data / f"{digest}.json").write_text(json.dumps(entry, indent=4), encoding="utf-8")
    print("installed", target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Installs Stem Fission into Ultimate Vocal Remover 6.")
    parser.add_argument("uvr", type=Path, help="the folder UVR 6 is installed in")
    parser.add_argument("what", nargs="?", default="vocals", choices=[*MODELS, "all", "code"])
    args = parser.parse_args()
    if not (args.uvr / "uvr6" / "archs" / "variants").is_dir() or not (args.uvr / "models" / "MDX_Net_Models").is_dir():
        sys.exit(f"{args.uvr} is not a UVR 6 folder (it should contain uvr6 and models).")
    install_code(args.uvr)
    if args.what == "code":
        return
    downloads = HERE / "downloads"
    downloads.mkdir(exist_ok=True)
    for key in MODELS if args.what == "all" else [args.what]:
        install_model(args.uvr, downloads, *MODELS[key])
    print(f"Done. Restart UVR and look under MDX-Net. You can delete {downloads} now.")


if __name__ == "__main__":
    main()
