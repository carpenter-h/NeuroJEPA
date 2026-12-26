"""Download and verify the pinned GeoNIRS encoder from Braindecode."""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

REVISION = "12dd709593b035f8510d90fdb4a19df6a1d5a9c8"
BRAINDECODE = "32850d0bfb80049a55ed4c7d76c7cbd4947d5cda"
SOURCE_SHA256 = "dfc186600b1369a508d2e628dec9c6850b221e9a45c46928747dd1512f03e5a6"
MODEL = "https://huggingface.co/braindecode/geonirs-base-pretrained"
HASHES = {
    "config.json": "d3254e64e487566cd1f33fc3fe833973ddd08201066ca11e6329d1ea4ba7e0e5",
    "model.safetensors": "b60b1a7851ee762881ca4d0467a52c4383c9fa38642e28e0138d541df50dbb63",
}


def verify(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"GeoNIRS SHA256 mismatch for {path}")


def provenance():
    return {
        "model": MODEL,
        "revision": REVISION,
        "braindecode": BRAINDECODE,
        "sha256": HASHES,
        "source_sha256": SOURCE_SHA256,
        "encoder_keys": 211,
        "license": "other (no upstream licence identified by model card)",
    }


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in HASHES.items():
        path = folder / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                partial = Path(tmp) / name
                url = f"{MODEL}/resolve/{REVISION}/{name}"
                with (
                    urllib.request.urlopen(url, timeout=120) as src,
                    partial.open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
                verify(partial, digest)
                partial.replace(path)
        verify(path, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    download(args.folder)
    print(json.dumps(provenance(), indent=2))
