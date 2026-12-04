"""Build-time guard: fail unless both ViT checkpoints are real safetensors files (not Git LFS pointers, missing or truncated).

Standard library only, reads just the file header. Run: python scripts/check_model_weights.py [--root DIR] [--min-bytes N]
Exit code 0 = both checkpoints look complete; 1 = at least one problem (printed).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

CHECKPOINTS = ("models/vit_phyllotaxy_4class/model.safetensors", "models/vit_phyllotaxy/model.safetensors")
MIN_BYTES = 50_000_000          # the real ViT-B/16 files are about 343 MB
LFS_PREFIX = b"version https://git-lfs.github.com/spec/"


def problem(path: Path, min_bytes: int = MIN_BYTES):
    """Return a description of what is wrong with one checkpoint, or None if it looks complete."""
    if not path.is_file():
        return "missing"
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(len(LFS_PREFIX))
        if head == LFS_PREFIX:
            return f"is a Git LFS pointer file ({size} bytes), not the model weights"
        if size < max(min_bytes, 8):
            return f"is too small ({size} bytes; expected at least {min_bytes})"
        f.seek(0)
        (n,) = struct.unpack("<Q", f.read(8))
        if not 2 <= n <= min(size - 8, 100_000_000):
            return "is not a valid safetensors file (bad header length)"
        try:
            header = json.loads(f.read(n))
            end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            return "is not a valid safetensors file (unreadable header)"
    if 8 + n + end != size:
        return f"is truncated or corrupt (header expects {8 + n + end} bytes, file has {size})"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=Path(__file__).resolve().parent.parent, type=Path)
    ap.add_argument("--min-bytes", default=MIN_BYTES, type=int)
    a = ap.parse_args(argv)
    bad = [(rel, p) for rel in CHECKPOINTS if (p := problem(a.root / rel, a.min_bytes))]
    if not bad:
        print(f"model weights OK: {len(CHECKPOINTS)} complete safetensors checkpoints")
        return 0
    for rel, p in bad:
        print(f"ERROR: {rel} {p}", file=sys.stderr)
    print("Build stopped: the model checkpoints are not usable. Enable Git LFS for the build (Vercel: Project Settings > Git > "
          "Git Large File Storage, then redeploy) or run `git lfs pull` locally.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
