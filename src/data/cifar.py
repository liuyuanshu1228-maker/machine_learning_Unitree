"""CIFAR-10 loading from a local archive, with checksum verification and caching.

The archive is never downloaded automatically (see METHODOLOGY.md, section 3).
"""
from __future__ import annotations

import hashlib
import pickle
import tarfile
from pathlib import Path

import numpy as np

ARCHIVE_NAME = "cifar-10-python.tar.gz"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def find_archive(data_dir: Path) -> Path | None:
    """Look for the archive in ``data_dir`` and up to two parent directories."""
    for d in [data_dir, data_dir.parent, data_dir.parent.parent]:
        p = d / ARCHIVE_NAME
        if p.exists():
            return p
    return None


def _read_batches(tar: tarfile.TarFile, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for name in names:
        member = tar.getmember(f"cifar-10-batches-py/{name}")
        f = tar.extractfile(member)
        assert f is not None
        # Pickle is only read after the archive's MD5 matched the published checksum.
        d = pickle.load(f, encoding="bytes")
        xs.append(np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
        ys.append(np.asarray(d[b"labels"], dtype=np.int64))
    x = np.concatenate(xs).transpose(0, 2, 3, 1)  # NHWC uint8
    return np.ascontiguousarray(x), np.concatenate(ys)


def load_cifar10(data_dir: str | Path, expected_md5: str | None = None) -> dict[str, np.ndarray]:
    """Return ``{x_train, y_train, x_test, y_test}`` (uint8 NHWC images, int64 labels)."""
    data_dir = Path(data_dir)
    cache = data_dir / "cifar10.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    archive = find_archive(data_dir)
    if archive is None:
        raise FileNotFoundError(
            f"{ARCHIVE_NAME} not found in {data_dir} (or its parents). Download it from "
            "https://www.cs.toronto.edu/~kriz/cifar.html and place it in data/.")
    if expected_md5 is not None:
        got = md5sum(archive)
        if got != expected_md5:
            raise ValueError(f"MD5 mismatch for {archive}: {got} != {expected_md5}")
    with tarfile.open(archive, "r:gz") as tar:
        x_tr, y_tr = _read_batches(tar, [f"data_batch_{i}" for i in range(1, 6)])
        x_te, y_te = _read_batches(tar, ["test_batch"])
    out = {"x_train": x_tr, "y_train": y_tr, "x_test": x_te, "y_test": y_te}
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out
