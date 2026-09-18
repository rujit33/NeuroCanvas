"""Dataset loaders for the PoC — no torchvision dependency.

Sources:
  - synthetic : random images, zero setup (default, for first Train click)
  - mnist     : downloads raw IDX files once, caches in ./data/mnist
  - imagefolder: <dataset_path>/<class_name>/*.png|jpg|jpeg|bmp, PIL-resized
"""
from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

DATA_DIR = Path(__file__).parent / "data"
MNIST_URLS = {
    "train_images": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
}


def _download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    tmp = dest.with_suffix(".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad magic {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad magic {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8)


def _mnist_tensors(image_size: int) -> Tuple[TensorDataset, TensorDataset]:
    d = DATA_DIR / "mnist"
    for k, url in MNIST_URLS.items():
        _download(url, d / f"{k}.gz")
    Xtr = _read_idx_images(d / "train_images.gz").astype(np.float32) / 255.0
    ytr = _read_idx_labels(d / "train_labels.gz")
    Xte = _read_idx_images(d / "test_images.gz").astype(np.float32) / 255.0
    yte = _read_idx_labels(d / "test_labels.gz")

    def prep(X: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(X).unsqueeze(1)  # N,1,28,28
        if image_size != 28:
            t = torch.nn.functional.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)
        return t

    return (
        TensorDataset(prep(Xtr), torch.from_numpy(ytr).long()),
        TensorDataset(prep(Xte), torch.from_numpy(yte).long()),
    )


def _synthetic(n: int, channels: int, image_size: int, num_classes: int) -> TensorDataset:
    X = torch.randn(n, channels, image_size, image_size)
    # Learnable pattern so loss visibly drops: label from mean pixel sign bins
    s = X.mean(dim=(1, 2, 3))
    y = ((s - s.min()) / (s.max() - s.min() + 1e-6) * num_classes).long().clamp(0, num_classes - 1)
    return TensorDataset(X, y)


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
# Folder names accepted as the held-out split beside train/.
VAL_DIR_NAMES = ("val", "valid", "validation", "test")


def _class_dirs(d: Path) -> List[Path]:
    return sorted([p for p in d.iterdir() if p.is_dir()], key=lambda p: p.name) if d.is_dir() else []


def _has_class_subfolders(d: Path) -> bool:
    return bool(_class_dirs(d))


def _split_layout(root: Path) -> Optional[Tuple[Path, Optional[Path]]]:
    """(train_dir, held-out dir or None) when the folder uses a train/<split> layout.

    The held-out folder is any of VAL_DIR_NAMES: a train/ + test/ dataset used
    to fall through to the flat branch, which then read the two split folders
    themselves as the class list.
    """
    tr = root / "train"
    if not _has_class_subfolders(tr):
        return None
    for name in VAL_DIR_NAMES:
        va = root / name
        if _has_class_subfolders(va):
            return tr, va
    return tr, None


class ImageFolderDataset(Dataset):
    """Lazy <root>/<class>/*.png reader.

    Images are decoded in __getitem__ rather than stacked up front, so a folder
    larger than RAM still trains. `classes` pins the label index: train and the
    held-out split must share one mapping, or val labels point at the wrong
    classes and the reported accuracy is meaningless.
    """

    def __init__(self, root: Path, image_size: int, grayscale: bool,
                 classes: Optional[Sequence[str]] = None):
        if not HAS_PIL:
            raise RuntimeError("Pillow is required for imagefolder datasets (pip install pillow)")
        root = Path(root).expanduser()
        if not root.is_dir():
            raise ValueError(f"dataset_path is not a directory: {root}")
        dirs = _class_dirs(root)
        if not dirs:
            raise ValueError(f"No class subfolders found in {root}. Expected <path>/<class>/*.png")
        self.classes: List[str] = list(classes) if classes is not None else [d.name for d in dirs]
        idx = {name: i for i, name in enumerate(self.classes)}
        self.image_size = image_size
        self.grayscale = grayscale
        self.samples: List[Tuple[Path, int]] = []
        for d in dirs:
            if d.name not in idx:
                continue  # class not in the pinned mapping
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in IMG_EXTS:
                    self.samples.append((f, idx[d.name]))
        if not self.samples:
            raise ValueError(f"No images found under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        with Image.open(path) as img:
            img = img.convert("L" if self.grayscale else "RGB").resize(
                (self.image_size, self.image_size))
            arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr[None, ...] if arr.ndim == 2 else arr.transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(arr)), label


def _imagefolder(path, image_size: int, grayscale: bool,
                 classes: Optional[Sequence[str]] = None) -> ImageFolderDataset:
    return ImageFolderDataset(Path(path), image_size, grayscale, classes)


def get_dataloaders(
    dataset: str,
    dataset_path: str,
    image_size: int,
    batch_size: int,
    in_channels: int,
    num_classes: int,
) -> Tuple[DataLoader, DataLoader, Dict]:
    dataset = (dataset or "synthetic").lower()
    if dataset == "mnist":
        try:
            train_ds, val_ds = _mnist_tensors(image_size)
            info = {"source": "mnist", "train_n": len(train_ds), "val_n": len(val_ds)}
        except Exception as e:
            train_ds = _synthetic(2000, 1, image_size, 10)
            val_ds = _synthetic(500, 1, image_size, 10)
            info = {"source": f"synthetic-mnist-fallback ({e})", "train_n": len(train_ds), "val_n": len(val_ds)}
    elif dataset == "imagefolder":
        gray = in_channels == 1
        root = Path(dataset_path).expanduser()
        layout = _split_layout(root)
        if layout and layout[1] is not None:
            tr, va = layout
            train_classes = [p.name for p in _class_dirs(tr)]
            extra = sorted({p.name for p in _class_dirs(va)} - set(train_classes))
            if extra:
                raise ValueError(
                    f"{va.name}/ has class folder(s) missing from train/: "
                    f"{', '.join(extra)} - both splits must use the same classes")
            # one label index for both splits, taken from train/
            train_ds = _imagefolder(tr, image_size, gray, classes=train_classes)
            val_ds = _imagefolder(va, image_size, gray, classes=train_classes)
            src = f"imagefolder:{dataset_path} (train/{va.name})"
        else:
            base = layout[0] if layout else root
            full = _imagefolder(base, image_size, gray)
            if len(full) < 2:
                raise ValueError(f"Need at least 2 images under {base} to make a split")
            n_val = max(1, int(0.2 * len(full)))
            train_ds, val_ds = random_split(full, [len(full) - n_val, n_val])
            src = f"imagefolder:{dataset_path} (80/20 split)"
        info = {"source": src, "train_n": len(train_ds), "val_n": len(val_ds)}
    else:  # synthetic demo
        train_ds = _synthetic(2000, in_channels, image_size, num_classes)
        val_ds = _synthetic(500, in_channels, image_size, num_classes)
        info = {"source": "synthetic", "train_n": len(train_ds), "val_n": len(val_ds)}

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=max(256, batch_size), shuffle=False)
    return train_loader, val_loader, info


def list_uploads() -> list:
    up = DATA_DIR / "uploads"
    if not up.is_dir():
        return []
    return [str(p) for p in sorted(up.iterdir())]


def _canon_kind(t: str) -> str:
    t = (t or "").lower()
    return {"cnn": "conv", "classifier": "linear"}.get(t, t)


def _explicit_num_classes(ordered_nodes) -> int:
    """Frontend contract: input params num_classes, else last Linear out_features."""
    try:
        for n in ordered_nodes or []:
            if (getattr(n, "type", "") or "").lower() == "input":
                v = int((getattr(n, "params", {}) or {}).get("num_classes", 0))
                if v > 0:
                    return v
    except (TypeError, ValueError):
        pass
    try:
        legacy = [n for n in ordered_nodes if (getattr(n, "type", "") or "").lower() == "classifier"]
        if legacy:
            v = int((getattr(legacy[-1], "params", {}) or {}).get("num_classes", 0))
            if v > 0:
                return v
        linears = [n for n in ordered_nodes if _canon_kind(getattr(n, "type", "")) == "linear"]
        if linears:
            return int((getattr(linears[-1], "params", {}) or {}).get("out_features", 0))
    except (TypeError, ValueError):
        pass
    return 0


def resolve_num_classes(dataset: str, dataset_path: str, ordered_nodes) -> int:
    """Figure out class count before building: mnist=10, imagefolder=folder
    count (truth when the folder exists), else explicit input num_classes,
    else out_features of the last linear block. Never raises for a missing
    imagefolder dir when a fallback number exists (export leniency)."""
    dataset = (dataset or "synthetic").lower()
    if dataset == "mnist":
        return 10
    if dataset == "imagefolder":
        sp = str(dataset_path or "").strip()
        if sp:
            root = Path(sp).expanduser()
            layout = _split_layout(root)
            if layout:
                root = layout[0]  # ponytail: split layout, count classes from train
            classes = _class_dirs(root)
            if classes:
                return len(classes)
        else:
            root = Path(sp)
        # ponytail: export leniency — folder wins when present, else explicit num_classes
        nc = _explicit_num_classes(ordered_nodes)
        if nc > 0:
            return nc
        raise ValueError(f"dataset_path is not a directory: {root}")
    # synthetic demo: classes defined by the architecture itself
    legacy = [n for n in ordered_nodes if (n.type or "").lower() == "classifier"]
    linears = [n for n in ordered_nodes if _canon_kind(n.type) == "linear"]
    if legacy:
        return int(legacy[-1].params.get("num_classes", 10))
    if not linears:
        raise ValueError("Synthetic demo needs a Linear block (it defines the class count)")
    return int(linears[-1].params.get("out_features", 10))
