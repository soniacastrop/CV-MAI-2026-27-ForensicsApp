"""Set 11.1: semantic segmentation of hospital meal trays with a small U-Net (PyTorch).

* **Train a model and save** on the *Tray Food Segmentation* dataset (``XTrain``/``yTrain``, ``XTest``/``yTest``),
  either as in the reference notebook (binary: food vs. not food) or with all 43 classes;
* **Load a model and test**: original image, segmentation mask and overlay (+ ground truth and Dice when the
  ``yTest`` / ``yTrain`` mask of the image exists), on one image or on a whole folder.

The U-Net, the Dice coefficient and the BCE + soft-Dice loss follow ``unet_tray_food_segmentation.ipynb``.
PyTorch is imported lazily so the app starts quickly without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import random
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Patch
import numpy as np
from PIL import Image, UnidentifiedImageError

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .cnn_classification import IMAGE_FILETYPES, PROJECT_ROOT
from .dialog_fields import read_number, spin_row
from .eigenfaces import figure_to_image
from .progress import ProgressPopup

CATEGORY = "Set 11: Segmentation (UNet)"

DEFAULT_SET11_DIR = PROJECT_ROOT / "models" / "set11"
DEFAULT_MODEL_PATH = DEFAULT_SET11_DIR / "unet_tray_food.pt"
DEFAULT_TRAY_DIR = PROJECT_ROOT / "datasets" / "TrayDataset"
DEFAULT_TEST_DIR = DEFAULT_TRAY_DIR / "XTest"
MODEL_FILETYPES = [("PyTorch U-Net checkpoint", "*.pt *.pth"), ("All files", "*.*")]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CHECKPOINT_FORMAT = "forensics-unet-v1"

CLASS_NAMES = (
    "background", "tray", "cutlery", "form", "straw", "meatball", "beef", "roastlamb",
    "beeftomatocasserole", "ham", "bean", "cucumber", "leaf", "tomato", "boiledrice",
    "beefmexicanmeatballs", "spinachandpumpkinrisotto", "bakedfish", "gravy", "zucchini",
    "carrot", "broccoli", "pumpkin", "celery", "sandwich", "sidesalad", "tartaresauce",
    "jacketpotato", "creamedpotato", "bread", "margarine", "soup", "apple", "cannedfruit",
    "milk", "vanillayogurt", "jelly", "custard", "lemonsponge", "juice", "applejuice",
    "orangejuice", "water",
)
FIRST_FOOD = 5  # 'meatball': classes 0-4 (background, tray, cutlery, form, straw) are "not food"

TASKS = {
    "binary": "Food vs. not food — 2 classes (as in the notebook)",
    "multiclass": "All 43 classes (background, tray, cutlery, each food…)",
}
TASK_CLASS_NAMES = {"binary": ("not food", "food"), "multiclass": CLASS_NAMES}

EPOCH_RANGE = (1, 200)
BATCH_RANGE = (1, 128)
LR_RANGE = (1e-5, 1.0)
MAX_IMAGES_RANGE = (0, 100_000)  # 0 = all
VAL_RANGE = (0.05, 0.5)
THRESHOLD_RANGE = (0.01, 0.99)
ALPHA_RANGE = (0.0, 1.0)
ROWS_RANGE = (1, 12)

_MODEL_CACHE: dict[tuple[str, float], SegmentationModel] = {}


# ---------------------------------------------------------------- dataset


def find_dir(root: Path, name: str) -> Path:
    """The first sub-folder called ``name`` anywhere inside ``root`` (``root`` itself counts)."""
    root = Path(root)
    if root.name == name and root.is_dir():
        return root
    for p in sorted(root.rglob(name)):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"No folder called {name} inside {root}")


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def pair_files(img_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    """Match each image with its mask by file name (without extension)."""
    masks = {p.stem: p for p in list_images(mask_dir)}
    return [(p, masks[p.stem]) for p in list_images(img_dir) if p.stem in masks]


def tray_splits(root: Path) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """``(train_pairs, test_pairs)`` of a Tray Food Segmentation folder."""
    train = pair_files(find_dir(root, "XTrain"), find_dir(root, "yTrain"))
    try:
        test = pair_files(find_dir(root, "XTest"), find_dir(root, "yTest"))
    except FileNotFoundError:
        test = []
    if not train:
        raise ValueError(f"No image/mask pairs found in {root} (expected XTrain/ and yTrain/ with matching names).")
    return train, test


def read_mask(path: Path) -> np.ndarray:
    """Class-index mask; some masks are stored with 3 identical channels."""
    m = np.array(Image.open(path))
    return m[..., 0] if m.ndim == 3 else m


def mask_path_for(image_path: Path) -> Path | None:
    """``.../XTest/<name>.jpg`` → ``.../yTest/<name>.png`` (same for XTrain/yTrain); ``None`` if absent."""
    image_path = Path(image_path)
    folder = image_path.parent
    if not folder.name.startswith("X"):
        return None
    mask_dir = folder.parent / ("y" + folder.name[1:])
    if not mask_dir.is_dir():
        return None
    for ext in (".png", ".PNG", ".bmp", ".tif", ".tiff"):
        candidate = mask_dir / f"{image_path.stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def to_target(mask: np.ndarray, task: str) -> np.ndarray:
    """Dataset mask (43 class indices) → training target of ``task``."""
    if task == "binary":
        return (mask >= FIRST_FOOD).astype(np.uint8)
    return np.clip(mask, 0, len(CLASS_NAMES) - 1).astype(np.uint8)


def load_pairs(pairs: list[tuple[Path, Path]], size: tuple[int, int], task: str) -> tuple[np.ndarray, np.ndarray]:
    """Images resized to ``size = (H, W)`` (bilinear) and their targets (NEAREST: no invented class values)."""
    h, w = size
    X = np.zeros((len(pairs), h, w, 3), dtype=np.uint8)
    Y = np.zeros((len(pairs), h, w), dtype=np.uint8)
    for i, (ip, mp) in enumerate(pairs):
        with Image.open(ip) as im:
            X[i] = np.array(im.convert("RGB").resize((w, h), Image.BILINEAR))
        Y[i] = np.array(Image.fromarray(read_mask(mp)).resize((w, h), Image.NEAREST))
    return X, to_target(Y, task)


def open_rgb(path: Path) -> Image.Image:
    try:
        with Image.open(path) as opened:
            return opened.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Could not open image {path}: {exc}") from exc


# ---------------------------------------------------------------- model (PyTorch, imported lazily)


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for the Set 11 tools. Install it with: pip install torch") from exc
    return torch


def build_unet(in_ch: int = 3, out_ch: int = 1, base: int = 16) -> Any:
    """The notebook's U-Net: 3 down-sampling stages + bottleneck, skip connections, 1×1 head (logits)."""
    torch = _torch()
    nn = torch.nn

    def conv_block(cin: int, cout: int) -> Any:
        # Two 3x3 convolutions, each followed by BatchNorm and ReLU
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    class UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
            self.enc1, self.enc2, self.enc3 = conv_block(in_ch, c1), conv_block(c1, c2), conv_block(c2, c3)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = conv_block(c3, c4)
            self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), conv_block(c3 * 2, c3)
            self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), conv_block(c2 * 2, c2)
            self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), conv_block(c1 * 2, c1)
            self.head = nn.Conv2d(c1, out_ch, 1)

        def forward(self, x: Any) -> Any:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            b = self.bottleneck(self.pool(e3))
            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    return UNet()


def output_channels(task: str) -> int:
    return 1 if task == "binary" else len(CLASS_NAMES)


def dice_coef(pred: Any, target: Any, eps: float = 1e-6) -> Any:
    """Dice = 2|P∩G| / (|P|+|G|) per image (and per channel) for tensors (B, C, H, W) in [0, 1] → (B, C)."""
    inter = (pred * target).sum(dim=(2, 3))
    total = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return (2 * inter + eps) / (total + eps)


def loss_fn(logits: Any, target: Any, task: str) -> Any:
    """Binary: BCE + (1 − soft Dice) as in the notebook. Multi-class: cross-entropy + (1 − mean soft Dice)."""
    torch = _torch()
    F = torch.nn.functional
    if task == "binary":
        target = target.float().unsqueeze(1)
        soft_dice = dice_coef(torch.sigmoid(logits), target).mean()
        return F.binary_cross_entropy_with_logits(logits, target) + (1 - soft_dice)
    target = target.long()
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    present = one_hot.sum(dim=(0, 2, 3)) > 0  # only the classes that appear in this batch
    soft_dice = dice_coef(probs, one_hot).mean(dim=0)[present].mean()
    return F.cross_entropy(logits, target) + (1 - soft_dice)


def logits_to_labels(logits: Any, task: str, threshold: float = 0.5) -> Any:
    """(B, C, H, W) logits → (B, H, W) integer label maps."""
    torch = _torch()
    if task == "binary":
        return (torch.sigmoid(logits[:, 0]) > threshold).long()
    return logits.argmax(dim=1)


def dice_score(pred: np.ndarray, gt: np.ndarray, task: str) -> float:
    """Hard Dice of one label map: food Dice (binary) or mean Dice over the non-background classes present."""
    if task == "binary":
        p, g = pred == 1, gt == 1
        denom = p.sum() + g.sum()
        return 1.0 if denom == 0 else float(2 * (p & g).sum() / denom)
    scores = per_class_dice(pred, gt)
    return float(np.mean(list(scores.values()))) if scores else 1.0


def per_class_dice(pred: np.ndarray, gt: np.ndarray, skip_background: bool = True) -> dict[int, float]:
    """``{class: Dice}`` for every class present in the prediction or the ground truth."""
    classes = np.union1d(np.unique(pred), np.unique(gt))
    out: dict[int, float] = {}
    for c in classes:
        if skip_background and c == 0:
            continue
        p, g = pred == c, gt == c
        out[int(c)] = float(2 * (p & g).sum() / (p.sum() + g.sum()))
    return out


def iou_from_dice(dice: float) -> float:
    """Jaccard index from Dice: IoU = D / (2 − D)."""
    return dice / (2 - dice)


# ---------------------------------------------------------------- training


@dataclass(frozen=True)
class TrainSettings:
    dataset_dir: str = str(DEFAULT_TRAY_DIR)
    output_path: str = str(DEFAULT_MODEL_PATH)
    task: str = "binary"
    epochs: int = 10
    batch_size: int = 16
    lr: float = 1e-3
    height: int = 128  # must be divisible by 8 (the U-Net down-samples 3 times)
    width: int = 208
    base: int = 16
    val_fraction: float = 0.15
    max_images: int = 0  # 0 = use every training image
    augment: bool = True
    seed: int = 42


class UNetTrainer:
    """Trains the U-Net one batch at a time so the UI can show progress; keeps the best-validation weights."""

    def __init__(self, settings: TrainSettings, X: np.ndarray, Y: np.ndarray,
                 X_test: np.ndarray | None = None, Y_test: np.ndarray | None = None) -> None:
        torch = _torch()
        self.torch = torch
        self.settings = settings
        random.seed(settings.seed)
        np.random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(settings.seed)
        idx = rng.permutation(len(X))
        n_val = max(1, int(round(settings.val_fraction * len(idx)))) if len(idx) > 1 else 0
        self.val_idx, self.train_idx = idx[:n_val], idx[n_val:]
        self.X, self.Y = X, Y
        self.X_test, self.Y_test = X_test, Y_test
        self.rng = rng
        self.model = build_unet(out_ch=output_channels(settings.task), base=settings.base).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=settings.lr)
        self.history: dict[str, list[float]] = {"train_loss": [], "val_dice": []}
        self.best_dice, self.best_epoch, self.best_state = -1.0, 0, None
        self._order = np.array([], dtype=int)
        self._running, self._seen = 0.0, 0

    @property
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    @property
    def batches_per_epoch(self) -> int:
        return max(1, -(-len(self.train_idx) // self.settings.batch_size))

    def _to_tensors(self, X: np.ndarray, Y: np.ndarray) -> tuple[Any, Any]:
        x = self.torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255.0)
        y = self.torch.from_numpy(Y.astype(np.int64))
        return x.to(self.device), y.to(self.device)

    def train_batch(self, batch: int) -> float:
        """Batch ``batch`` of the current epoch (a new shuffle starts at batch 0)."""
        if batch == 0:
            self._order = self.rng.permutation(self.train_idx)
            self._running, self._seen = 0.0, 0
            self.model.train()
        bs = self.settings.batch_size
        ids = self._order[batch * bs:(batch + 1) * bs]
        x, y = self._to_tensors(self.X[ids], self.Y[ids])
        if self.settings.augment and random.random() < 0.5:  # horizontal flip of image AND mask
            x, y = x.flip(-1), y.flip(-1)
        self.optimizer.zero_grad()
        loss = loss_fn(self.model(x), y, self.settings.task)
        loss.backward()
        self.optimizer.step()
        self._running += loss.item() * len(ids)
        self._seen += len(ids)
        return float(loss.item())

    def end_epoch(self) -> tuple[float, float]:
        """Record the epoch's mean loss and validation Dice; keep the weights if they are the best so far."""
        train_loss = self._running / max(self._seen, 1)
        val_ids = self.val_idx if len(self.val_idx) else self.train_idx
        val_dice = float(np.mean(self.evaluate(self.X[val_ids], self.Y[val_ids])))
        self.history["train_loss"].append(train_loss)
        self.history["val_dice"].append(val_dice)
        if val_dice > self.best_dice:
            self.best_dice, self.best_epoch = val_dice, len(self.history["val_dice"])
            self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        return train_loss, val_dice

    def predict_labels(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        self.model.eval()
        out = []
        with self.torch.no_grad():
            for s in range(0, len(X), 32):
                x = self.torch.from_numpy(X[s:s + 32]).permute(0, 3, 1, 2).float().div(255.0).to(self.device)
                out.append(logits_to_labels(self.model(x), self.settings.task, threshold).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0,) + X.shape[1:3], dtype=np.int64)

    def evaluate(self, X: np.ndarray, Y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Hard Dice of every image."""
        preds = self.predict_labels(X, threshold)
        return np.array([dice_score(p, g, self.settings.task) for p, g in zip(preds, Y)])

    def restore_best(self) -> None:
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

    def checkpoint(self, test_dice: np.ndarray | None = None, dataset: str = "") -> dict[str, Any]:
        s = self.settings
        return {
            "format": CHECKPOINT_FORMAT,
            "architecture": "U-Net (3 down / 3 up stages, BatchNorm, skip connections)",
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "task": s.task,
            "class_names": list(TASK_CLASS_NAMES[s.task]),
            "out_channels": output_channels(s.task),
            "base": s.base,
            "input_size": [s.height, s.width],
            "first_food_class": FIRST_FOOD,
            "dataset": dataset,
            "sample_size": {"train": int(len(self.train_idx)), "val": int(len(self.val_idx)),
                            "test": int(0 if self.X_test is None else len(self.X_test))},
            "hyperparameters": {"epochs": len(self.history["val_dice"]), "batch_size": s.batch_size, "lr": s.lr,
                                "augment": s.augment, "seed": s.seed, "optimizer": "Adam",
                                "loss": "BCE + soft Dice" if s.task == "binary" else "CE + soft Dice"},
            "parameters": self.n_parameters,
            "history": {k: [float(v) for v in vals] for k, vals in self.history.items()},
            "best_epoch": self.best_epoch,
            "best_val_dice": float(self.best_dice),
            "test_dice": None if test_dice is None or not len(test_dice) else float(np.mean(test_dice)),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }


def save_checkpoint(checkpoint: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _torch().save(checkpoint, path)
    _MODEL_CACHE.clear()  # a re-trained file must be reloaded
    return path


def train_unet(settings: TrainSettings, X: np.ndarray, Y: np.ndarray,
               X_test: np.ndarray | None = None, Y_test: np.ndarray | None = None) -> tuple[UNetTrainer, np.ndarray]:
    """Headless training loop (used by tests and scripts): returns the trainer (best weights) and test Dice."""
    trainer = UNetTrainer(settings, X, Y, X_test, Y_test)
    for _ in range(settings.epochs):
        for b in range(trainer.batches_per_epoch):
            trainer.train_batch(b)
        trainer.end_epoch()
    trainer.restore_best()
    test = trainer.evaluate(X_test, Y_test) if X_test is not None and len(X_test) else np.array([])
    return trainer, test


# ---------------------------------------------------------------- loading & inference


@dataclass
class SegmentationModel:
    """A loaded checkpoint: the network in eval mode plus its metadata."""

    net: Any
    task: str
    class_names: tuple[str, ...]
    input_size: tuple[int, int]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def load_segmentation_model(path: str | Path, *, use_cache: bool = True) -> SegmentationModel:
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_mtime if path.exists() else 0.0)
    if use_cache and key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    torch = _torch()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path.name} is not a U-Net checkpoint saved by the 'Train U-Net' tool.")
    net = build_unet(out_ch=int(ckpt["out_channels"]), base=int(ckpt["base"]))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    model = SegmentationModel(net, str(ckpt["task"]), tuple(ckpt["class_names"]),
                              (int(ckpt["input_size"][0]), int(ckpt["input_size"][1])), meta)
    if use_cache:
        _MODEL_CACHE[key] = model
    return model


def _input_tensor(model: SegmentationModel, rgb: Image.Image) -> Any:
    """RGB image → (1, 3, H, W) float tensor in [0, 1] at the model's input size."""
    h, w = model.input_size
    arr = np.array(rgb.resize((w, h), Image.BILINEAR))
    return _torch().from_numpy(arr).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def segment(model: SegmentationModel, image: Image.Image, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Label map at the image's resolution and the per-pixel confidence of the chosen label.

    The image is resized to the model's input size, the logits are upsampled back (bilinear) before the
    threshold / argmax so the mask borders stay smooth.
    """
    torch = _torch()
    F = torch.nn.functional
    rgb = image.convert("RGB")
    with torch.no_grad():
        logits = model.net(_input_tensor(model, rgb))
        logits = F.interpolate(logits, size=(rgb.height, rgb.width), mode="bilinear", align_corners=False)
        labels = logits_to_labels(logits, model.task, threshold)[0].numpy()
        if model.task == "binary":
            p = torch.sigmoid(logits[0, 0]).numpy()
            confidence = np.where(labels == 1, p, 1 - p)
        else:
            confidence = torch.softmax(logits[0], dim=0).max(dim=0).values.numpy()
    return labels.astype(np.int64), confidence.astype(np.float32)


def ground_truth_for(image_path: Path | None, size: tuple[int, int], task: str) -> np.ndarray | None:
    """Target mask of ``image_path`` (from the matching ``y*`` folder) resized to ``size = (W, H)``, or ``None``."""
    if image_path is None:
        return None
    mask_path = mask_path_for(image_path)
    if mask_path is None:
        return None
    mask = Image.fromarray(read_mask(mask_path)).resize(size, Image.NEAREST)
    return to_target(np.asarray(mask), task).astype(np.int64)


# ---------------------------------------------------------------- figures


def _label_cmap(n_classes: int) -> Any:
    return colormaps["viridis"].resampled(max(n_classes, 2))


def colorize(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Label map → RGB uint8 with the viridis colours of the slide (class 0 dark purple)."""
    colors = (_label_cmap(n_classes)(np.arange(max(n_classes, 2)))[:, :3] * 255).astype(np.uint8)
    return colors[np.clip(labels, 0, len(colors) - 1)]


def overlay(image: Image.Image, labels: np.ndarray, n_classes: int, alpha: float = 0.5) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    blended = (1 - alpha) * rgb + alpha * colorize(labels, n_classes).astype(np.float32)
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


def _legend(fig: Figure, labels: list[np.ndarray], model: SegmentationModel) -> None:
    present = np.unique(np.concatenate([l.ravel() for l in labels]))
    cmap = _label_cmap(model.n_classes)
    handles = [Patch(color=cmap(int(c)), label=model.class_names[int(c)]) for c in present
               if int(c) < model.n_classes]
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 8), fontsize=8, frameon=False)


def segmentation_figure(image: Image.Image, labels: np.ndarray, model: SegmentationModel, *,
                        gt: np.ndarray | None = None, alpha: float = 0.5, title: str = "") -> Figure:
    """Original image | segmentation mask | overlay (+ ground truth with the Dice when available)."""
    panels: list[tuple[Any, str]] = [(np.asarray(image.convert("RGB")), "Original Image")]
    if gt is not None:
        panels.append((gt, "Ground truth"))
    mask_title = "Segmentation Mask"
    if gt is not None:
        d = dice_score(labels, gt, model.task)
        mask_title += f"  (Dice = {d:.3f})"
    panels += [(labels, mask_title), (np.asarray(overlay(image, labels, model.n_classes, alpha)), "Overlayed Mask")]
    fig = Figure(figsize=(5.2 * len(panels), 4.6), layout="constrained")
    for k, (img, panel_title) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1)
        if img.ndim == 2:
            ax.imshow(img, cmap=_label_cmap(model.n_classes), vmin=0, vmax=max(model.n_classes - 1, 1),
                      interpolation="nearest")
        else:
            ax.imshow(img)
        ax.set_title(panel_title, fontsize=10)
    _legend(fig, [labels] + ([gt] if gt is not None else []), model)
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


def predictions_grid_figure(rows: list[tuple[str, Image.Image, np.ndarray | None, np.ndarray, float | None]],
                            model: SegmentationModel, alpha: float = 0.5, title: str = "") -> Figure:
    """One row per image: image | ground truth | prediction (Dice) | overlay — like the notebook's show_predictions."""
    fig = Figure(figsize=(15, 3.1 * len(rows) + 0.8), layout="constrained")
    vmax = max(model.n_classes - 1, 1)
    cmap = _label_cmap(model.n_classes)
    for r, (name, image, gt, pred, d) in enumerate(rows):
        cells = [(np.asarray(image), name[:32]),
                 (gt, "Ground truth" if gt is not None else "no ground truth"),
                 (pred, "Prediction" + ("" if d is None else f"  Dice = {d:.2f}")),
                 (np.asarray(overlay(image, pred, model.n_classes, alpha)), "Overlay")]
        for c, (img, cell_title) in enumerate(cells):
            ax = fig.add_subplot(len(rows), 4, r * 4 + c + 1)
            if img is None:
                ax.imshow(np.zeros_like(pred), cmap="gray", vmin=0, vmax=1)
            elif img.ndim == 2:
                ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            else:
                ax.imshow(img)
            ax.set_title(cell_title, fontsize=9)
            ax.axis("off")
    _legend(fig, [row[3] for row in rows] + [row[2] for row in rows if row[2] is not None], model)
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


def training_figure(history: dict[str, list[float]], best_epoch: int, test_dice: float | None) -> Figure:
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(epochs, history["train_loss"], marker="o")
    ax.set(title="Training loss", xlabel="epoch")
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(1, 2, 2)
    ax.plot(epochs, history["val_dice"], marker="o", label="validation")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch ({best_epoch})")
    if test_dice is not None:
        ax.axhline(test_dice, color="tab:green", ls=":", label=f"test Dice of best model ({test_dice:.3f})")
    ax.set(title="Dice coefficient", xlabel="epoch", ylim=(0, 1))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    return fig


def stack_figures(*figures: Figure) -> Image.Image:
    """Render figures and stack them vertically (centred) into one image."""
    images = [figure_to_image(f) for f in figures]
    width = max(i.width for i in images)
    out = Image.new("RGB", (width, sum(i.height for i in images)), "white")
    y = 0
    for i in images:
        out.paste(i, ((width - i.width) // 2, y))
        y += i.height
    return out


# ---------------------------------------------------------------- inside the U-Net: feature maps


UNET_STAGES = (
    ("enc1", "Encoder 1"), ("enc2", "Encoder 2"), ("enc3", "Encoder 3"), ("bottleneck", "Bottleneck"),
    ("dec3", "Decoder 3"), ("dec2", "Decoder 2"), ("dec1", "Decoder 1"),
)
STAGE_SHORT = {"enc1": "E1", "enc2": "E2", "enc3": "E3", "bottleneck": "B", "dec3": "D3", "dec2": "D2", "dec1": "D1"}
TOP_CHANNELS = 6


def feature_maps(model: SegmentationModel, image: Image.Image,
                 threshold: float = 0.5) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Output of every U-Net stage (``{stage: (C, h, w)}``, via forward hooks) and the label map at the input size."""
    torch = _torch()
    captured: dict[str, np.ndarray] = {}

    def hook(name: str) -> Any:
        def store(_module: Any, _inputs: Any, output: Any) -> None:
            captured[name] = output[0].detach().cpu().numpy()
        return store

    handles = [getattr(model.net, name).register_forward_hook(hook(name)) for name, _ in UNET_STAGES]
    try:
        with torch.no_grad():
            logits = model.net(_input_tensor(model, image.convert("RGB")))
    finally:
        for handle in handles:
            handle.remove()
    labels = logits_to_labels(logits, model.task, threshold)[0].numpy().astype(np.int64)
    return {name: captured[name] for name, _ in UNET_STAGES}, labels


def food_mask(labels: np.ndarray, task: str) -> np.ndarray:
    return labels >= (1 if task == "binary" else FIRST_FOOD)


def pca_rgb(act: np.ndarray) -> tuple[np.ndarray, float]:
    """(C, h, w) feature map → (h, w, 3) image of its first 3 principal components and their explained variance."""
    c, h, w = act.shape
    X = act.reshape(c, -1).T.astype(np.float64)
    X -= X.mean(axis=0)
    vals, vecs = np.linalg.eigh(X.T @ X / max(len(X) - 1, 1))
    vals, vecs = vals[::-1].clip(min=0), vecs[:, ::-1]
    k = min(3, c)
    proj = X @ vecs[:, :k]
    rgb = np.zeros((h * w, 3))
    for i in range(k):
        p = proj[:, i]
        if -p.min() > p.max():  # the sign of a component is arbitrary: make the strong responses bright
            p = -p
        lo, hi = np.percentile(p, (1, 99))
        if hi > lo:
            rgb[:, i] = np.clip((p - lo) / (hi - lo), 0, 1)
    total = vals.sum()
    return rgb.reshape(h, w, 3), float(vals[:k].sum() / total) if total > 0 else 0.0


def _resize_nearest(labels: np.ndarray, h: int, w: int) -> np.ndarray:
    return np.asarray(Image.fromarray(labels.astype(np.uint8)).resize((w, h), Image.NEAREST))


def channel_alignment(act: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """|Pearson r| of every channel with the binary ``mask`` (resized to the channel resolution); NaN if flat."""
    c, h, w = act.shape
    m = _resize_nearest(mask, h, w).ravel().astype(np.float64)
    if m.std() == 0:
        return np.full(c, np.nan)
    Xc = act.reshape(c, -1).astype(np.float64)
    Xc -= Xc.mean(axis=1, keepdims=True)
    mc = m - m.mean()
    denom = np.sqrt((Xc ** 2).sum(axis=1) * (mc ** 2).sum())
    r = np.abs(Xc @ mc) / np.where(denom > 0, denom, 1)
    return np.where(denom > 0, r, 0.0)


@dataclass(frozen=True)
class StageSummary:
    name: str
    label: str
    channels: int
    size: tuple[int, int]
    pca: np.ndarray
    pca_variance: float
    alignment: np.ndarray  # |r| of each channel with the predicted food mask
    top: np.ndarray  # most active channels (largest spatial std)

    @property
    def best_alignment(self) -> float:
        return float(np.nanmax(self.alignment)) if np.isfinite(self.alignment).any() else float("nan")


def summarize_stages(maps: dict[str, np.ndarray], labels: np.ndarray, task: str) -> list[StageSummary]:
    food = food_mask(labels, task)
    out = []
    for name, label in UNET_STAGES:
        act = maps[name]
        rgb, ratio = pca_rgb(act)
        top = np.argsort(-act.reshape(act.shape[0], -1).std(axis=1))[:TOP_CHANNELS]
        out.append(StageSummary(name, label, act.shape[0], act.shape[1:], rgb, ratio,
                                channel_alignment(act, food), top))
    return out


def _arrow(fig: Figure, a: Any, b: Any, xy_a: tuple[float, float], xy_b: tuple[float, float], *,
           color: str = "0.35", ls: str = "-") -> None:
    fig.add_artist(ConnectionPatch(xyA=xy_a, coordsA="axes fraction", axesA=a, xyB=xy_b, coordsB="axes fraction",
                                   axesB=b, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color, linestyle=ls))


def unet_feature_figure(image: Image.Image, stages: list[StageSummary], labels: np.ndarray,
                        model: SegmentationModel, alpha: float = 0.5, title: str = "") -> Figure:
    """The feature maps laid out in the shape of the U: encoder down the left, decoder up the right, skips across."""
    h, w = model.input_size
    small = image.convert("RGB").resize((w, h), Image.BILINEAR)
    fig = Figure(figsize=(20, 8.4), layout="constrained")
    gs = fig.add_gridspec(4, 9)
    where = {"enc1": (0, 1), "enc2": (1, 2), "enc3": (2, 3), "bottleneck": (3, 4),
             "dec3": (2, 5), "dec2": (1, 6), "dec1": (0, 7)}
    ax_in = fig.add_subplot(gs[0, 0])
    ax_in.imshow(small)
    ax_in.set_title(f"Input\n3 ch · {h}×{w}", fontsize=9)
    axes = {}
    for s in stages:
        ax = fig.add_subplot(gs[where[s.name]])
        ax.imshow(s.pca, interpolation="nearest")
        ax.set_title(f"{s.label}\n{s.channels} ch · {s.size[0]}×{s.size[1]} · PCA {s.pca_variance:.0%}", fontsize=9)
        axes[s.name] = ax
    ax_out = fig.add_subplot(gs[0, 8])
    ax_out.imshow(overlay(small, labels, model.n_classes, alpha))
    ax_out.set_title("Output mask", fontsize=9)
    for ax in [ax_in, ax_out, *axes.values()]:
        ax.set_xticks([])
        ax.set_yticks([])

    _arrow(fig, ax_in, axes["enc1"], (1, 0.5), (0, 0.5))
    _arrow(fig, axes["dec1"], ax_out, (1, 0.5), (0, 0.5))
    path = [s.name for s in stages]
    for a, b in zip(path, path[1:]):  # max-pool on the way down, transposed conv on the way up
        down = path.index(b) <= path.index("bottleneck")
        # bottom → left side going down, right side → bottom going up: the arrows never cross a title
        _arrow(fig, axes[a], axes[b], (0.5, 0) if down else (1, 0.5), (0, 0.5) if down else (0.5, 0),
               color="tab:red" if down else "tab:green")
    for enc, dec in (("enc1", "dec1"), ("enc2", "dec2"), ("enc3", "dec3")):
        _arrow(fig, axes[enc], axes[dec], (1, 0.5), (0, 0.5), color="tab:blue", ls="--")

    notes = fig.add_subplot(gs[1:4, 0:2])
    notes.axis("off")
    notes.text(0, 1, (
        "Each map: the first 3 principal components of\nthat stage's channels shown as R, G, B "
        "(PCA % =\nshare of the channel variance they explain).\n\n"
        "Red ↓  max-pool: half the resolution, 2× channels\n"
        "Green ↑  transposed conv: 2× the resolution\n"
        "Blue - -  skip connection: the sharp encoder map\n"
        "            is concatenated to the decoder\n\n"
        "Encoder: colours and edges at full resolution\n→ coarse, abstract 'what' at the bottleneck.\n"
        "Decoder: the 'what' is put back on the sharp\n'where' given by the skip connections."
    ), va="top", fontsize=9, family="monospace")

    bars = fig.add_subplot(gs[2:4, 7:9])  # row 1 stays free for the Decoder 2 → Decoder 1 arrow
    values = [s.best_alignment for s in stages]
    if np.isfinite(values).any():
        colors = ["tab:red"] * 3 + ["0.4"] + ["tab:green"] * 3
        bars.bar([STAGE_SHORT[s.name] for s in stages], np.nan_to_num(values), color=colors)
        for k, v in enumerate(values):
            if np.isfinite(v):
                bars.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        bars.set_ylim(0, 1.08)
        bars.grid(axis="y", alpha=0.3)
    else:
        bars.text(0.5, 0.5, "no food predicted:\nnothing to align with", ha="center", va="center",
                  transform=bars.transAxes)
        bars.set_xticks([])
        bars.set_yticks([])
    bars.set_title("How food-shaped is the best channel?\n|r| with the predicted food mask", fontsize=9)
    fig.suptitle(title or "Inside the U-Net: feature maps of every stage", fontsize=12)
    return fig


def top_channels_figure(maps: dict[str, np.ndarray], stages: list[StageSummary]) -> Figure:
    """One row per stage: its most active channels (largest spatial spread), with their |r| to the food mask."""
    fig = Figure(figsize=(2.2 * TOP_CHANNELS + 1, 1.65 * len(stages) + 0.6), layout="constrained")
    for r, s in enumerate(stages):
        for c, ch in enumerate(s.top):
            ax = fig.add_subplot(len(stages), TOP_CHANNELS, r * TOP_CHANNELS + c + 1)
            ax.imshow(maps[s.name][ch], cmap="magma", interpolation="nearest")
            score = s.alignment[ch]
            ax.set_title(f"ch {ch}" + (f" · |r| {score:.2f}" if np.isfinite(score) else ""), fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(s.label, fontsize=9)
    fig.suptitle("Most active channels of each stage (bright = strong response)", fontsize=11)
    return fig


# ---------------------------------------------------------------- inside the U-Net: confidence & errors


DISTANCE_BINS = (0, 1, 2, 3, 5, 8, 13, 21, 34, 55, np.inf)
NEAR_BORDER_PX = 5
ERROR_LEGEND = (
    (1, "correct (object)", (46, 160, 67)),
    (2, "wrong class", (255, 165, 0)),
    (3, "false positive", (220, 40, 40)),
    (4, "missed (false negative)", (40, 110, 230)),
)


def error_codes(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """0 correct background · 1 correct object · 2 wrong object class · 3 false positive · 4 missed."""
    codes = np.zeros(pred.shape, np.uint8)
    obj_gt, obj_pred = gt > 0, pred > 0
    codes[(pred == gt) & obj_gt] = 1
    codes[(pred != gt) & obj_gt & obj_pred] = 2
    codes[obj_pred & ~obj_gt] = 3
    codes[obj_gt & ~obj_pred] = 4
    return codes


def error_overlay(image: Image.Image, codes: np.ndarray) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32)[..., None].repeat(3, axis=2) * 0.55
    out = gray.copy()
    for code, _name, color in ERROR_LEGEND:
        sel = codes == code
        out[sel] = 0.3 * gray[sel] + 0.7 * np.array(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def border_distance(gt: np.ndarray) -> np.ndarray:
    """Distance (px) of every pixel to the nearest border between two ground-truth classes."""
    edge = np.zeros(gt.shape, bool)
    edge[:, 1:] |= gt[:, 1:] != gt[:, :-1]
    edge[:, :-1] |= gt[:, :-1] != gt[:, 1:]
    edge[1:] |= gt[1:] != gt[:-1]
    edge[:-1] |= gt[:-1] != gt[1:]
    if not edge.any():
        return np.full(gt.shape, np.inf)
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~edge)


@dataclass(frozen=True)
class ErrorStats:
    error_rate: float
    errors_near_border: float  # share of the wrong pixels within NEAR_BORDER_PX of a border
    area_near_border: float  # share of all pixels within NEAR_BORDER_PX of a border
    conf_correct: float
    conf_wrong: float
    bins: list[tuple[str, float, float, int]]  # (distance range, error rate, mean confidence, pixels)


def error_stats(pred: np.ndarray, gt: np.ndarray, confidence: np.ndarray) -> ErrorStats:
    wrong = pred != gt
    dist = border_distance(gt)
    near = dist < NEAR_BORDER_PX
    bins = []
    for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
        sel = (dist >= lo) & (dist < hi)
        if sel.any():
            name = f"{lo}+" if hi == np.inf else (f"{lo}" if hi - lo == 1 else f"{lo}–{hi - 1}")
            bins.append((name, float(wrong[sel].mean()), float(confidence[sel].mean()), int(sel.sum())))
    return ErrorStats(
        error_rate=float(wrong.mean()),
        errors_near_border=float(wrong[near].sum() / wrong.sum()) if wrong.any() else 0.0,
        area_near_border=float(near.mean()),
        conf_correct=float(confidence[~wrong].mean()) if (~wrong).any() else float("nan"),
        conf_wrong=float(confidence[wrong].mean()) if wrong.any() else float("nan"),
        bins=bins,
    )


def confidence_floor(model: SegmentationModel) -> float:
    """Lowest possible confidence of the chosen label: 0.5 (sigmoid) or 1 / classes (softmax)."""
    return 0.5 if model.task == "binary" else 1.0 / model.n_classes


def error_conclusions(stats: ErrorStats, dice: float) -> list[str]:
    lines = [f"Pixel accuracy {1 - stats.error_rate:.1%} · Dice {dice:.3f} · IoU {iou_from_dice(dice):.3f}"]
    if stats.error_rate == 0:
        return lines + ["No wrong pixel on this image."]
    lines.append(f"{stats.errors_near_border:.0%} of the wrong pixels lie within {NEAR_BORDER_PX} px of a "
                 f"ground-truth border,\nan area that covers only {stats.area_near_border:.0%} of the image.")
    lines.append(f"Mean confidence: {stats.conf_correct:.2f} on correct pixels vs {stats.conf_wrong:.2f} on wrong ones.")
    if stats.errors_near_border > 2 * stats.area_near_border:
        lines.append("→ Most mistakes are on object outlines: the shapes are found,\n   the exact borders are the hard part.")
    else:
        lines.append("→ Many mistakes are far from any border: whole regions are\n   confused (look at the orange / red / blue blobs).")
    if stats.conf_wrong < stats.conf_correct - 0.05:
        lines.append("→ The network is less sure where it is wrong: low confidence\n   is a useful warning sign.")
    else:
        lines.append("→ The network is about as confident on its errors as on correct\n   pixels: it is over-confident here.")
    return lines


def confidence_figure(image: Image.Image, labels: np.ndarray, confidence: np.ndarray, model: SegmentationModel,
                      gt: np.ndarray | None = None, title: str = "") -> Figure:
    """Confidence heatmap, and with a ground truth: error map, confidence of right vs wrong pixels, errors vs borders."""
    rgb = np.asarray(image.convert("RGB"))
    floor = confidence_floor(model)
    hist_bins = np.linspace(floor, 1, 31)
    rows = 1 if gt is None else 2
    fig = Figure(figsize=(16, 4.6 * rows), layout="constrained")
    ax = fig.add_subplot(rows, 3, 1)
    ax.imshow(rgb)
    ax.set_title("Original Image", fontsize=10)
    ax = fig.add_subplot(rows, 3, 2)
    im = ax.imshow(confidence, cmap="inferno", vmin=floor, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8, label="confidence of the chosen label")
    ax.set_title(f"Confidence (mean {confidence.mean():.3f}, dark = unsure)", fontsize=10)
    for a in fig.axes[:2]:
        a.set_xticks([])
        a.set_yticks([])

    if gt is None:
        ax = fig.add_subplot(rows, 3, 3)
        ax.hist(confidence.ravel(), bins=hist_bins, color="tab:purple")
        ax.set(title="Confidence of all pixels", xlabel="confidence", ylabel="pixels")
        fig.suptitle((title + " — " if title else "") + "no ground truth: errors cannot be shown", fontsize=11)
        return fig

    codes = error_codes(labels, gt)
    wrong = labels != gt
    stats = error_stats(labels, gt, confidence)
    ax = fig.add_subplot(rows, 3, 3)
    ax.imshow(error_overlay(image, codes))
    ax.set_title(f"Errors vs ground truth ({stats.error_rate:.1%} of pixels wrong)", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(handles=[Patch(color=np.array(c) / 255, label=n) for _k, n, c in ERROR_LEGEND],
              loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)

    ax = fig.add_subplot(rows, 3, 4)
    ax.hist(confidence[~wrong], bins=hist_bins, density=True, alpha=0.6, color="tab:green", label="correct pixels")
    if wrong.any():
        ax.hist(confidence[wrong], bins=hist_bins, density=True, alpha=0.6, color="tab:red", label="wrong pixels")
    ax.set(title="Is the network less sure where it is wrong?", xlabel="confidence", ylabel="density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(rows, 3, 5)
    names = [b[0] for b in stats.bins]
    ax.bar(names, [100 * b[1] for b in stats.bins], color="tab:red", alpha=0.75, label="error rate")
    ax.set(title="Errors vs distance to the nearest object border", xlabel="distance to a GT border (px)",
           ylabel="wrong pixels (%)")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    twin = ax.twinx()
    twin.plot(names, [b[2] for b in stats.bins], color="tab:blue", marker="o", label="mean confidence")
    twin.set_ylim(floor, 1.01)
    twin.set_ylabel("mean confidence", color="tab:blue")
    ax.legend(handles=ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0],
              fontsize=8, loc="center right")

    ax = fig.add_subplot(rows, 3, 6)
    ax.axis("off")
    ax.text(0, 1, "Conclusions\n\n" + "\n\n".join(error_conclusions(stats, dice_score(labels, gt, model.task))),
            va="top", fontsize=10, wrap=True)
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


# ---------------------------------------------------------------- dialogs


class TrainDialog(simpledialog.Dialog):
    def body(self, master: tk.Frame) -> tk.Widget:
        data = ttk.LabelFrame(master, text="Dataset (Tray Food Segmentation: XTrain/ yTrain/ XTest/ yTest/)")
        data.grid(row=0, column=0, sticky="we", pady=(0, 6))
        self.dataset = tk.StringVar(value=str(DEFAULT_TRAY_DIR))
        entry = ttk.Entry(data, textvariable=self.dataset, width=58)
        entry.grid(row=0, column=0, padx=6, pady=4)
        ttk.Button(data, text="Browse…", command=self._browse_dataset).grid(row=0, column=1, padx=(0, 6))

        task = ttk.LabelFrame(master, text="Task")
        task.grid(row=1, column=0, sticky="we", pady=(0, 6))
        self.task = tk.StringVar(value="binary")
        for k, (key, label) in enumerate(TASKS.items()):
            ttk.Radiobutton(task, text=label, value=key, variable=self.task).grid(row=k, column=0, sticky="w", padx=6)

        params = ttk.LabelFrame(master, text="Training")
        params.grid(row=2, column=0, sticky="we", pady=(0, 6))
        self.epochs, self.batch, self.lr = tk.StringVar(value="10"), tk.StringVar(value="16"), tk.StringVar(value="0.001")
        self.val, self.max_images = tk.StringVar(value="0.15"), tk.StringVar(value="0")
        spin_row(params, 0, "Epochs", self.epochs, EPOCH_RANGE, 1)
        spin_row(params, 1, "Batch size", self.batch, BATCH_RANGE, 1)
        spin_row(params, 2, "Learning rate (Adam)", self.lr, LR_RANGE, 0.0005)
        spin_row(params, 3, "Validation fraction", self.val, VAL_RANGE, 0.05)
        spin_row(params, 4, "Max training images (0 = all 1241)", self.max_images, MAX_IMAGES_RANGE, 100)
        self.augment = tk.BooleanVar(value=True)
        ttk.Checkbutton(params, text="Random horizontal flip (image and mask)", variable=self.augment).grid(
            row=5, column=0, columnspan=2, sticky="w", padx=6, pady=2)
        ttk.Label(params, text="Input 128 × 208 px, U-Net base 16 channels (~0.5 M parameters), as in the notebook.",
                  foreground="gray").grid(row=6, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

        out = ttk.LabelFrame(master, text="Save the trained model to")
        out.grid(row=3, column=0, sticky="we")
        self.output = tk.StringVar(value=str(DEFAULT_MODEL_PATH))
        ttk.Entry(out, textvariable=self.output, width=58).grid(row=0, column=0, padx=6, pady=4)
        ttk.Button(out, text="Browse…", command=self._browse_output).grid(row=0, column=1, padx=(0, 6))
        return entry

    def _browse_dataset(self) -> None:
        chosen = filedialog.askdirectory(title="Select the TrayDataset folder", parent=self,
                                         initialdir=self.dataset.get() or str(PROJECT_ROOT))
        if chosen:
            self.dataset.set(chosen)

    def _browse_output(self) -> None:
        chosen = filedialog.asksaveasfilename(title="Save U-Net checkpoint", parent=self, defaultextension=".pt",
                                              initialdir=str(DEFAULT_SET11_DIR), initialfile=DEFAULT_MODEL_PATH.name,
                                              filetypes=MODEL_FILETYPES)
        if chosen:
            self.output.set(chosen)

    def validate(self) -> bool:
        try:
            dataset = self.dataset.get().strip()
            if not Path(dataset).is_dir():
                raise ValueError("Choose the TrayDataset folder (it must contain XTrain/ and yTrain/).")
            find_dir(Path(dataset), "XTrain")
            output = self.output.get().strip()
            if not output:
                raise ValueError("Choose where to save the model.")
            self._settings = TrainSettings(
                dataset_dir=dataset,
                output_path=output,
                task=self.task.get(),
                epochs=read_number(self.epochs, "Epochs", EPOCH_RANGE, int),
                batch_size=read_number(self.batch, "Batch size", BATCH_RANGE, int),
                lr=read_number(self.lr, "Learning rate", LR_RANGE),
                val_fraction=read_number(self.val, "Validation fraction", VAL_RANGE),
                max_images=read_number(self.max_images, "Max training images", MAX_IMAGES_RANGE, int),
                augment=bool(self.augment.get()),
            )
        except (ValueError, FileNotFoundError) as error:
            messagebox.showerror(self.title(), str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = self._settings


@dataclass(frozen=True)
class TestSettings:
    model_path: str = str(DEFAULT_MODEL_PATH)
    source: str = "canvas"  # "canvas" | "file" | "folder"
    image_path: str = ""
    folder: str = str(DEFAULT_TEST_DIR)
    threshold: float = 0.5
    alpha: float = 0.5
    rows: int = 4


def discover_unet_models(folder: Path = DEFAULT_SET11_DIR) -> list[Path]:
    if not folder.is_dir():
        return []
    return [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in (".pt", ".pth")]


@dataclass(frozen=True)
class InsightSettings(TestSettings):
    mode: str = "features"  # "features" | "errors"


INSIGHT_MODES = {
    "features": "Feature maps of every stage (encoder → bottleneck → decoder, in the shape of the U)",
    "errors": "Confidence & error map (needs an image from XTest/ or XTrain/ for the errors)",
}


class TestDialog(simpledialog.Dialog):
    allow_folder = True
    settings_cls: type[TestSettings] = TestSettings

    def __init__(self, parent: tk.Misc, title: str, *, has_canvas_image: bool) -> None:
        self.has_canvas_image = has_canvas_image
        self.discovered = discover_unet_models()
        super().__init__(parent, title=title)

    def body(self, master: tk.Frame) -> tk.Widget:
        model_frame = ttk.LabelFrame(master, text="U-Net checkpoint (.pt) saved by 'Train U-Net'")
        model_frame.grid(row=0, column=0, sticky="we", pady=(0, 6))
        default = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.is_file() else (self.discovered[0] if self.discovered else "")
        self.model_path = tk.StringVar(value=str(default))
        if self.discovered:
            preset = ttk.Combobox(model_frame, values=[str(p.relative_to(PROJECT_ROOT)) for p in self.discovered],
                                  state="readonly", width=56)
            preset.grid(row=0, column=0, columnspan=2, padx=6, pady=(4, 2), sticky="we")
            preset.bind("<<ComboboxSelected>>", lambda _e: self.model_path.set(str(PROJECT_ROOT / preset.get())))
        entry = ttk.Entry(model_frame, textvariable=self.model_path, width=58)
        entry.grid(row=1, column=0, padx=6, pady=4)
        ttk.Button(model_frame, text="Browse…", command=self._browse_model).grid(row=1, column=1, padx=(0, 6))

        params = ttk.LabelFrame(master, text="Parameters")
        params.grid(row=1, column=0, sticky="we", pady=(0, 6))
        self.threshold, self.alpha, self.rows = tk.StringVar(value="0.5"), tk.StringVar(value="0.5"), tk.StringVar(value="4")
        spin_row(params, 0, "Food threshold (binary models)", self.threshold, THRESHOLD_RANGE, 0.05)
        spin_row(params, 1, "Overlay opacity", self.alpha, ALPHA_RANGE, 0.1)
        if self.allow_folder:
            spin_row(params, 2, "Example rows shown (folder)", self.rows, ROWS_RANGE, 1)

        src = ttk.LabelFrame(master, text="Input (ground truth is read from the matching y* folder, e.g. XTest → yTest)")
        src.grid(row=2, column=0, sticky="we")
        sources = [("canvas", "Current canvas image"), ("file", "Image file")]
        if self.allow_folder:
            sources.append(("folder", "Folder of images: mean Dice + examples"))
        self.source = tk.StringVar(value="canvas" if self.has_canvas_image else sources[-1][0])
        for k, (key, label) in enumerate(sources):
            button = ttk.Radiobutton(src, text=label, value=key, variable=self.source)
            button.grid(row=k, column=0, columnspan=2, sticky="w", padx=6, pady=1)
            if key == "canvas" and not self.has_canvas_image:
                button.state(["disabled"])
        self.image_path = tk.StringVar(value="")
        self.folder = tk.StringVar(value=str(DEFAULT_TEST_DIR) if DEFAULT_TEST_DIR.is_dir() else "")
        ttk.Label(src, text="Image file:").grid(row=3, column=0, sticky="w", padx=6)
        ttk.Entry(src, textvariable=self.image_path, width=46).grid(row=4, column=0, padx=6, pady=2)
        ttk.Button(src, text="Browse…", command=self._browse_image).grid(row=4, column=1, padx=(0, 6))
        if self.allow_folder:
            ttk.Label(src, text="Folder:").grid(row=5, column=0, sticky="w", padx=6)
            ttk.Entry(src, textvariable=self.folder, width=46).grid(row=6, column=0, padx=6, pady=(2, 6))
            ttk.Button(src, text="Browse…", command=self._browse_folder).grid(row=6, column=1, padx=(0, 6))
        self._extra_body(master, row=3)
        return entry

    def _extra_body(self, master: tk.Frame, row: int) -> None:
        """Hook for subclasses: more widgets below the input frame."""

    def _extra_settings(self) -> dict[str, Any]:
        """Hook for subclasses: more fields of ``settings_cls``."""
        return {}

    def _browse_model(self) -> None:
        initial = DEFAULT_SET11_DIR if DEFAULT_SET11_DIR.is_dir() else PROJECT_ROOT
        chosen = filedialog.askopenfilename(title="Select U-Net checkpoint", initialdir=str(initial),
                                            filetypes=MODEL_FILETYPES, parent=self)
        if chosen:
            self.model_path.set(chosen)

    def _browse_image(self) -> None:
        initial = DEFAULT_TEST_DIR if DEFAULT_TEST_DIR.is_dir() else PROJECT_ROOT
        chosen = filedialog.askopenfilename(title="Select image", initialdir=str(initial),
                                            filetypes=IMAGE_FILETYPES, parent=self)
        if chosen:
            self.image_path.set(chosen)
            self.source.set("file")

    def _browse_folder(self) -> None:
        chosen = filedialog.askdirectory(title="Select image folder", parent=self,
                                         initialdir=self.folder.get() or str(PROJECT_ROOT))
        if chosen:
            self.folder.set(chosen)
            self.source.set("folder")

    def validate(self) -> bool:
        try:
            model = self.model_path.get().strip()
            if not Path(model).is_file():
                raise ValueError("Model not found — train one first with 'Train U-Net (TrayDataset)'.")
            source, image_path, folder = self.source.get(), self.image_path.get().strip(), self.folder.get().strip()
            if source == "canvas" and not self.has_canvas_image:
                raise ValueError("No image is open — choose an image file instead.")
            if source == "file" and not Path(image_path).is_file():
                raise ValueError("Choose an existing image file.")
            if source == "folder" and (not Path(folder).is_dir() or not list_images(Path(folder))):
                raise ValueError("Choose a folder that contains images.")
            self._settings = self.settings_cls(
                model_path=model, source=source, image_path=image_path, folder=folder,
                threshold=read_number(self.threshold, "Threshold", THRESHOLD_RANGE),
                alpha=read_number(self.alpha, "Overlay opacity", ALPHA_RANGE),
                rows=read_number(self.rows, "Example rows", ROWS_RANGE, int),
                **self._extra_settings(),
            )
        except ValueError as error:
            messagebox.showerror(self.title(), str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = self._settings


class InsightDialog(TestDialog):
    allow_folder = False
    settings_cls = InsightSettings

    def _extra_body(self, master: tk.Frame, row: int) -> None:
        frame = ttk.LabelFrame(master, text="Show")
        frame.grid(row=row, column=0, sticky="we", pady=(6, 0))
        self.mode = tk.StringVar(value="features")
        for k, (key, label) in enumerate(INSIGHT_MODES.items()):
            ttk.Radiobutton(frame, text=label, value=key, variable=self.mode).grid(row=k, column=0, sticky="w", padx=6)

    def _extra_settings(self) -> dict[str, Any]:
        return {"mode": self.mode.get()}


# ---------------------------------------------------------------- tools


def _model_details(model: SegmentationModel, path: str) -> dict[str, Any]:
    meta = model.meta
    details: dict[str, Any] = {
        "Model": Path(path).name,
        "Task": TASKS.get(model.task, model.task),
        "Input size": f"{model.input_size[0]} × {model.input_size[1]}",
    }
    if meta.get("best_val_dice") is not None:
        details["Validation Dice (training)"] = f"{meta['best_val_dice']:.3f} (epoch {meta.get('best_epoch', '?')})"
    if meta.get("test_dice") is not None:
        details["Test Dice (training)"] = f"{meta['test_dice']:.3f}"
    return details


def _class_breakdown(labels: np.ndarray, model: SegmentationModel, limit: int = 12) -> dict[str, str]:
    values, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)[:limit]
    return {f"  {model.class_names[int(values[i])]}": f"{counts[i] / labels.size:.1%} of pixels" for i in order
            if int(values[i]) < model.n_classes}


def _single_input(settings: TestSettings, document: ImageDocument) -> tuple[Image.Image, Path | None, str]:
    """``(image, path or None, display name)`` of the canvas image or the chosen file."""
    if settings.source == "file":
        path = Path(settings.image_path)
        return open_rgb(path), path, path.name
    if document.current is None:
        raise ValueError("No image is open on the canvas.")
    path = Path(document.path) if document.path else None
    return document.current.convert("RGB"), path, path.name if path else "Current canvas image"


class UNetTrainTool(ForensicsTool):
    tool_id = "unet_train"
    title = "Train U-Net (TrayDataset)"
    category = CATEGORY
    description = (
        "Set 11.1: train a small U-Net (~0.5 M parameters) on the Tray Food Segmentation dataset — food vs. not "
        "food (BCE + Dice loss) or all 43 classes — keep the epoch with the best validation Dice and save it."
    )
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        settings = TrainDialog(parent, title="Train U-Net (Set 11.1)").result
        if settings is None:
            return None
        root = Path(settings.dataset_dir)
        train_pairs, test_pairs = tray_splits(root)
        if settings.max_images and len(train_pairs) > settings.max_images:
            train_pairs = sorted(random.Random(settings.seed).sample(train_pairs, settings.max_images))
        size = (settings.height, settings.width)
        with ProgressPopup(parent, "Train U-Net") as progress:
            X, Y = progress.run(f"Loading {len(train_pairs)} training images and masks…",
                                lambda: load_pairs(train_pairs, size, settings.task))
            X_test, Y_test = progress.run(f"Loading {len(test_pairs)} test images…",
                                          lambda: load_pairs(test_pairs, size, settings.task))
            trainer = progress.run("Building the U-Net…", lambda: UNetTrainer(settings, X, Y, X_test, Y_test))
            n_b = trainer.batches_per_epoch
            total = settings.epochs * n_b
            last = ""
            for epoch in range(settings.epochs):
                for b in range(n_b):
                    progress.run_step(epoch * n_b + b, total,
                                      f"Epoch {epoch + 1}/{settings.epochs} · batch {b + 1}/{n_b}{last}",
                                      lambda b=b: trainer.train_batch(b))
                loss, val = progress.run(f"Epoch {epoch + 1}: validating…", trainer.end_epoch)
                last = f" · last loss {loss:.3f}, val Dice {val:.3f}"
            trainer.restore_best()
            test_dice = progress.run("Evaluating the best model on the test set…",
                                     lambda: trainer.evaluate(X_test, Y_test) if len(X_test) else np.array([]))
            checkpoint = trainer.checkpoint(test_dice, dataset=str(root))
            saved = progress.run("Saving the model…", lambda: save_checkpoint(checkpoint, settings.output_path))

        mean_test = float(test_dice.mean()) if len(test_dice) else None
        model = SegmentationModel(trainer.model.cpu().eval(), settings.task, TASK_CLASS_NAMES[settings.task], size,
                                  {k: v for k, v in checkpoint.items() if k != "state_dict"})
        figures = [training_figure(trainer.history, trainer.best_epoch, mean_test)]
        if len(X_test):
            preds = trainer.predict_labels(X_test)
            rows = [(test_pairs[i][0].name, Image.fromarray(X_test[i]), Y_test[i].astype(np.int64), preds[i],
                     float(test_dice[i])) for i in range(min(4, len(X_test)))]
            figures.append(predictions_grid_figure(rows, model, title="Best model on the test set"))
        details: dict[str, Any] = {
            "Operation": "Train U-Net (Set 11.1)",
            "Dataset": str(root),
            "Task": TASKS[settings.task],
            "Images": f"train {len(trainer.train_idx)} / val {len(trainer.val_idx)} / test {len(X_test)}",
            "Parameters": f"{trainer.n_parameters:,}",
            "Device": trainer.device,
            "Epochs / batch / lr": f"{settings.epochs} / {settings.batch_size} / {settings.lr:g}",
            "Best validation Dice": f"{trainer.best_dice:.3f} (epoch {trainer.best_epoch})",
        }
        if mean_test is not None:
            details["Test Dice"] = f"{mean_test:.3f} ± {test_dice.std():.3f} (n = {len(test_dice)})"
            details["Test IoU (= D / (2 − D))"] = f"{np.mean([iou_from_dice(d) for d in test_dice]):.3f}"
        for e, (l, v) in enumerate(zip(trainer.history["train_loss"], trainer.history["val_dice"]), 1):
            details[f"  epoch {e}"] = f"loss {l:.3f}, val Dice {v:.3f}"
        details["Saved to"] = str(saved)
        return ToolResult(
            message=(f"U-Net trained ({settings.task}): best val Dice {trainer.best_dice:.3f}"
                     + ("" if mean_test is None else f", test Dice {mean_test:.3f}") + f" — saved to {saved.name}."),
            image=stack_figures(*figures),
            details=details,
        )


class UNetSegmentTool(ForensicsTool):
    tool_id = "unet_segment"
    title = "U-Net segmentation (load & test)"
    category = CATEGORY
    description = (
        "Set 11.1: load a saved U-Net and segment an image — original, segmentation mask and overlay; when the "
        "image comes from XTest/XTrain its ground-truth mask is shown with the Dice. A folder gives the mean Dice."
    )
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        settings = TestDialog(parent, "U-Net segmentation (Set 11.1)", has_canvas_image=document.current is not None).result
        if settings is None:
            return None
        if settings.source == "folder":
            return self._run_folder(parent, settings)
        image, path, source = _single_input(settings, document)
        with ProgressPopup(parent, "U-Net segmentation") as progress:
            model = progress.run("Loading the U-Net…", lambda: load_segmentation_model(settings.model_path))
            labels, confidence = progress.run("Segmenting…", lambda: segment(model, image, settings.threshold))
        gt = ground_truth_for(path, image.size, model.task)
        details: dict[str, Any] = {"Operation": "U-Net segmentation (Set 11.1)", "Image": source}
        details |= _model_details(model, settings.model_path)
        if model.task == "binary":
            details["Threshold"] = f"{settings.threshold:.2f}"
        details["Mean confidence"] = f"{confidence.mean():.3f}"
        message = f"U-Net segmentation of {source}"
        if gt is not None:
            d = dice_score(labels, gt, model.task)
            details["Dice vs ground truth"] = f"{d:.3f}"
            details["IoU vs ground truth"] = f"{iou_from_dice(d):.3f}"
            if model.task == "multiclass":
                for c, v in sorted(per_class_dice(labels, gt).items(), key=lambda kv: -kv[1]):
                    details[f"  Dice {model.class_names[c]}"] = f"{v:.3f}"
            message += f": Dice {d:.3f}"
        else:
            details["Ground truth"] = "no matching mask (only for images inside XTest/ or XTrain/)"
        details["Predicted classes"] = ""
        details |= _class_breakdown(labels, model)
        figure = segmentation_figure(image, labels, model, gt=gt, alpha=settings.alpha, title=source)
        return ToolResult(message=message + ".", image=figure_to_image(figure), details=details)

    def _run_folder(self, parent: tk.Misc, settings: TestSettings) -> ToolResult:
        images = list_images(Path(settings.folder))
        rows = []
        dices: list[float] = []
        names: list[str] = []
        with ProgressPopup(parent, "U-Net segmentation") as progress:
            model = progress.run("Loading the U-Net…", lambda: load_segmentation_model(settings.model_path))
            for k, path in enumerate(images):
                image = open_rgb(path)
                labels, _ = progress.run_step(k, len(images), f"Segmenting {path.name[:40]}…",
                                              lambda: segment(model, image, settings.threshold))
                gt = ground_truth_for(path, image.size, model.task)
                d = None if gt is None else dice_score(labels, gt, model.task)
                if d is not None:
                    dices.append(d)
                    names.append(path.name)
                if len(rows) < settings.rows:
                    rows.append((path.name, image, gt, labels, d))
        details: dict[str, Any] = {"Operation": "U-Net segmentation of a folder (Set 11.1)", "Folder": settings.folder}
        details |= _model_details(model, settings.model_path)
        details["Images"] = f"{len(images)} ({len(dices)} with ground truth)"
        message = f"U-Net segmented {len(images)} images"
        if dices:
            arr = np.array(dices)
            details["Mean Dice"] = f"{arr.mean():.3f} ± {arr.std():.3f}"
            details["Mean IoU"] = f"{np.mean([iou_from_dice(d) for d in arr]):.3f}"
            for i in np.argsort(arr)[:20]:  # worst first: the interesting cases
                details[f"  {names[i]}"] = f"Dice {arr[i]:.3f}"
            message += f": mean Dice {arr.mean():.3f}"
        title = f"{Path(settings.folder).name}: " + (f"mean Dice {np.mean(dices):.3f}" if dices else "no ground truth")
        figure = predictions_grid_figure(rows, model, settings.alpha, title=title)
        return ToolResult(message=message + ".", image=figure_to_image(figure), details=details)


class UNetInsightTool(ForensicsTool):
    tool_id = "unet_insight"
    title = "Inside the U-Net (feature maps / errors)"
    category = CATEGORY
    description = (
        "Set 11 extra: look inside a saved U-Net. Feature maps: PCA of every encoder / bottleneck / decoder stage "
        "drawn in the shape of the U, plus the most active channels. Confidence & errors: per-pixel confidence, "
        "error map vs ground truth and how errors pile up on object borders."
    )
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        settings = InsightDialog(parent, "Inside the U-Net (Set 11 extra)",
                                 has_canvas_image=document.current is not None).result
        if settings is None:
            return None
        image, path, source = _single_input(settings, document)
        with ProgressPopup(parent, "Inside the U-Net") as progress:
            model = progress.run("Loading the U-Net…", lambda: load_segmentation_model(settings.model_path))
            if settings.mode == "features":
                maps, labels = progress.run("Recording every stage's feature maps…",
                                            lambda: feature_maps(model, image, settings.threshold))
                stages = progress.run("PCA of the feature maps…", lambda: summarize_stages(maps, labels, model.task))
                result = progress.run("Drawing…", lambda: self._features_result(image, maps, labels, stages,
                                                                                 model, settings, source))
            else:
                labels, confidence = progress.run("Segmenting…", lambda: segment(model, image, settings.threshold))
                gt = ground_truth_for(path, image.size, model.task)
                result = progress.run("Analysing confidence and errors…", lambda: self._errors_result(
                    image, labels, confidence, gt, model, settings, source))
        return result

    @staticmethod
    def _features_result(image: Image.Image, maps: dict[str, np.ndarray], labels: np.ndarray,
                         stages: list[StageSummary], model: SegmentationModel, settings: InsightSettings,
                         source: str) -> ToolResult:
        details: dict[str, Any] = {"Operation": "Inside the U-Net: feature maps (Set 11 extra)", "Image": source}
        details |= _model_details(model, settings.model_path)
        details["Stages"] = "channels · resolution · PCA top-3 variance · best |r| with predicted food mask"
        for s in stages:
            best = s.best_alignment
            details[f"  {s.label}"] = (f"{s.channels} ch · {s.size[0]}×{s.size[1]} · PCA {s.pca_variance:.0%} · "
                                       + (f"|r| {best:.2f} (ch {int(np.nanargmax(s.alignment))})"
                                          if np.isfinite(best) else "|r| n/a"))
        image_out = stack_figures(
            unet_feature_figure(image, stages, labels, model, settings.alpha, title=f"Inside the U-Net — {source}"),
            top_channels_figure(maps, stages),
        )
        return ToolResult(message=f"U-Net feature maps of {source} (7 stages).", image=image_out, details=details)

    @staticmethod
    def _errors_result(image: Image.Image, labels: np.ndarray, confidence: np.ndarray, gt: np.ndarray | None,
                       model: SegmentationModel, settings: InsightSettings, source: str) -> ToolResult:
        details: dict[str, Any] = {"Operation": "Inside the U-Net: confidence & errors (Set 11 extra)", "Image": source}
        details |= _model_details(model, settings.model_path)
        details["Mean confidence"] = f"{confidence.mean():.3f}"
        floor = confidence_floor(model)
        unsure = confidence < floor + (1 - floor) / 2
        details["Unsure pixels (confidence below midpoint)"] = f"{unsure.mean():.1%}"
        message = f"Confidence map of {source}"
        if gt is None:
            details["Ground truth"] = "no matching mask (only for images inside XTest/ or XTrain/): errors not shown"
        else:
            stats = error_stats(labels, gt, confidence)
            codes = error_codes(labels, gt)
            d = dice_score(labels, gt, model.task)
            details["Dice / IoU"] = f"{d:.3f} / {iou_from_dice(d):.3f}"
            details["Wrong pixels"] = f"{stats.error_rate:.2%}"
            for code, name, _c in ERROR_LEGEND:
                details[f"  {name}"] = f"{(codes == code).mean():.2%} of pixels"
            details[f"Errors within {NEAR_BORDER_PX} px of a border"] = (
                f"{stats.errors_near_border:.0%} (that band is {stats.area_near_border:.0%} of the image)")
            details["Mean confidence correct / wrong"] = f"{stats.conf_correct:.3f} / {stats.conf_wrong:.3f}"
            for name, rate, conf, n in stats.bins:
                details[f"  distance {name} px"] = f"error {rate:.1%}, confidence {conf:.3f} ({n} px)"
            message += f": {stats.error_rate:.1%} wrong pixels, {stats.errors_near_border:.0%} of them near borders"
        figure = confidence_figure(image, labels, confidence, model, gt, title=source)
        return ToolResult(message=message + ".", image=figure_to_image(figure), details=details)


__all__ = [
    "CATEGORY",
    "CLASS_NAMES",
    "SegmentationModel",
    "TestSettings",
    "InsightSettings",
    "TrainSettings",
    "UNetInsightTool",
    "UNetSegmentTool",
    "UNetTrainTool",
    "UNetTrainer",
    "build_unet",
    "border_distance",
    "channel_alignment",
    "dice_coef",
    "dice_score",
    "error_codes",
    "error_stats",
    "feature_maps",
    "pca_rgb",
    "ground_truth_for",
    "load_pairs",
    "load_segmentation_model",
    "mask_path_for",
    "pair_files",
    "per_class_dice",
    "save_checkpoint",
    "segment",
    "segmentation_figure",
    "to_target",
    "train_unet",
    "tray_splits",
]
