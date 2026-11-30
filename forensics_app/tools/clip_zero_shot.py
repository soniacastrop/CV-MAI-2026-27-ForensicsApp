"""Set 10.1: CLIP zero-shot image classification with arbitrary classes and arbitrary text prompts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

from matplotlib.figure import Figure
import numpy as np
from PIL import Image, UnidentifiedImageError

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .cnn_classification import DEFAULT_SAMPLE_IMG_DIR, IMAGE_FILETYPES, PROJECT_ROOT
from .dialog_fields import read_number, spin_row
from .eigenfaces import figure_to_image, grid_shape
from .progress import ProgressPopup

CATEGORY = "Set 10: Vision-Language (CLIP)"

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_MODELS = (
    "openai/clip-vit-base-patch32",
    "openai/clip-vit-large-patch14",
)

DEFAULT_TEMPLATE = "a photo of a {}."
TEMPLATE_PRESETS = (
    "a photo of a {}.",
    "a photo of {}.",
    "{}",
    "a close-up photo of a {}.",
    "a {} of cats.",
    "a microscopy image of {}.",
)

ENSEMBLE_TEMPLATES = (
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a good photo of a {}.",
    "a cropped photo of a {}.",
    "a picture of a {}.",
)

CLASS_PRESETS: dict[str, tuple[list[str], str]] = {
    "Animals": (["cat", "dog", "tiger", "rabbit", "fox", "owl"], "a photo of a {}."),
    "Cat count": (["one cat", "two cats", "three cats", "no cats"], "a photo of {}."),
    "Drinks": (["coffee", "tea", "soup", "hot chocolate"], "a photo of a {}."),
    "Style": (["photo", "painting", "cartoon", "pencil sketch"], "a {} of cats."),
}

# Cache (model, processor, device) by model id so repeated runs are fast.
_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


@dataclass(frozen=True)
class ClipZeroShotSettings:
    labels: tuple[str, ...]
    template: str = DEFAULT_TEMPLATE
    use_ensemble: bool = False
    model_name: str = DEFAULT_CLIP_MODEL
    image_path: str = ""  # empty = use current canvas image


@dataclass(frozen=True)
class ClipZeroShotResult:
    labels: tuple[str, ...]
    prompts: tuple[str, ...]
    probabilities: np.ndarray  # (C,) float64 summing to 1
    similarities: np.ndarray  # (C,) float64 raw cosine similarities in [-1, 1]
    template_label: str
    model_name: str

    @property
    def best_index(self) -> int:
        return int(np.argmax(self.probabilities))

    @property
    def predicted_label(self) -> str:
        return self.labels[self.best_index]

    @property
    def confidence(self) -> float:
        return float(self.probabilities[self.best_index])


# ---------------------------------------------------------------- text & math helpers


def parse_class_labels(raw_text: str) -> list[str]:
    """Parse an arbitrary list of class descriptions (one per line, or comma-separated on one line)."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if len(lines) == 1 and "," in lines[0]:
        parts = [part.strip() for part in lines[0].split(",") if part.strip()]
    else:
        parts = lines
    # Deduplicate while preserving user order
    unique = list(dict.fromkeys(parts))
    if not unique:
        raise ValueError("Enter at least one class label (one per line).")
    return unique


def format_prompt(label: str, template: str) -> str:
    """Apply ``template`` (e.g. ``'a photo of a {}.'``) to ``label``, or keep ``label`` as-is if blank."""
    tmpl = template.strip()
    if not tmpl or tmpl == "{}":
        return label
    if "{}" in tmpl:
        return tmpl.format(label)
    return f"{tmpl} {label}"


def compute_zero_shot_scores(
    image_emb: np.ndarray,
    text_emb: np.ndarray,
    logit_scale: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw cosine similarities and softmax probabilities from L2-normalized embeddings."""
    img = np.asarray(image_emb, dtype=np.float64)
    txt = np.asarray(text_emb, dtype=np.float64)
    if img.ndim == 1:
        img = img.reshape(1, -1)
    if txt.ndim == 1:
        txt = txt.reshape(1, -1)

    # Ensure unit norm even if caller passes unnormalized vectors
    img_norm = img / np.maximum(np.linalg.norm(img, axis=-1, keepdims=True), 1e-12)
    txt_norm = txt / np.maximum(np.linalg.norm(txt, axis=-1, keepdims=True), 1e-12)

    sims = (img_norm @ txt_norm.T)[0]  # (C,)
    logits = float(logit_scale) * sims
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp)
    return probs, sims


# ---------------------------------------------------------------- CLIP model loading & inference


def _as_tensor(out: Any) -> Any:
    """Handle both raw tensors and HuggingFace output objects across transformers versions."""
    import torch

    if torch.is_tensor(out):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        if hasattr(out, attr) and getattr(out, attr) is not None:
            return getattr(out, attr)
    return out[0]


def load_clip_model(
    model_name: str = DEFAULT_CLIP_MODEL,
    *,
    use_cache: bool = True,
) -> tuple[Any, Any, str]:
    """Load a HuggingFace CLIP model and processor (cached by ``model_name``)."""
    if use_cache and model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and HuggingFace transformers are required for Set 10 (CLIP). "
            "Install them with: pip install torch transformers"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    bundle = (model, processor, device)
    if use_cache:
        _MODEL_CACHE[model_name] = bundle
    return bundle


def embed_images(images: list[Image.Image], model: Any, processor: Any, device: str) -> np.ndarray:
    """Encode RGB PIL images into L2-normalized CLIP embeddings ``(N, D)``."""
    import torch
    import torch.nn.functional as F

    rgb_images = [im.convert("RGB") for im in images]
    with torch.no_grad():
        inputs = processor(images=rgb_images, return_tensors="pt").to(device)
        feats = _as_tensor(model.get_image_features(**inputs))
        normed = F.normalize(feats, dim=-1)
    return normed.detach().cpu().numpy().astype(np.float32)


def embed_texts(texts: list[str], model: Any, processor: Any, device: str) -> np.ndarray:
    """Encode text strings into L2-normalized CLIP embeddings ``(C, D)``."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
        feats = _as_tensor(model.get_text_features(**inputs))
        normed = F.normalize(feats, dim=-1)
    return normed.detach().cpu().numpy().astype(np.float32)


def classify_zero_shot(
    image: Image.Image,
    labels: list[str],
    model: Any,
    processor: Any,
    device: str,
    *,
    template: str = DEFAULT_TEMPLATE,
    use_ensemble: bool = False,
) -> ClipZeroShotResult:
    """Run CLIP zero-shot classification for ``labels`` on ``image``."""
    if not labels:
        raise ValueError("Provide at least one class label.")

    img_emb = embed_images([image], model, processor, device)  # (1, D)

    if use_ensemble:
        class_embs = []
        for label in labels:
            prompts_for_label = [format_prompt(label, t) for t in ENSEMBLE_TEMPLATES]
            emb_mean = embed_texts(prompts_for_label, model, processor, device).mean(axis=0)
            emb_mean = emb_mean / max(float(np.linalg.norm(emb_mean)), 1e-12)
            class_embs.append(emb_mean)
        txt_emb = np.stack(class_embs, axis=0)
        prompts = tuple(labels)
        template_label = f"prompt ensemble ({len(ENSEMBLE_TEMPLATES)} templates)"
    else:
        prompts = tuple(format_prompt(label, template) for label in labels)
        txt_emb = embed_texts(list(prompts), model, processor, device)
        template_label = f'template: "{template.strip() or "{}"}"'

    logit_scale = float(model.logit_scale.exp().detach().cpu().item()) if hasattr(model, "logit_scale") else 100.0
    probs, sims = compute_zero_shot_scores(img_emb, txt_emb, logit_scale=logit_scale)
    model_id = str(getattr(getattr(model, "config", None), "_name_or_path", DEFAULT_CLIP_MODEL))
    return ClipZeroShotResult(
        labels=tuple(labels),
        prompts=prompts,
        probabilities=probs,
        similarities=sims,
        template_label=template_label,
        model_name=model_id,
    )


# ---------------------------------------------------------------- visualization


def zero_shot_figure(
    image: Image.Image,
    result: ClipZeroShotResult,
    *,
    title: str = "",
) -> Figure:
    """Side-by-side figure matching Slide 10.1: input image + sorted horizontal probability bars."""
    order = np.argsort(result.probabilities)
    sorted_labels = [result.labels[i] for i in order]
    sorted_probs = result.probabilities[order]

    fig_height = max(3.6, 0.45 * len(sorted_labels) + 1.4)
    fig = Figure(figsize=(10.2, fig_height), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45])

    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(np.asarray(image.convert("RGB")))
    ax_img.axis("off")
    img_title = title or f"{result.predicted_label} ({result.confidence:.2f})"
    ax_img.set_title(img_title, fontsize=11, fontweight="bold")

    ax_bar = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(sorted_labels))
    bars = ax_bar.barh(y_pos, sorted_probs, color="#3b6ea8")
    ax_bar.set_yticks(y_pos, sorted_labels)
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_xlabel("probability")
    ax_bar.set_title(result.template_label, fontsize=10.5)
    ax_bar.grid(axis="x", alpha=0.25)

    for bar, val in zip(bars, sorted_probs):
        text_x = min(float(val) + 0.02, 0.90)
        ax_bar.text(text_x, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}", va="center", fontsize=9)

    return fig


# ---------------------------------------------------------------- dialog & tool


class ClipZeroShotDialog(simpledialog.Dialog):
    """Configuration dialog for Set 10.1: arbitrary classes, arbitrary text, prompt template, and image."""

    def __init__(self, parent: tk.Misc, has_canvas_image: bool) -> None:
        self.has_canvas_image = has_canvas_image
        super().__init__(parent, title="CLIP zero-shot classification (Set 10.1)")

    def body(self, master: tk.Frame) -> tk.Widget:
        self.model_name = tk.StringVar(value=DEFAULT_CLIP_MODEL)
        self.template = tk.StringVar(value=DEFAULT_TEMPLATE)
        self.use_ensemble = tk.BooleanVar(value=False)
        self.image_path = tk.StringVar(value="")

        # Classes text box (arbitrary number of classes & arbitrary text per line)
        cls_frame = ttk.LabelFrame(master, text="Class descriptions (one per line — arbitrary number & arbitrary text)")
        cls_frame.grid(row=0, column=0, columnspan=2, sticky="we", pady=(0, 6))

        preset_row = ttk.Frame(cls_frame)
        preset_row.grid(row=0, column=0, sticky="we", padx=6, pady=(4, 2))
        ttk.Label(preset_row, text="Presets:").pack(side="left", padx=(0, 4))
        for preset_name in CLASS_PRESETS:
            ttk.Button(
                preset_row,
                text=preset_name,
                width=9,
                command=lambda name=preset_name: self._apply_preset(name),
            ).pack(side="left", padx=2)

        self.classes_text = tk.Text(cls_frame, width=56, height=6, wrap="word")
        self.classes_text.grid(row=1, column=0, padx=6, pady=(2, 6), sticky="we")
        self.classes_text.insert("1.0", "cat\ndog\ncoffee\ncar\nperson")

        # Prompt template + ensemble option
        prompt_frame = ttk.LabelFrame(master, text='Prompt template (use "{}" as placeholder, or "{}" alone for raw text)')
        prompt_frame.grid(row=1, column=0, columnspan=2, sticky="we", pady=(0, 6))
        tmpl_combo = ttk.Combobox(prompt_frame, textvariable=self.template, values=TEMPLATE_PRESETS, width=52)
        tmpl_combo.grid(row=0, column=0, padx=6, pady=(4, 2), sticky="we")
        ttk.Checkbutton(
            prompt_frame,
            text=f"Prompt ensembling (average {len(ENSEMBLE_TEMPLATES)} templates for higher accuracy)",
            variable=self.use_ensemble,
        ).grid(row=1, column=0, sticky="w", padx=6, pady=(0, 4))

        # CLIP model selector
        model_frame = ttk.LabelFrame(master, text="Pretrained CLIP model (downloaded from HuggingFace on first use)")
        model_frame.grid(row=2, column=0, columnspan=2, sticky="we", pady=(0, 6))
        ttk.Combobox(
            model_frame,
            textvariable=self.model_name,
            values=CLIP_MODELS,
            width=52,
        ).grid(row=0, column=0, padx=6, pady=4, sticky="we")

        # Image source
        img_label = (
            "Image to classify (leave blank to use current canvas image)"
            if self.has_canvas_image
            else "Image to classify (required when no image is open on canvas)"
        )
        img_frame = ttk.LabelFrame(master, text=img_label)
        img_frame.grid(row=3, column=0, columnspan=2, sticky="we")
        ttk.Entry(img_frame, textvariable=self.image_path, width=48).grid(row=0, column=0, padx=6, pady=4)
        ttk.Button(img_frame, text="Browse…", command=self._browse_image).grid(row=0, column=1, padx=(0, 6))
        return self.classes_text

    def _apply_preset(self, name: str) -> None:
        labels, tmpl = CLASS_PRESETS[name]
        self.classes_text.delete("1.0", "end")
        self.classes_text.insert("1.0", "\n".join(labels))
        self.template.set(tmpl)

    def _browse_image(self) -> None:
        initial = str(DEFAULT_SAMPLE_IMG_DIR) if DEFAULT_SAMPLE_IMG_DIR.is_dir() else str(PROJECT_ROOT)
        chosen = filedialog.askopenfilename(
            title="Select image to classify with CLIP",
            initialdir=initial,
            filetypes=IMAGE_FILETYPES,
            parent=self,
        )
        if chosen:
            self.image_path.set(chosen)

    def validate(self) -> bool:
        try:
            labels = parse_class_labels(self.classes_text.get("1.0", "end"))
            model_name = self.model_name.get().strip()
            if not model_name:
                raise ValueError("Specify a CLIP model name (e.g. openai/clip-vit-base-patch32).")
            img_str = self.image_path.get().strip()
            if not img_str and not self.has_canvas_image:
                raise ValueError("Open an image on the canvas or browse for an image file.")
            if img_str and not Path(img_str).is_file():
                raise ValueError("The selected image file does not exist.")
            self._settings = ClipZeroShotSettings(
                labels=tuple(labels),
                template=self.template.get(),
                use_ensemble=bool(self.use_ensemble.get()),
                model_name=model_name,
                image_path=img_str,
            )
        except ValueError as error:
            messagebox.showerror(self.title(), str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = self._settings


class ClipZeroShotTool(ForensicsTool):
    tool_id = "clip_zero_shot"
    title = "CLIP zero-shot classification"
    category = CATEGORY
    description = (
        "Set 10.1: classify any image using OpenAI CLIP with an arbitrary number of classes "
        "and arbitrary text descriptions (no retraining required)."
    )
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        settings = ClipZeroShotDialog(parent, has_canvas_image=document.current is not None).result
        if settings is None:
            return None

        if settings.image_path:
            try:
                with Image.open(settings.image_path) as opened:
                    query_image = opened.copy()
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError(f"Could not open image: {exc}") from exc
            image_title = Path(settings.image_path).stem
            image_source = settings.image_path
        else:
            assert document.current is not None
            query_image = document.current
            image_title = document.path.stem if document.path else "canvas image"
            image_source = str(document.path) if document.path else "Current canvas image"

        with ProgressPopup(parent, "CLIP zero-shot classification") as progress:
            model, processor, device = progress.run(
                f"Loading {settings.model_name} (downloads on first use)…",
                lambda: load_clip_model(settings.model_name),
            )
            result = progress.run(
                f"Scoring {len(settings.labels)} text classes with CLIP ({device})…",
                lambda: classify_zero_shot(
                    query_image,
                    list(settings.labels),
                    model,
                    processor,
                    device,
                    template=settings.template,
                    use_ensemble=settings.use_ensemble,
                ),
            )

        fig = zero_shot_figure(query_image, result, title=image_title)
        details: dict[str, Any] = {
            "Operation": "CLIP Zero-Shot Classification (Set 10.1)",
            "Model": settings.model_name,
            "Device": device,
            "Image": image_source,
            "Classes": len(result.labels),
            "Prompting": result.template_label,
            "Predicted class": result.predicted_label,
            "Top probability": f"{result.confidence:.2%}",
        }
        order = np.argsort(-result.probabilities)
        for idx in order:
            details[f"  {result.labels[idx]}"] = (
                f"p={result.probabilities[idx]:.4f}  (cos sim={result.similarities[idx]:.3f})"
            )

        return ToolResult(
            image=figure_to_image(fig),
            message=f"CLIP ({result.predicted_label}: {result.confidence:.1%}) across {len(result.labels)} classes.",
            details=details,
        )


# ---------------------------------------------------------------- Extra 1: Text-to-Image Search (§1.4)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
TOP_K_RANGE = (1, 12)
MAX_GALLERY_RANGE = (1, 500)
GRID_SIZE_RANGE = (2, 7)
CROP_SCALE_RANGE = (0.30, 0.85)

# Cache gallery embeddings by (folder, model_name, max_images) so repeated text queries are instant.
_GALLERY_CACHE: dict[tuple[str, str, int], tuple[list[Path], np.ndarray]] = {}


@dataclass(frozen=True)
class ClipTextSearchSettings:
    folder: str
    query: str
    top_k: int = 4
    max_images: int = 100
    model_name: str = DEFAULT_CLIP_MODEL


def list_gallery_images(folder: Path, max_images: int = 100) -> list[Path]:
    """Return sorted image files inside ``folder`` (capped at ``max_images``)."""
    paths = sorted(
        (p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )
    return paths[:max_images] if max_images > 0 else paths


def rank_gallery(
    query_emb: np.ndarray,
    gallery_emb: np.ndarray,
    paths: list[Path],
    top_k: int = 4,
) -> list[tuple[Path, float]]:
    """Rank ``paths`` by descending cosine similarity to ``query_emb``."""
    q = np.asarray(query_emb, dtype=np.float64).reshape(1, -1)
    g = np.asarray(gallery_emb, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    g = g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)
    sims = (q @ g.T)[0]
    order = np.argsort(-sims)[: min(top_k, len(paths))]
    return [(paths[int(i)], float(sims[int(i)])) for i in order]


def embed_folder_gallery(
    folder: Path,
    model: Any,
    processor: Any,
    device: str,
    *,
    model_name: str = DEFAULT_CLIP_MODEL,
    max_images: int = 100,
    batch_size: int = 16,
    use_cache: bool = True,
) -> tuple[list[Path], np.ndarray]:
    """Load & embed images in ``folder`` (cached by folder, model, and max_images)."""
    key = (str(Path(folder).resolve()), model_name, int(max_images))
    if use_cache and key in _GALLERY_CACHE:
        return _GALLERY_CACHE[key]

    paths = list_gallery_images(folder, max_images=max_images)
    if not paths:
        raise ValueError(f"No images found in {folder}.")

    valid_paths: list[Path] = []
    pil_batch: list[Image.Image] = []
    emb_chunks: list[np.ndarray] = []

    for path in paths:
        try:
            with Image.open(path) as opened:
                img = opened.convert("RGB")
        except (OSError, UnidentifiedImageError):
            continue
        valid_paths.append(path)
        pil_batch.append(img)
        if len(pil_batch) >= batch_size:
            emb_chunks.append(embed_images(pil_batch, model, processor, device))
            pil_batch.clear()
    if pil_batch:
        emb_chunks.append(embed_images(pil_batch, model, processor, device))

    if not valid_paths:
        raise ValueError(f"Could not open any valid images in {folder}.")

    gallery_emb = np.concatenate(emb_chunks, axis=0)
    if use_cache:
        _GALLERY_CACHE[key] = (valid_paths, gallery_emb)
    return valid_paths, gallery_emb


def text_search_figure(ranked: list[tuple[Path, float]], query: str) -> Figure:
    """Grid of Top-K matching images with cosine similarity scores (matches CLIP_playground §1.4)."""
    k = len(ranked)
    cols = min(k, 4)
    rows, cols = grid_shape(k, columns=cols)
    fig = Figure(figsize=(3.3 * cols, 3.3 * rows + 0.6), layout="constrained")
    for idx, (path, sim) in enumerate(ranked, start=1):
        ax = fig.add_subplot(rows, cols, idx)
        with Image.open(path) as opened:
            ax.imshow(np.asarray(opened.convert("RGB")))
        ax.set_title(f"#{idx} {path.stem[:22]}\nsim = {sim:.3f}", fontsize=9.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle(f'CLIP Text-to-Image Search — query: "{query}"', fontsize=11)
    return fig


class ClipTextSearchDialog(simpledialog.Dialog):
    """Dialog for Set 10 extra: CLIP text-to-image retrieval across a folder."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, title="CLIP text-to-image search (Set 10 extra)")

    def body(self, master: tk.Frame) -> tk.Widget:
        default_dir = str(DEFAULT_SAMPLE_IMG_DIR) if DEFAULT_SAMPLE_IMG_DIR.is_dir() else str(PROJECT_ROOT)
        self.folder = tk.StringVar(value=default_dir)
        self.query = tk.StringVar(value="a ship on blue water")
        self.top_k = tk.StringVar(value="4")
        self.max_images = tk.StringVar(value="100")
        self.model_name = tk.StringVar(value=DEFAULT_CLIP_MODEL)

        q_frame = ttk.LabelFrame(master, text="Natural-language search query")
        q_frame.grid(row=0, column=0, columnspan=2, sticky="we", pady=(0, 6))
        q_entry = ttk.Entry(q_frame, textvariable=self.query, width=54)
        q_entry.grid(row=0, column=0, padx=6, pady=4, sticky="we")

        f_frame = ttk.LabelFrame(master, text="Image folder to search")
        f_frame.grid(row=1, column=0, columnspan=2, sticky="we", pady=(0, 6))
        ttk.Entry(f_frame, textvariable=self.folder, width=48).grid(row=0, column=0, padx=6, pady=4)
        ttk.Button(f_frame, text="Browse…", command=self._browse_folder).grid(row=0, column=1, padx=(0, 6))

        opts = ttk.LabelFrame(master, text="Search options")
        opts.grid(row=2, column=0, columnspan=2, sticky="we", pady=(0, 6))
        spin_row(opts, 0, "Top-K results:", self.top_k, TOP_K_RANGE, 1)
        spin_row(opts, 1, "Max images to index:", self.max_images, MAX_GALLERY_RANGE, 10)

        m_frame = ttk.LabelFrame(master, text="Pretrained CLIP model")
        m_frame.grid(row=3, column=0, columnspan=2, sticky="we")
        ttk.Combobox(m_frame, textvariable=self.model_name, values=CLIP_MODELS, width=52).grid(
            row=0, column=0, padx=6, pady=4, sticky="we"
        )
        return q_entry

    def _browse_folder(self) -> None:
        chosen = filedialog.askdirectory(title="Select image folder", initialdir=self.folder.get() or str(PROJECT_ROOT), parent=self)
        if chosen:
            self.folder.set(chosen)

    def validate(self) -> bool:
        try:
            query = self.query.get().strip()
            if not query:
                raise ValueError("Enter a natural-language search query.")
            folder = self.folder.get().strip()
            if not folder or not Path(folder).is_dir():
                raise ValueError("Choose an existing folder containing images.")
            model_name = self.model_name.get().strip()
            if not model_name:
                raise ValueError("Specify a CLIP model name.")
            self._settings = ClipTextSearchSettings(
                folder=folder,
                query=query,
                top_k=read_number(self.top_k, "Top-K results", TOP_K_RANGE, int),
                max_images=read_number(self.max_images, "Max images", MAX_GALLERY_RANGE, int),
                model_name=model_name,
            )
        except ValueError as error:
            messagebox.showerror(self.title(), str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = self._settings


class ClipTextSearchTool(ForensicsTool):
    tool_id = "clip_text_search"
    title = "CLIP text-to-image search"
    category = CATEGORY
    description = (
        "Set 10 extra: type any natural-language query and retrieve the most similar images "
        "from a folder using CLIP's shared vision-language embedding space."
    )
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        settings = ClipTextSearchDialog(parent).result
        if settings is None:
            return None

        with ProgressPopup(parent, "CLIP text-to-image search") as progress:
            model, processor, device = progress.run(
                f"Loading {settings.model_name}…",
                lambda: load_clip_model(settings.model_name),
            )
            paths, gallery_emb = progress.run(
                f"Embedding images in {Path(settings.folder).name} (cached after 1st run)…",
                lambda: embed_folder_gallery(
                    Path(settings.folder),
                    model,
                    processor,
                    device,
                    model_name=settings.model_name,
                    max_images=settings.max_images,
                ),
            )
            query_emb = progress.run(
                f'Encoding query "{settings.query}"…',
                lambda: embed_texts([settings.query], model, processor, device),
            )

        ranked = rank_gallery(query_emb, gallery_emb, paths, top_k=settings.top_k)
        fig = text_search_figure(ranked, settings.query)
        details: dict[str, Any] = {
            "Operation": "CLIP Text-to-Image Search (Set 10 extra)",
            "Model": settings.model_name,
            "Device": device,
            "Query": settings.query,
            "Folder": settings.folder,
            "Indexed images": len(paths),
            "Top-K shown": len(ranked),
        }
        for idx, (path, sim) in enumerate(ranked, start=1):
            details[f"  #{idx} {path.name}"] = f"cos sim = {sim:.4f}"

        best_path, best_sim = ranked[0]
        return ToolResult(
            image=figure_to_image(fig),
            message=f'Top match for "{settings.query}": {best_path.name} (sim={best_sim:.3f}).',
            details=details,
        )


# ---------------------------------------------------------------- Extra 2: CLIP Spatial Heatmap


@dataclass(frozen=True)
class ClipSpatialHeatmapSettings:
    query: str
    template: str = DEFAULT_TEMPLATE
    grid_size: int = 4
    crop_scale: float = 0.50
    model_name: str = DEFAULT_CLIP_MODEL
    image_path: str = ""  # empty = use current canvas image


def generate_sliding_windows(
    width: int,
    height: int,
    *,
    grid_size: int = 4,
    crop_scale: float = 0.50,
) -> list[tuple[int, int, int, int]]:
    """Return ``grid_size × grid_size`` overlapping ``(x1, y1, x2, y2)`` boxes covering ``(width, height)``."""
    cw = max(1, int(round(width * crop_scale)))
    ch = max(1, int(round(height * crop_scale)))
    xs = np.linspace(0, max(width - cw, 0), grid_size)
    ys = np.linspace(0, max(height - ch, 0), grid_size)
    boxes: list[tuple[int, int, int, int]] = []
    for y in ys:
        for x in xs:
            x1, y1 = int(round(x)), int(round(y))
            boxes.append((x1, y1, min(x1 + cw, width), min(y1 + ch, height)))
    return boxes


def aggregate_window_scores(
    width: int,
    height: int,
    boxes: list[tuple[int, int, int, int]],
    scores: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Average overlapping window similarities per pixel and min-max normalize to ``[0, 1]``."""
    accum = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.float64)
    for (x1, y1, x2, y2), score in zip(boxes, scores):
        accum[y1:y2, x1:x2] += float(score)
        counts[y1:y2, x1:x2] += 1.0
    raw = np.divide(accum, np.maximum(counts, 1.0))
    lo, hi = float(raw.min()), float(raw.max())
    norm = (raw - lo) / (hi - lo) if hi > lo + 1e-9 else np.zeros_like(raw)
    return norm.astype(np.float32), lo, hi


def compute_spatial_heatmap(
    image: Image.Image,
    query: str,
    model: Any,
    processor: Any,
    device: str,
    *,
    template: str = DEFAULT_TEMPLATE,
    grid_size: int = 4,
    crop_scale: float = 0.50,
) -> tuple[np.ndarray, float, float, str]:
    """Compute a normalized ``(H, W)`` heatmap showing where CLIP matches ``query`` inside ``image``."""
    rgb = image.convert("RGB")
    boxes = generate_sliding_windows(rgb.width, rgb.height, grid_size=grid_size, crop_scale=crop_scale)
    crops = [rgb.crop(box) for box in boxes]
    prompt = format_prompt(query, template)
    crop_embs = embed_images(crops, model, processor, device)  # (G*G, D)
    txt_emb = embed_texts([prompt], model, processor, device)  # (1, D)
    sims = (crop_embs @ txt_emb.T)[:, 0]  # (G*G,)
    heatmap, lo, hi = aggregate_window_scores(rgb.width, rgb.height, boxes, sims)
    return heatmap, lo, hi, prompt


def spatial_heatmap_figure(
    image: Image.Image,
    heatmap: np.ndarray,
    prompt: str,
    sim_min: float,
    sim_max: float,
) -> Figure:
    """3-panel figure: Original Image | CLIP Spatial Heatmap | Overlay with colorbar legend."""
    rgb = np.asarray(image.convert("RGB"))
    fig = Figure(figsize=(14.5, 4.8), layout="constrained")
    ax0 = fig.add_subplot(1, 3, 1)
    ax0.imshow(rgb)
    ax0.set_title("Original image", fontsize=10.5)
    ax0.axis("off")

    ax1 = fig.add_subplot(1, 3, 2)
    mappable = ax1.imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
    ax1.set_title(f"CLIP similarity map\n(cos sim {sim_min:.3f} → {sim_max:.3f})", fontsize=10)
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 3)
    ax2.imshow(rgb)
    ax2.imshow(heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    ax2.set_title("Overlay", fontsize=10.5)
    ax2.axis("off")

    cbar = fig.colorbar(mappable, ax=[ax1, ax2], location="right", fraction=0.025, pad=0.01)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0 (low)", "0.25", "0.5", "0.75", "1 (high)"])
    cbar.set_label("relative CLIP similarity\nred = matches text, blue = weak match", fontsize=9)
    fig.suptitle(f'Where does CLIP see "{prompt}"?', fontsize=11.5, fontweight="bold")
    return fig


class ClipSpatialHeatmapDialog(simpledialog.Dialog):
    """Dialog for Set 10 extra: CLIP spatial similarity heatmap."""

    def __init__(self, parent: tk.Misc, has_canvas_image: bool) -> None:
        self.has_canvas_image = has_canvas_image
        super().__init__(parent, title="CLIP spatial heatmap (Set 10 extra)")

    def body(self, master: tk.Frame) -> tk.Widget:
        self.query = tk.StringVar(value="cat")
        self.template = tk.StringVar(value=DEFAULT_TEMPLATE)
        self.grid_size = tk.StringVar(value="4")
        self.crop_scale = tk.StringVar(value="0.5")
        self.model_name = tk.StringVar(value=DEFAULT_CLIP_MODEL)
        self.image_path = tk.StringVar(value="")

        q_frame = ttk.LabelFrame(master, text="Concept / text to locate in the image")
        q_frame.grid(row=0, column=0, columnspan=2, sticky="we", pady=(0, 6))
        q_entry = ttk.Entry(q_frame, textvariable=self.query, width=54)
        q_entry.grid(row=0, column=0, padx=6, pady=4, sticky="we")

        t_frame = ttk.LabelFrame(master, text='Prompt template (use "{}" alone for raw sentence)')
        t_frame.grid(row=1, column=0, columnspan=2, sticky="we", pady=(0, 6))
        ttk.Combobox(t_frame, textvariable=self.template, values=TEMPLATE_PRESETS, width=52).grid(
            row=0, column=0, padx=6, pady=4, sticky="we"
        )

        opts = ttk.LabelFrame(master, text="Sliding-window grid")
        opts.grid(row=2, column=0, columnspan=2, sticky="we", pady=(0, 6))
        spin_row(opts, 0, "Grid resolution (N × N crops):", self.grid_size, GRID_SIZE_RANGE, 1)
        spin_row(opts, 1, "Crop scale (fraction of image):", self.crop_scale, CROP_SCALE_RANGE, 0.05)

        m_frame = ttk.LabelFrame(master, text="Pretrained CLIP model")
        m_frame.grid(row=3, column=0, columnspan=2, sticky="we", pady=(0, 6))
        ttk.Combobox(m_frame, textvariable=self.model_name, values=CLIP_MODELS, width=52).grid(
            row=0, column=0, padx=6, pady=4, sticky="we"
        )

        img_label = (
            "Image (leave blank to use current canvas image)"
            if self.has_canvas_image
            else "Image (required when no image is open on canvas)"
        )
        img_frame = ttk.LabelFrame(master, text=img_label)
        img_frame.grid(row=4, column=0, columnspan=2, sticky="we")
        ttk.Entry(img_frame, textvariable=self.image_path, width=48).grid(row=0, column=0, padx=6, pady=4)
        ttk.Button(img_frame, text="Browse…", command=self._browse_image).grid(row=0, column=1, padx=(0, 6))
        return q_entry

    def _browse_image(self) -> None:
        initial = str(DEFAULT_SAMPLE_IMG_DIR) if DEFAULT_SAMPLE_IMG_DIR.is_dir() else str(PROJECT_ROOT)
        chosen = filedialog.askopenfilename(
            title="Select image for CLIP heatmap",
            initialdir=initial,
            filetypes=IMAGE_FILETYPES,
            parent=self,
        )
        if chosen:
            self.image_path.set(chosen)

    def validate(self) -> bool:
        try:
            query = self.query.get().strip()
            if not query:
                raise ValueError("Enter a concept or text phrase to locate.")
            model_name = self.model_name.get().strip()
            if not model_name:
                raise ValueError("Specify a CLIP model name.")
            img_str = self.image_path.get().strip()
            if not img_str and not self.has_canvas_image:
                raise ValueError("Open an image on the canvas or browse for an image file.")
            if img_str and not Path(img_str).is_file():
                raise ValueError("The selected image file does not exist.")
            self._settings = ClipSpatialHeatmapSettings(
                query=query,
                template=self.template.get(),
                grid_size=read_number(self.grid_size, "Grid resolution", GRID_SIZE_RANGE, int),
                crop_scale=read_number(self.crop_scale, "Crop scale", CROP_SCALE_RANGE, float),
                model_name=model_name,
                image_path=img_str,
            )
        except ValueError as error:
            messagebox.showerror(self.title(), str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = self._settings


class ClipSpatialHeatmapTool(ForensicsTool):
    tool_id = "clip_spatial_heatmap"
    title = "CLIP spatial heatmap (where is <text>?)"
    category = CATEGORY
    description = (
        "Set 10 extra: slide an overlapping crop grid over the image, score each region against "
        "a text prompt with CLIP, and overlay a heatmap showing where CLIP sees that concept."
    )
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        settings = ClipSpatialHeatmapDialog(parent, has_canvas_image=document.current is not None).result
        if settings is None:
            return None

        if settings.image_path:
            try:
                with Image.open(settings.image_path) as opened:
                    query_image = opened.copy()
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError(f"Could not open image: {exc}") from exc
            image_source = settings.image_path
        else:
            assert document.current is not None
            query_image = document.current
            image_source = str(document.path) if document.path else "Current canvas image"

        n_crops = settings.grid_size * settings.grid_size
        with ProgressPopup(parent, "CLIP spatial heatmap") as progress:
            model, processor, device = progress.run(
                f"Loading {settings.model_name}…",
                lambda: load_clip_model(settings.model_name),
            )
            heatmap, sim_min, sim_max, prompt = progress.run(
                f'Scoring {n_crops} overlapping regions for "{settings.query}"…',
                lambda: compute_spatial_heatmap(
                    query_image,
                    settings.query,
                    model,
                    processor,
                    device,
                    template=settings.template,
                    grid_size=settings.grid_size,
                    crop_scale=settings.crop_scale,
                ),
            )

        fig = spatial_heatmap_figure(query_image, heatmap, prompt, sim_min, sim_max)
        details: dict[str, Any] = {
            "Operation": "CLIP Spatial Heatmap (Set 10 extra)",
            "Model": settings.model_name,
            "Device": device,
            "Image": image_source,
            "Prompt": prompt,
            "Sliding grid": f"{settings.grid_size} × {settings.grid_size} ({n_crops} crops, scale={settings.crop_scale:.2f})",
            "Cosine similarity range": f"{sim_min:.4f} – {sim_max:.4f}",
        }
        return ToolResult(
            image=figure_to_image(fig),
            message=f'CLIP spatial heatmap for "{prompt}" (cos sim {sim_min:.3f} → {sim_max:.3f}).',
            details=details,
        )


__all__ = [
    "CATEGORY",
    "CLASS_PRESETS",
    "CLIP_MODELS",
    "ClipSpatialHeatmapDialog",
    "ClipSpatialHeatmapSettings",
    "ClipSpatialHeatmapTool",
    "ClipTextSearchDialog",
    "ClipTextSearchSettings",
    "ClipTextSearchTool",
    "ClipZeroShotDialog",
    "ClipZeroShotResult",
    "ClipZeroShotSettings",
    "ClipZeroShotTool",
    "DEFAULT_CLIP_MODEL",
    "DEFAULT_TEMPLATE",
    "ENSEMBLE_TEMPLATES",
    "TEMPLATE_PRESETS",
    "aggregate_window_scores",
    "classify_zero_shot",
    "compute_spatial_heatmap",
    "compute_zero_shot_scores",
    "embed_folder_gallery",
    "embed_images",
    "embed_texts",
    "format_prompt",
    "generate_sliding_windows",
    "list_gallery_images",
    "load_clip_model",
    "parse_class_labels",
    "rank_gallery",
    "spatial_heatmap_figure",
    "text_search_figure",
    "zero_shot_figure",
]
