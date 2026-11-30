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
from .eigenfaces import figure_to_image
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


__all__ = [
    "CATEGORY",
    "CLASS_PRESETS",
    "CLIP_MODELS",
    "ClipZeroShotDialog",
    "ClipZeroShotResult",
    "ClipZeroShotSettings",
    "ClipZeroShotTool",
    "DEFAULT_CLIP_MODEL",
    "DEFAULT_TEMPLATE",
    "ENSEMBLE_TEMPLATES",
    "TEMPLATE_PRESETS",
    "classify_zero_shot",
    "compute_zero_shot_scores",
    "embed_images",
    "embed_texts",
    "format_prompt",
    "load_clip_model",
    "parse_class_labels",
    "zero_shot_figure",
]
