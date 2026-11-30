"""Unit tests for Set 10.1: CLIP zero-shot classification."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools import build_tool_registry
from forensics_app.tools.clip_zero_shot import (
    CATEGORY,
    ClipZeroShotResult,
    ClipZeroShotSettings,
    ClipZeroShotTool,
    compute_zero_shot_scores,
    format_prompt,
    parse_class_labels,
    zero_shot_figure,
)


class Set10ClipTests(unittest.TestCase):
    def test_clip_tool_is_registered_under_set10(self) -> None:
        grouped = dict(build_tool_registry().categories())
        self.assertIn(CATEGORY, grouped)
        ids = [tool.tool_id for tool in grouped[CATEGORY]]
        self.assertEqual(ids, ["clip_zero_shot"])
        self.assertFalse(grouped[CATEGORY][0].requires_image)

    def test_parse_class_labels_multiline_and_comma(self) -> None:
        self.assertEqual(parse_class_labels("one cat\ntwo cats\n\nthree cats\none cat"), ["one cat", "two cats", "three cats"])
        self.assertEqual(parse_class_labels("coffee, tea, soup, hot chocolate"), ["coffee", "tea", "soup", "hot chocolate"])
        # Arbitrary text containing commas across multiple lines stays intact per line
        self.assertEqual(
            parse_class_labels("a cat, sleeping on a pink sofa\na dog, running on grass"),
            ["a cat, sleeping on a pink sofa", "a dog, running on grass"],
        )
        with self.assertRaises(ValueError):
            parse_class_labels("   \n  ")

    def test_format_prompt_variants(self) -> None:
        self.assertEqual(format_prompt("coffee", "a photo of a {}."), "a photo of a coffee.")
        self.assertEqual(format_prompt("two cats", "a photo of {}."), "a photo of two cats.")
        self.assertEqual(format_prompt("two cats on a pink sofa", "{}"), "two cats on a pink sofa")
        self.assertEqual(format_prompt("two cats on a pink sofa", ""), "two cats on a pink sofa")

    def test_compute_zero_shot_scores_and_figure(self) -> None:
        img_emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        txt_emb = np.array(
            [
                [0.98, 0.2, 0.0],   # closest to image
                [0.0, 1.0, 0.0],    # orthogonal
                [-1.0, 0.0, 0.0],   # opposite
            ],
            dtype=np.float32,
        )
        probs, sims = compute_zero_shot_scores(img_emb, txt_emb, logit_scale=10.0)
        self.assertEqual(probs.shape, (3,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
        self.assertEqual(int(np.argmax(probs)), 0)
        self.assertGreater(float(sims[0]), float(sims[1]))
        self.assertGreater(float(sims[1]), float(sims[2]))

        res = ClipZeroShotResult(
            labels=("coffee", "tea", "soup"),
            prompts=("a photo of a coffee.", "a photo of a tea.", "a photo of a soup."),
            probabilities=probs,
            similarities=sims,
            template_label='template: "a photo of a {}."',
            model_name="openai/clip-vit-base-patch32",
        )
        fig = zero_shot_figure(Image.new("RGB", (64, 48), "brown"), res, title="coffee")
        self.assertEqual(len(fig.axes), 2)

    def test_clip_tool_run_with_mocked_model_and_dialog(self) -> None:
        doc = ImageDocument()
        doc.current = Image.new("RGB", (64, 64), "pink")
        settings = ClipZeroShotSettings(
            labels=("two cats", "three cats", "one cat", "no cats"),
            template="a photo of {}.",
            use_ensemble=False,
        )
        fake_result = ClipZeroShotResult(
            labels=settings.labels,
            prompts=tuple(f"a photo of {l}." for l in settings.labels),
            probabilities=np.array([0.76, 0.21, 0.02, 0.01]),
            similarities=np.array([0.31, 0.28, 0.22, 0.19]),
            template_label='template: "a photo of {}."',
            model_name="openai/clip-vit-base-patch32",
        )
        with (
            patch("forensics_app.tools.clip_zero_shot.ClipZeroShotDialog") as mock_dlg,
            patch("forensics_app.tools.clip_zero_shot.load_clip_model", return_value=(object(), object(), "cpu")),
            patch("forensics_app.tools.clip_zero_shot.classify_zero_shot", return_value=fake_result),
        ):
            mock_dlg.return_value.result = settings
            result = ClipZeroShotTool().run(None, doc)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertIsNotNone(result.image)
        self.assertEqual(result.details["Predicted class"], "two cats")
        self.assertEqual(result.details["Classes"], 4)
        self.assertIn("two cats", result.message)


if __name__ == "__main__":
    unittest.main()
