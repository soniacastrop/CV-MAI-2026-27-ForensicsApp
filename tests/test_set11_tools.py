"""Unit tests for Set 11.1 (U-Net segmentation): dataset helpers, Dice, training/saving/loading and both tools."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools import build_tool_registry
from forensics_app.tools import unet_segmentation as U

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _write_tray(root: Path, n_train: int = 6, n_test: int = 2) -> Path:
    """A tiny TrayDataset: dark tray (class 1) with a bright square of food (class 20 = carrot)."""
    for split, n in (("Train", n_train), ("Test", n_test)):
        (root / f"X{split}").mkdir(parents=True)
        (root / f"y{split}").mkdir()
        for k in range(n):
            mask = np.ones((32, 48), np.uint8)
            mask[8 + k % 3:20 + k % 3, 10:26] = 20
            image = np.full((32, 48, 3), 40, np.uint8)
            image[mask == 20] = (230, 120, 30)
            Image.fromarray(image).save(root / f"X{split}" / f"{k:03d}a.jpg", quality=95)
            Image.fromarray(mask).save(root / f"y{split}" / f"{k:03d}a.png")
    return root


class Set11RegistryTests(unittest.TestCase):
    def test_tools_registered(self) -> None:
        grouped = dict(build_tool_registry().categories())
        self.assertEqual([t.tool_id for t in grouped[U.CATEGORY]], ["unet_train", "unet_segment", "unet_insight"])
        for tool in grouped[U.CATEGORY]:
            self.assertFalse(tool.requires_image)


class Set11HelperTests(unittest.TestCase):
    def test_pairs_masks_and_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_tray(Path(tmp))
            train, test = U.tray_splits(root)
            self.assertEqual((len(train), len(test)), (6, 2))
            self.assertEqual(U.mask_path_for(root / "XTest" / "000a.jpg"), root / "yTest" / "000a.png")
            self.assertIsNone(U.mask_path_for(root / "elsewhere" / "000a.jpg"))
            X, Y = U.load_pairs(train, (16, 24), "binary")
            self.assertEqual(X.shape, (6, 16, 24, 3))
            self.assertEqual(set(np.unique(Y)), {0, 1})
            _, Ym = U.load_pairs(train, (16, 24), "multiclass")
            self.assertEqual(set(np.unique(Ym)), {1, 20})  # NEAREST keeps the original class values

    def test_to_target_binary_split(self) -> None:
        mask = np.array([[0, 1, 2, 3, 4, 5, 20, 42]])
        np.testing.assert_array_equal(U.to_target(mask, "binary"), [[0, 0, 0, 0, 0, 1, 1, 1]])

    def test_dice_matches_notebook_example(self) -> None:
        P = np.array([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        G = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertAlmostEqual(U.dice_score(P, G, "binary"), 0.5)
        self.assertEqual(U.dice_score(np.zeros((2, 2)), np.zeros((2, 2)), "binary"), 1.0)
        self.assertAlmostEqual(U.iou_from_dice(0.5), 1 / 3)
        multi = U.per_class_dice(np.array([[0, 5, 5, 7]]), np.array([[0, 5, 7, 7]]))
        self.assertEqual(multi, {5: 2 / 3, 7: 2 / 3})

    def test_pca_rgb_and_alignment(self) -> None:
        act = np.zeros((4, 6, 8))
        act[0, :, :4] = 1.0  # left half
        act[1, :3] = 2.0  # top half
        rgb, ratio = U.pca_rgb(act)
        self.assertEqual(rgb.shape, (6, 8, 3))
        self.assertTrue(((rgb >= 0) & (rgb <= 1)).all())
        self.assertAlmostEqual(ratio, 1.0)  # only 2 non-constant channels: 3 components explain everything
        mask = np.zeros((12, 16), bool)
        mask[:, :8] = True
        r = U.channel_alignment(act, mask)
        self.assertAlmostEqual(r[0], 1.0)
        self.assertAlmostEqual(r[1], 0.0)
        self.assertEqual(r[2], 0.0)  # flat channel
        self.assertTrue(np.isnan(U.channel_alignment(act, np.zeros((6, 8), bool))).all())

    def test_error_codes_and_border_stats(self) -> None:
        gt = np.zeros((40, 40), np.int64)
        gt[5:35, 5:35] = 5
        pred = gt.copy()
        pred[5, 5:11] = 0  # missed pixels on the border
        pred[20, 20] = 7  # wrong class inside
        pred[0, 0] = 6  # false positive
        codes = U.error_codes(pred, gt)
        self.assertEqual(codes[5, 6], 4)
        self.assertEqual(codes[20, 20], 2)
        self.assertEqual(codes[0, 0], 3)
        self.assertEqual(codes[10, 10], 1)
        self.assertEqual(codes[39, 39], 0)
        dist = U.border_distance(gt)
        self.assertEqual(dist[5, 7], 0)
        self.assertGreater(dist[20, 20], 10)
        self.assertTrue(np.isinf(U.border_distance(np.zeros((3, 3)))).all())
        conf = np.where(pred != gt, 0.6, 0.95)
        stats = U.error_stats(pred, gt, conf)
        self.assertAlmostEqual(stats.error_rate, 8 / 1600)
        self.assertAlmostEqual(stats.conf_wrong, 0.6)
        self.assertAlmostEqual(stats.conf_correct, 0.95)
        self.assertGreater(stats.errors_near_border, stats.area_near_border)
        self.assertEqual(sum(b[3] for b in stats.bins), 1600)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class Set11ModelTests(unittest.TestCase):
    def test_unet_shapes_and_loss(self) -> None:
        import torch

        net = U.build_unet(out_ch=1, base=4)
        out = net(torch.zeros(2, 3, 16, 24))
        self.assertEqual(tuple(out.shape), (2, 1, 16, 24))
        self.assertGreater(U.loss_fn(out, torch.zeros(2, 16, 24), "binary").item(), 0)
        multi = U.build_unet(out_ch=len(U.CLASS_NAMES), base=4)(torch.zeros(1, 3, 16, 24))
        self.assertGreater(U.loss_fn(multi, torch.ones(1, 16, 24, dtype=torch.long), "multiclass").item(), 0)

    def test_train_save_load_segment_and_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_tray(Path(tmp) / "TrayDataset")
            out = Path(tmp) / "models" / "unet.pt"
            settings = U.TrainSettings(dataset_dir=str(root), output_path=str(out), epochs=2, batch_size=4,
                                       height=16, width=24, base=4, lr=0.01)
            result = self._run(U.UNetTrainTool(), "TrainDialog", settings, ImageDocument())
            self.assertTrue(out.is_file())
            self.assertIn("saved to unet.pt", result.message)
            self.assertIn("Test Dice", result.details)

            model = U.load_segmentation_model(out, use_cache=False)
            self.assertEqual((model.task, model.input_size, model.n_classes), ("binary", (16, 24), 2))
            self.assertEqual(len(model.meta["history"]["val_dice"]), 2)
            labels, conf = U.segment(model, Image.new("RGB", (48, 32)))
            self.assertEqual(labels.shape, (32, 48))
            self.assertTrue(((conf >= 0.5) & (conf <= 1)).all())

            doc = ImageDocument()
            doc.load(root / "XTest" / "001a.jpg")
            single = self._run(U.UNetSegmentTool(), "TestDialog", U.TestSettings(model_path=str(out)), doc)
            self.assertIn("Dice vs ground truth", single.details)
            self.assertGreater(single.image.width, single.image.height)

            folder = U.TestSettings(model_path=str(out), source="folder", folder=str(root / "XTest"))
            result = self._run(U.UNetSegmentTool(), "TestDialog", folder, ImageDocument())
            self.assertEqual(result.details["Images"], "2 (2 with ground truth)")
            self.assertIn("Mean Dice", result.details)

            maps, small = U.feature_maps(model, Image.new("RGB", (48, 32)))
            self.assertEqual([m.shape for m in maps.values()],
                             [(4, 16, 24), (8, 8, 12), (16, 4, 6), (32, 2, 3), (16, 4, 6), (8, 8, 12), (4, 16, 24)])
            self.assertEqual(small.shape, (16, 24))
            self.assertEqual(model.net.enc1._forward_hooks, {})  # hooks removed again

            features = self._run(U.UNetInsightTool(), "InsightDialog",
                                 U.InsightSettings(model_path=str(out), mode="features"), doc)
            self.assertIn("  Bottleneck", features.details)
            self.assertIn("7 stages", features.message)
            errors = self._run(U.UNetInsightTool(), "InsightDialog",
                               U.InsightSettings(model_path=str(out), mode="errors"), doc)
            self.assertIn("Errors within 5 px of a border", errors.details)
            self.assertIn("wrong pixels", errors.message)
            outside = Path(tmp) / "loose.jpg"
            Image.new("RGB", (48, 32), (200, 100, 40)).save(outside)
            no_gt = self._run(U.UNetInsightTool(), "InsightDialog", U.InsightSettings(
                model_path=str(out), mode="errors", source="file", image_path=str(outside)), ImageDocument())
            self.assertNotIn("Wrong pixels", no_gt.details)

    def test_rejects_foreign_checkpoint(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "other.pt"
            torch.save({"weights": torch.zeros(1)}, path)
            with self.assertRaises(ValueError):
                U.load_segmentation_model(path, use_cache=False)

    @staticmethod
    def _run(tool: U.ForensicsTool, dialog_name: str, settings: object, doc: ImageDocument) -> U.ToolResult:
        with patch.object(U, dialog_name) as dialog:
            dialog.return_value.result = settings
            result = tool.run(None, doc)
        assert result is not None
        return result


if __name__ == "__main__":
    unittest.main()
