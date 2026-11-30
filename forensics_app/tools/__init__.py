"""Register course functionality here so it appears in the sidebar."""

from .channel_split import ChannelSplitTool
from .channel_swap import ChannelSwapTool
from .grayscale import GrayscaleTool
from .image_info import ImageInfoTool
from .mask import MaskTool
from .registry import ToolRegistry
from .rotate import Rotate90Tool
from .threshold import ThresholdTool
from .contrast_stretching import ContrastStretchingTool
from .histogram import HistogramTool
from .histogram_equalization import ClaheTool, HistogramEqualizationTool
from .histogram_matching import HistogramMatchingTool
from .canny import CannyTool
from .skimage_filters import SkimageFiltersTool
from .sharpen import SharpenTool
from .convolution import ConvolutionTool
from .hog import HogTool
from .hog_detection import HogDetectionTool
from .ncc import NormalizedCrossCorrelationTool
from .template_matching import TemplateMatchingConfigTool
from .corner_detection import CornerDetectionTool
from .descriptors import DescriptorExtractorTool
from .feature_matching import FeatureMatchingTool
from .image_lookup import ImageLookupTool
from .face_detection import FaceDetectionTool
from .eigenfaces import EigenfaceBuilderTool
from .face_recognition import FaceRecognitionTool
from .bovw import (
    BoVWClassificationTool,
    CodebookBuilderTool,
    VisualWordHistogramTool,
)
from .cnn_classification import PretrainedCnnTool
from .feature_projection import FeatureProjectionTool
from .yolo_detection import (
    CellCountTool,
    YoloActivationMapTool,
    YoloBloodCellTool,
    YoloPretrainedTool,
)
from .clip_zero_shot import (
    ClipSpatialHeatmapTool,
    ClipTextSearchTool,
    ClipZeroShotTool,
)
from .unet_segmentation import UNetInsightTool, UNetSegmentTool, UNetTrainTool


def build_tool_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ImageInfoTool(),
            GrayscaleTool(),
            ChannelSplitTool(),
            ChannelSwapTool(),
            ThresholdTool(),
            MaskTool(),
            Rotate90Tool(),
            HistogramTool(),
            ContrastStretchingTool(),
            HistogramEqualizationTool(),
            ClaheTool(),
            HistogramMatchingTool(),
            ConvolutionTool(),
            SkimageFiltersTool(),
            SharpenTool(),
            CannyTool(),
            NormalizedCrossCorrelationTool(),
            TemplateMatchingConfigTool(),
            HogTool(),
            HogDetectionTool(),
            CornerDetectionTool(),
            DescriptorExtractorTool(),
            FeatureMatchingTool(),
            ImageLookupTool(),
            FaceDetectionTool(),
            EigenfaceBuilderTool(),
            FaceRecognitionTool(),
            CodebookBuilderTool(),
            VisualWordHistogramTool(),
            BoVWClassificationTool(),
            PretrainedCnnTool(),
            FeatureProjectionTool(),
            YoloPretrainedTool(),
            YoloBloodCellTool(),
            CellCountTool(),
            YoloActivationMapTool(),
            ClipZeroShotTool(),
            ClipTextSearchTool(),
            ClipSpatialHeatmapTool(),
            UNetTrainTool(),
            UNetSegmentTool(),
            UNetInsightTool(),
        ]
    )


__all__ = ["ToolRegistry", "build_tool_registry"]
