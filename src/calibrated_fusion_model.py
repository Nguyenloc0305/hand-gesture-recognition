"""P15 controlled fusion architecture; adaptation comes only from new data."""

from src.fusion_model_auto15 import GestureFeatureFusionAuto15


class CalibratedFusionModel(GestureFeatureFusionAuto15):
    """Linear(21,64)-ReLU-Dropout(0.20)-Linear(64,6)."""

