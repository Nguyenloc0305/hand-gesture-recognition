"""Model factory cho transfer learning MobileNetV2 và ResNet18.

P4 chỉ cấu hình kiến trúc/freeze và forward; module không chứa loss, optimizer
hoặc training loop.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from torchvision.models import (
    MobileNet_V2_Weights,
    ResNet18_Weights,
    mobilenet_v2,
    resnet18,
)

from .utils import CLASS_NAMES, DEFAULT_SEED, set_random_seed


SUPPORTED_MODELS = ("mobilenet_v2", "resnet18")
DEFAULT_MODEL_NAME = "mobilenet_v2"


def get_device() -> torch.device:
    """Ưu tiên CUDA, sau đó MPS, cuối cùng CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _set_requires_grad(parameters: Iterable[nn.Parameter], enabled: bool) -> None:
    for parameter in parameters:
        parameter.requires_grad = enabled


def get_classifier_module(model: nn.Module) -> nn.Module:
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
        return model.classifier
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        return model.fc
    raise ValueError(f"Không nhận diện được classifier của model {type(model).__name__}.")


def get_classifier_output_features(model: nn.Module) -> int:
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
        layer = model.classifier[-1]
        if not isinstance(layer, nn.Linear):
            raise ValueError("Layer cuối MobileNetV2 không phải nn.Linear.")
        return int(layer.out_features)
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        return int(model.fc.out_features)
    raise ValueError(f"Không xác định được output features của {type(model).__name__}.")


def get_backbone_blocks(model: nn.Module, model_name: str) -> list[nn.Module]:
    """Trả logical block dùng cho partial unfreeze, không đếm Parameter tensor."""
    if model_name == "mobilenet_v2":
        return list(model.features.children())
    if model_name == "resnet18":
        # Stem luôn frozen trong partial mode; N stage cuối trong layer1..layer4 được mở.
        return [model.layer1, model.layer2, model.layer3, model.layer4]
    raise ValueError(f"model_name không hợp lệ: {model_name}")


def get_backbone_parameters(model: nn.Module, model_name: str) -> Iterable[nn.Parameter]:
    if model_name == "mobilenet_v2":
        return model.features.parameters()
    if model_name == "resnet18":
        modules = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4]
        return (parameter for module in modules for parameter in module.parameters())
    raise ValueError(f"model_name không hợp lệ: {model_name}")


def _configure_transfer_mode(
    model: nn.Module,
    model_name: str,
    freeze_backbone: bool,
    unfreeze_last_n: int,
) -> None:
    if unfreeze_last_n < 0:
        raise ValueError("unfreeze_last_n phải >= 0.")
    if not freeze_backbone and unfreeze_last_n:
        raise ValueError("unfreeze_last_n chỉ dùng khi freeze_backbone=True.")

    if not freeze_backbone:
        _set_requires_grad(model.parameters(), True)
        return

    _set_requires_grad(get_backbone_parameters(model, model_name), False)
    blocks = get_backbone_blocks(model, model_name)
    if unfreeze_last_n > len(blocks):
        raise ValueError(
            f"unfreeze_last_n={unfreeze_last_n} vượt số logical block của {model_name}: {len(blocks)}."
        )
    if unfreeze_last_n:
        for block in blocks[-unfreeze_last_n:]:
            _set_requires_grad(block.parameters(), True)
    # Classifier mới luôn trainable trong feature extraction/partial fine-tuning.
    _set_requires_grad(get_classifier_module(model).parameters(), True)


def create_model(
    model_name: str = DEFAULT_MODEL_NAME,
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_last_n: int = 0,
    seed: int = DEFAULT_SEED,
) -> nn.Module:
    """Tạo model 6 lớp với ImageNet weights và cấu hình requires_grad.

    ``unfreeze_last_n`` là số feature block cuối của MobileNetV2 hoặc số stage
    cuối trong ``layer1..layer4`` của ResNet18. Giá trị này chỉ có ý nghĩa khi
    backbone ban đầu được freeze.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"model_name '{model_name}' không hợp lệ; hỗ trợ: {', '.join(SUPPORTED_MODELS)}."
        )
    if not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError("num_classes phải là số nguyên dương.")
    if num_classes != len(CLASS_NAMES):
        raise ValueError(
            f"Project yêu cầu {len(CLASS_NAMES)} class, nhận num_classes={num_classes}."
        )

    set_random_seed(seed)
    try:
        if model_name == "mobilenet_v2":
            weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
            model = mobilenet_v2(weights=weights)
            in_features = int(model.classifier[-1].in_features)
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        else:
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            model = resnet18(weights=weights)
            in_features = int(model.fc.in_features)
            model.fc = nn.Linear(in_features, num_classes)
    except (OSError, RuntimeError) as exc:
        if pretrained:
            raise RuntimeError(
                f"Không load được pretrained ImageNet weights cho {model_name}. "
                "Hãy kiểm tra internet/cache torchvision; không tự fallback pretrained=False. "
                f"Chi tiết: {exc}"
            ) from exc
        raise RuntimeError(f"Không tạo được model {model_name}: {exc}") from exc

    _configure_transfer_mode(model, model_name, freeze_backbone, unfreeze_last_n)
    if get_classifier_output_features(model) != num_classes:
        raise RuntimeError(f"Classifier {model_name} không có đúng {num_classes} outputs.")
    counts = count_parameters(model)
    if counts["trainable"] <= 0:
        raise RuntimeError("Model không có parameter trainable; classifier có thể đã bị freeze.")
    if freeze_backbone and unfreeze_last_n == 0 and counts["trainable"] >= counts["total"]:
        raise RuntimeError("Feature extraction lỗi: backbone vẫn hoàn toàn trainable.")
    return model


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def approximate_parameter_memory_mb(model: nn.Module) -> float:
    """Bộ nhớ parameter xấp xỉ; không phải checkpoint/runtime GPU memory."""
    byte_count = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    return byte_count / (1024**2)


def forward_logits(model: nn.Module, images: torch.Tensor, num_classes: int = len(CLASS_NAMES)) -> torch.Tensor:
    if images.ndim != 4:
        raise ValueError(f"Input phải có 4 chiều [B,C,H,W], nhận shape={tuple(images.shape)}.")
    if images.shape[1] != 3:
        raise ValueError(f"Model pretrained yêu cầu 3 channels, nhận {images.shape[1]}.")
    try:
        logits = model(images)
    except RuntimeError as exc:
        raise RuntimeError(f"Forward pass thất bại với input {tuple(images.shape)}: {exc}") from exc
    expected = (images.shape[0], num_classes)
    if tuple(logits.shape) != expected:
        raise RuntimeError(f"Output shape sai: {tuple(logits.shape)}, kỳ vọng {expected}.")
    if torch.isnan(logits).any():
        raise RuntimeError("Logits chứa NaN.")
    if torch.isinf(logits).any():
        raise RuntimeError("Logits chứa Inf.")
    return logits
