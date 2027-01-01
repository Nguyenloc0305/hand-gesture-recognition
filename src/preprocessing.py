"""Preprocessing tập trung để train/eval/webcam sau này dùng nhất quán."""

from __future__ import annotations

from numbers import Integral

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from .utils import DEFAULT_IMAGE_SIZE


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResizeWithPadding:
    """Resize giữ aspect ratio rồi padding đều, không crop hoặc kéo méo ảnh."""

    def __init__(self, size: int = DEFAULT_IMAGE_SIZE, fill: int | tuple[int, int, int] = 0) -> None:
        if not isinstance(size, Integral) or int(size) <= 0:
            raise ValueError("image size phải là số nguyên dương.")
        self.size = int(size)
        # fill=0 tạo padding đen cố định và được dùng giống nhau cho train/eval/webcam.
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise TypeError("ResizeWithPadding yêu cầu PIL.Image.")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Kích thước ảnh không hợp lệ: {width}x{height}")
        scale = min(self.size / width, self.size / height)
        new_width = max(1, min(self.size, round(width * scale)))
        new_height = max(1, min(self.size, round(height * scale)))
        resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        horizontal = self.size - new_width
        vertical = self.size - new_height
        left, right = horizontal // 2, horizontal - horizontal // 2
        top, bottom = vertical // 2, vertical - vertical // 2
        return ImageOps.expand(resized, border=(left, top, right, bottom), fill=self.fill)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size}, fill={self.fill!r})"


def get_train_transform(
    image_size: int = DEFAULT_IMAGE_SIZE,
    enable_horizontal_flip: bool = False,
    horizontal_flip_prob: float = 0.0,
) -> transforms.Compose:
    if not 0.0 <= horizontal_flip_prob <= 1.0:
        raise ValueError("horizontal_flip_prob phải nằm trong [0, 1].")
    operations: list[object] = [
        ResizeWithPadding(image_size, fill=0),
        transforms.RandomRotation(degrees=10, fill=0),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=0),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
    ]
    if enable_horizontal_flip and horizontal_flip_prob > 0:
        operations.append(transforms.RandomHorizontalFlip(p=horizontal_flip_prob))
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)


def get_eval_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            ResizeWithPadding(image_size, fill=0),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def denormalize_image(tensor: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    """Đảo ImageNet normalization cho tensor CHW hoặc BCHW để visualization."""
    if tensor.ndim not in (3, 4):
        raise ValueError(f"Tensor phải có 3 hoặc 4 chiều, nhận {tensor.ndim}.")
    result = tensor.detach().clone()
    shape = (1, 3, 1, 1) if result.ndim == 4 else (3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=result.dtype, device=result.device).view(shape)
    std = torch.tensor(IMAGENET_STD, dtype=result.dtype, device=result.device).view(shape)
    result = result * std + mean
    return result.clamp(0.0, 1.0) if clamp else result
