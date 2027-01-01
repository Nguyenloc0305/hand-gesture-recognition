"""P4 - Kiểm chứng kiến trúc, transfer modes và forward pass; không training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torchvision

from src.data_loader import create_dataloaders
from src.model import (
    approximate_parameter_memory_mb,
    count_parameters,
    create_model,
    forward_logits,
    get_backbone_parameters,
    get_classifier_module,
    get_classifier_output_features,
    get_device,
)
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from src.utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE, DEFAULT_SEED, set_random_seed


MODEL_NAMES = ("mobilenet_v2", "resnet18")
DISPLAY_NAMES = {"mobilenet_v2": "MobileNetV2", "resnet18": "ResNet18"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test model architecture P4, không training.")
    parser.add_argument("--csv", type=Path, default=Path("data_split.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-pretrained", action="store_true", help="Chỉ dùng khi user chủ động test random weights.")
    return parser.parse_args()


def classifier_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in get_classifier_module(model).state_dict().items()}


def assert_classifier_reproducible(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
    if left.keys() != right.keys() or any(not torch.equal(left[key], right[key]) for key in left):
        raise AssertionError("Classifier initialization không reproducible với cùng seed.")


def test_architecture(
    model_name: str,
    images: torch.Tensor,
    device: torch.device,
    pretrained: bool,
    seed: int,
) -> dict[str, object]:
    # Mode 1: feature extraction, chỉ classifier trainable.
    frozen_model = create_model(
        model_name, pretrained=pretrained, freeze_backbone=True, unfreeze_last_n=0, seed=seed
    )
    frozen_counts = count_parameters(frozen_model)
    if not all(parameter.requires_grad for parameter in get_classifier_module(frozen_model).parameters()):
        raise AssertionError(f"Classifier {model_name} không hoàn toàn trainable.")
    if any(parameter.requires_grad for parameter in get_backbone_parameters(frozen_model, model_name)):
        raise AssertionError(f"Backbone {model_name} chưa frozen hoàn toàn.")
    if get_classifier_output_features(frozen_model) != len(CLASS_NAMES):
        raise AssertionError(f"Classifier {model_name} không output 6 classes.")
    if any(isinstance(module, (torch.nn.Softmax, torch.nn.Sigmoid)) for module in frozen_model.modules()):
        raise AssertionError(f"{model_name} chứa Softmax/Sigmoid; output phải là raw logits.")

    frozen_model = frozen_model.to(device).eval()
    with torch.no_grad():
        frozen_logits = forward_logits(frozen_model, images)
    initial_classifier = classifier_state(frozen_model)
    parameter_memory = approximate_parameter_memory_mb(frozen_model)
    classifier_description = repr(get_classifier_module(frozen_model))
    del frozen_model

    # Mode 2: toàn bộ model trainable. Classifier phải khởi tạo giống mode 1 khi cùng seed.
    full_model = create_model(model_name, pretrained=pretrained, freeze_backbone=False, seed=seed)
    full_counts = count_parameters(full_model)
    if full_counts["trainable"] != full_counts["total"] or full_counts["frozen"] != 0:
        raise AssertionError(f"Full fine-tuning {model_name} vẫn còn parameter frozen.")
    assert_classifier_reproducible(initial_classifier, classifier_state(full_model))
    full_model = full_model.to(device).eval()
    with torch.no_grad():
        full_logits = forward_logits(full_model, images)
    del full_model

    # Kiểm tra partial unfreeze theo một logical block cuối.
    partial_model = create_model(
        model_name, pretrained=pretrained, freeze_backbone=True, unfreeze_last_n=1, seed=seed
    )
    partial_counts = count_parameters(partial_model)
    if not (frozen_counts["trainable"] < partial_counts["trainable"] < full_counts["trainable"]):
        raise AssertionError(f"Partial unfreeze {model_name} không mở đúng logical block cuối.")
    del partial_model

    return {
        "name": DISPLAY_NAMES[model_name],
        "pretrained": pretrained,
        "output_classes": len(CLASS_NAMES),
        "classifier": classifier_description,
        "total_parameters": frozen_counts["total"],
        "feature_trainable": frozen_counts["trainable"],
        "feature_frozen": frozen_counts["frozen"],
        "full_trainable": full_counts["trainable"],
        "full_frozen": full_counts["frozen"],
        "partial_trainable": partial_counts["trainable"],
        "parameter_memory_mb": parameter_memory,
        "input_shape": tuple(images.shape),
        "output_shape": tuple(frozen_logits.shape),
        "nan_logits": int(torch.isnan(frozen_logits).sum() + torch.isnan(full_logits).sum()),
        "inf_logits": int(torch.isinf(frozen_logits).sum() + torch.isinf(full_logits).sum()),
        "feature_extraction": "PASS",
        "full_fine_tuning": "PASS",
        "partial_unfreeze": "PASS",
        "forward_test": "PASS",
        "classifier_reproducibility": "PASS",
    }


def write_config(path: Path, pretrained: bool, seed: int) -> None:
    config = {
        "default_model": "mobilenet_v2",
        "comparison_model": "resnet18",
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "input_size": DEFAULT_IMAGE_SIZE,
        "input_channels": 3,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "pretrained": pretrained,
        "baseline_transfer_mode": "feature_extraction",
        "softmax_in_model": False,
        "seed": seed,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "training_status": "not_trained",
    }
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_report(path: Path, results: list[dict[str, object]], device: torch.device) -> None:
    lines = [
        "=" * 40,
        "P4 MODEL ARCHITECTURE REPORT",
        "=" * 40,
        "Task: 6-class Hand Gesture Recognition",
        f"Classes: {', '.join(CLASS_NAMES)}",
        "Input: 3 x 224 x 224",
        "Preprocessing: ImageNet normalization",
        f"Device: {device}",
        "Softmax in model: NO (raw logits)",
    ]
    for result in results:
        lines.extend(
            [
                "",
                "=" * 40,
                str(result["name"]).upper(),
                "=" * 40,
                f"Pretrained: {'YES' if result['pretrained'] else 'NO'}",
                f"Output classes: {result['output_classes']}",
                f"Output layer: {result['classifier']}",
                f"Total parameters: {result['total_parameters']:,}",
                "Feature extraction mode:",
                f"  Trainable: {result['feature_trainable']:,}",
                f"  Frozen: {result['feature_frozen']:,}",
                "Full fine-tuning mode:",
                f"  Trainable: {result['full_trainable']:,}",
                f"  Frozen: {result['full_frozen']:,}",
                f"Partial unfreeze (last logical block) trainable: {result['partial_trainable']:,}",
                f"Approx parameter memory: {result['parameter_memory_mb']:.2f} MB",
                "  (parameter tensors only; not checkpoint/runtime memory)",
                f"Forward input: {result['input_shape']}",
                f"Forward output: {result['output_shape']}",
                f"NaN logits: {result['nan_logits']}",
                f"Inf logits: {result['inf_logits']}",
                f"Feature extraction: {result['feature_extraction']}",
                f"Full fine-tuning: {result['full_fine_tuning']}",
                f"Partial unfreeze: {result['partial_unfreeze']}",
                f"Classifier reproducibility: {result['classifier_reproducibility']}",
                f"Forward test: {result['forward_test']}",
            ]
        )
    lines.extend(
        [
            "",
            "=" * 40,
            "DEFAULT MODEL",
            "=" * 40,
            "MobileNetV2",
            "Reason: lightweight architecture suitable for real-time webcam inference.",
            "Baseline transfer mode: Feature Extraction",
            "Training status: NOT TRAINED",
            "No loss, optimizer, scheduler, metric evaluation or checkpoint was created.",
            "=" * 40,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_console(results: list[dict[str, object]]) -> None:
    print("=" * 40)
    print("P4 PASS")
    print("=" * 40)
    print("\nTask:\nHand Gesture Recognition\n\nClasses:\n6\n\nInput:\n3 x 224 x 224")
    for result in results:
        print("\n" + "-" * 40)
        print(result["name"])
        print("-" * 40)
        print(f"\nPretrained:\n{'YES' if result['pretrained'] else 'NO'}")
        print("\nOutput:\n6 classes")
        print(f"\nFeature Extraction:\n{result['feature_extraction']}")
        print(f"\nFull Fine-tuning:\n{result['full_fine_tuning']}")
        print(f"\nForward input:\n{result['input_shape']}")
        print(f"\nForward output:\n{result['output_shape']}")
        print(f"\nTotal parameters:\n{result['total_parameters']:,}")
        print(f"\nTrainable parameters (frozen backbone):\n{result['feature_trainable']:,}")
        print(f"\nApprox parameter memory:\n{result['parameter_memory_mb']:.2f} MB")
        print(f"\nNaN logits:\n{result['nan_logits']}\n\nInf logits:\n{result['inf_logits']}")
    print("\n" + "-" * 40)
    print("DEFAULT MODEL")
    print("-" * 40)
    print("\nMobileNetV2\n\nBaseline transfer mode:\nFeature Extraction\n\nTraining:\nNOT STARTED")
    print("\n" + "=" * 40)


def main() -> int:
    args = parse_args()
    try:
        if args.batch_size < 2:
            raise ValueError("batch-size của forward test phải >= 2.")
        pretrained = not args.no_pretrained
        set_random_seed(args.seed)
        train_loader, _, _ = create_dataloaders(
            csv_path=args.csv,
            batch_size=args.batch_size,
            image_size=DEFAULT_IMAGE_SIZE,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        images, _ = next(iter(train_loader))
        images = images[:2]
        if tuple(images.shape) != (2, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE):
            raise AssertionError(f"Input batch P3 sai: {tuple(images.shape)}")
        device = get_device()
        images = images.to(device)
        print(f"Device: {device}")
        results = [test_architecture(name, images, device, pretrained, args.seed) for name in MODEL_NAMES]
        args.output.mkdir(parents=True, exist_ok=True)
        Path("models").mkdir(parents=True, exist_ok=True)
        write_config(args.output / "model_config.json", pretrained, args.seed)
        write_report(args.output / "model_report.txt", results, device)
        print_console(results)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError, OSError) as exc:
        print(f"P4 ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
