"""Shape/finite smoke test cho fusion head."""

import torch

from src.fusion_model import GestureFeatureFusionModel


def main() -> int:
    model = GestureFeatureFusionModel()
    output = model(torch.randn(4, 6), torch.randn(4, 15))
    assert tuple(output.shape) == (4, 6)
    assert torch.isfinite(output).all()
    print("test_fusion_model: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
