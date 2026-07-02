"""Load the official pretrained DINOv2 model."""

from __future__ import annotations

import torch


def load_dinov2(model_name: str = "dinov2_vitb14", device: str | torch.device = "cpu"):
    """Load a pretrained DINOv2 model from the official Facebook Research repo.

    Common model names:
      dinov2_vits14  - small
      dinov2_vitb14  - base
      dinov2_vitl14  - large
      dinov2_vitg14  - giant
    """

    model = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)
    model = model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_dinov2(device=device)
    print(model)
