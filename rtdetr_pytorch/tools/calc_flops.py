import os
import sys
import argparse
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig


class RTDETRFlopsWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs, d_out = self.model(x)
        return outputs["pred_logits"], outputs["pred_boxes"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = YAMLConfig(args.config)
    model = cfg.model.to(device).eval()

    if hasattr(model, "multi_scale"):
        model.multi_scale = None

    wrapper = RTDETRFlopsWrapper(model).to(device).eval()
    dummy = torch.randn(1, 3, args.size, args.size).to(device)

    from thop import profile, clever_format

    flops, params = profile(wrapper, inputs=(dummy,), verbose=False)
    flops, params = clever_format([flops, params], "%.3f")

    print("Config:", args.config)
    print("Input:", f"1x3x{args.size}x{args.size}")
    print("FLOPs:", flops)
    print("Params:", params)


if __name__ == "__main__":
    main()