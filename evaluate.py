import argparse

import torch

from vcr.engine import build_loader, build_scheduler, load_config, run_eval
from vcr.model import VCR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vcr.json")
    parser.add_argument("--checkpoint", default="checkpoints/vcr.pth")
    parser.add_argument("--sample_dir", help="override data.sample_dir")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.sample_dir:
        cfg["data"]["sample_dir"] = args.sample_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VCR(**cfg["model"], pretrained_visual=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"])
    loader = build_loader(cfg, "val", args.batch_size)
    metrics = run_eval(model, loader, build_scheduler(cfg["diffusion"]["steps"]), device, args.seed)
    print(f"{len(loader.dataset)} samples")
    for name, value in metrics.items():
        print(f"{name:10s} {value:.2f}")


if __name__ == "__main__":
    main()
