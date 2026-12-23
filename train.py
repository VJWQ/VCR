import argparse
import json
import os

import torch
import torch.nn.functional as F
from diffusers.optimization import get_scheduler

from vcr.engine import build_loader, build_scheduler, load_config, run_eval
from vcr.model import VCR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vcr.json")
    parser.add_argument("--sample_dir", help="override data.sample_dir")
    parser.add_argument("--out", default="outputs/vcr")
    parser.add_argument("--max_steps", type=int, default=0, help="stop early, for a quick check")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.sample_dir:
        cfg["data"]["sample_dir"] = args.sample_dir
    tc, device = cfg["train"], "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    torch.manual_seed(tc["seed"])

    model = VCR(**cfg["model"]).to(device)
    scheduler = build_scheduler(cfg["diffusion"]["steps"])
    train_loader = build_loader(cfg, "train", tc["batch_size"], shuffle=True)
    val_loader = build_loader(cfg, "val", tc["batch_size"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    lr_scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=tc["warmup_steps"],
                                 num_training_steps=len(train_loader) * tc["epochs"])

    step = 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        for batch in train_loader:
            obs, frames, future = (batch[k].to(device, non_blocking=True) for k in ("obs", "frames", "future"))
            noise = torch.randn_like(future)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (len(future),), device=device)
            loss = F.mse_loss(model(scheduler.add_noise(future, noise, t), t, obs, frames), noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            step += 1
            if step % 50 == 0 or step == args.max_steps:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)
            if step == args.max_steps:
                return
        if epoch % tc["eval_every"] == 0 or epoch == tc["epochs"]:
            metrics = run_eval(model, val_loader, scheduler, device)
            print(f"epoch {epoch} " + "  ".join(f"{k} {v:.2f}" for k, v in metrics.items()), flush=True)
            torch.save({"model": model.state_dict(), "epoch": epoch}, os.path.join(args.out, f"epoch_{epoch}.pth"))


if __name__ == "__main__":
    main()
