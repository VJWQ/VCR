import json

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch.utils.data import DataLoader

from .data import EgoExoSamples
from .metrics import evaluate


def load_config(path):
    with open(path) as f:
        return json.load(f)


def build_scheduler(steps=100):
    scheduler = DDPMScheduler(
        num_train_timesteps=steps, beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon"
    )
    scheduler.set_timesteps(steps)
    return scheduler


def build_loader(cfg, split, batch_size, shuffle=False):
    dataset = EgoExoSamples(cfg["data"]["sample_dir"], cfg["data"]["split_dir"], split, cfg["model"]["obs_steps"])
    workers = cfg["data"]["num_workers"]
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0)


def run_eval(model, loader, scheduler, device, seed=0):
    model.eval()
    generator = torch.Generator(device).manual_seed(seed)
    preds, gts = [], []
    for batch in loader:
        obs, frames = batch["obs"].to(device), batch["frames"].to(device)
        preds.append(model.sample(obs, frames, scheduler, generator).cpu().numpy())
        gts.append(batch["future"].numpy())
    return evaluate(np.concatenate(preds), np.concatenate(gts))
