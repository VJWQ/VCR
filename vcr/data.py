import os

import numpy as np
import torch
from torch.utils.data import Dataset


class EgoExoSamples(Dataset):
    """Samples written by scripts/make_samples.py, listed in <split_dir>/<split>.txt."""

    def __init__(self, sample_dir, split_dir, split, obs_steps=10):
        self.sample_dir, self.obs_steps = sample_dir, obs_steps
        with open(os.path.join(split_dir, f"{split}.txt")) as f:
            self.names = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        with np.load(os.path.join(self.sample_dir, self.names[idx] + ".npz")) as d:
            head, gaze, pose, frames = d["head_"], d["gaze_"], d["pose_"], d["rgb_frames"]
        # head: quaternion + position; gaze: (origin, endpoint), only the endpoint is used
        state = np.concatenate([head, gaze[:, 1], pose.reshape(len(pose), -1)], axis=-1)
        state = torch.from_numpy(state).float()
        return {
            "obs": state[: self.obs_steps],
            "future": state[self.obs_steps:],
            "frames": torch.from_numpy(frames).float(),
            "name": self.names[idx],
        }
