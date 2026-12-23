"""Step 2: cut the windows listed in the split files and canonicalize them.

Each sample <take_uid>_<first frame>_<last frame>.npz has 20 steps at 10 fps (10 observed, 10 future) and
4 RGB frames from the 1-second observation window.
"""
import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from tqdm import tqdm
from transforms3d.quaternions import mat2quat, quat2mat

OBS_STEPS, STEPS, STEP_SIZE, RGB_STRIDE = 10, 20, 3, 3


def canonicalize(head, gaze, joints):
    """Express every state in the coordinate frame of the last observed head pose."""
    R = quat2mat(head[OBS_STEPS - 1, :4])
    p = head[OBS_STEPS - 1, 4:]
    new_head = np.stack([np.concatenate([mat2quat(R.T @ quat2mat(h[:4])), R.T @ (h[4:] - p)]) for h in head])
    return new_head, (gaze - p) @ R, (joints - p) @ R


def process(job):
    path, names, out = job
    if not os.path.exists(path):
        return names
    missing = []
    with h5py.File(path) as f:
        index = {int(n): i for i, n in enumerate(f["frames"][()])}
        head, gaze, joints = f["head"][()], f["gaze"][()], f["joints"][()]
        for name in names:
            target = os.path.join(out, name + ".npz")
            if os.path.exists(target):
                continue
            first = int(name.split("_")[1])
            window = [first + STEP_SIZE * k for k in range(STEPS)]
            if any(w not in index for w in window):
                missing.append(name)
                continue
            idx = [index[w] for w in window]
            h, g, j = canonicalize(head[idx], gaze[idx], joints[idx])
            rgb = np.stack([f["rgb"][i] for i in idx[:OBS_STEPS][::RGB_STRIDE]])
            np.savez_compressed(target, head_=h, gaze_=g, pose_=j,
                                rgb_frames=(rgb.transpose(3, 0, 1, 2) / 255).astype(np.float32))
    return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5_dir", default="data/h5")
    parser.add_argument("--split_dir", default="data/splits")
    parser.add_argument("--out", default="data/samples")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--takes", nargs="*", help="only process these take uids")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    groups = defaultdict(list)
    for split in ("train", "val"):
        with open(os.path.join(args.split_dir, f"{split}.txt")) as f:
            for line in filter(None, map(str.strip, f)):
                groups[line.split("_")[0]].append(line)
    if args.takes:
        groups = {k: v for k, v in groups.items() if k in args.takes}
    jobs = [(os.path.join(args.h5_dir, uid + ".h5"), names, args.out) for uid, names in groups.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        missing = sum(tqdm(pool.map(process, jobs), total=len(jobs)), [])
    print(f"{sum(map(len, groups.values())) - len(missing)} samples ready, {len(missing)} missing", *missing[:20], sep="\n  ")


if __name__ == "__main__":
    main()
