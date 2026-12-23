"""Step 1: read Ego-Exo4D and write one HDF5 per take with cleaned annotations and 224x224 egocentric frames.

For every annotated frame we store, in world coordinates (metres):
    head    [7]     head pose (Aria central pupil frame): quaternion (w, x, y, z) + position
    gaze    [2, 3]  gaze ray: origin and endpoint at a fixed ray length
    joints  [6, 3]  L/R shoulder, L/R elbow, L/R wrist
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import h5py
import numpy as np
from projectaria_tools.core import data_provider, mps
from projectaria_tools.core.mps.utils import get_nearest_eye_gaze
from projectaria_tools.core.sophus import SE3
from tqdm import tqdm

JOINTS = ["left-shoulder", "right-shoulder", "left-elbow", "right-elbow", "left-wrist", "right-wrist"]
FPS = 30
GAZE_RAY_LENGTH = 0.15  # metres
ANNOTATION_STRIDE = 3  # 30 fps annotations -> 10 fps states


def fill_missing_joints(frames, joints, visible, max_gap=None):
    """Recover missing joints from temporally adjacent frames.

    Missing joints are linearly interpolated between the closest frames in which all joints are visible
    (or copied from the closest one at the ends of a take). Also returns a mask of the frames to keep: frames that
    cannot be recovered, or that lie in a gap longer than max_gap video frames if it is given, are discarded.
    """
    joints, keep = joints.copy(), np.ones(len(frames), dtype=bool)
    complete = np.where(visible.all(1))[0]
    for i in np.where(~visible.all(1))[0]:
        before, after = complete[complete < i], complete[complete > i]
        if len(before) and len(after):
            a, b = before[-1], after[0]
        elif len(before) or len(after):
            a = b = before[-1] if len(before) else after[0]
        else:
            keep[i] = False
            continue
        gap = max(abs(frames[i] - frames[a]), abs(frames[b] - frames[i]), frames[b] - frames[a])
        if max_gap is not None and gap > max_gap:
            keep[i] = False
            continue
        w = (i - a) / (b - a) if b > a else 0.0
        filled = joints[a] + (joints[b] - joints[a]) * w
        joints[i] = np.where(visible[i][:, None], joints[i], filled)
    return joints, keep


def read_annotations(root, split, take):
    """Per-frame head pose, gaze ray and (possibly missing) joints in the world frame."""
    uid, take_dir = take["take_uid"], os.path.join(root, "takes", take["take_name"])
    pose_dir = os.path.join(root, "annotations", "ego_pose", split)
    # Automatic annotations come at 30 fps; the few takes without them have manual ones at 10 fps.
    path, stride = os.path.join(pose_dir, "body", "automatic", uid + ".json"), ANNOTATION_STRIDE
    if not os.path.exists(path):
        path, stride = os.path.join(pose_dir, "body", "annotation", uid + ".json"), 1
    with open(path) as f:
        annotation = json.load(f)
    with open(os.path.join(pose_dir, "camera_pose", uid + ".json")) as f:
        cameras = json.load(f)
    extrinsics = next(v for k, v in cameras.items() if "aria" in k)["camera_extrinsics"]

    gaze = mps.read_eyegaze(os.path.join(take_dir, take["trimmed_eye_gaze_relative_path"], "general_eye_gaze.csv"))
    start_ns = int(gaze[0].tracking_timestamp.total_seconds() * 1e9)
    calib = data_provider.create_vrs_data_provider(
        os.path.join(take_dir, take["vrs_relative_path"])).get_device_calibration()
    T_rgb_cpf = calib.get_transform_device_sensor("camera-rgb").inverse() @ calib.get_transform_device_cpf()

    frames, heads, rays, joints, visible = [], [], [], [], []
    for frame, people in list(annotation.items())[::stride]:
        if frame not in extrinsics or not people or not people[0].get("annotation3D"):
            continue
        eye = get_nearest_eye_gaze(gaze, round(start_ns + int(frame) / FPS * 1e9))
        if eye is None:
            continue
        T_rgb_world = np.eye(4)
        T_rgb_world[:3] = np.array(extrinsics[frame])
        T_world_cpf = SE3.from_matrix(np.linalg.inv(T_rgb_world)) @ T_rgb_cpf
        endpoint = mps.get_eyegaze_point_at_depth(eye.yaw, eye.pitch, GAZE_RAY_LENGTH)
        points = people[0]["annotation3D"]

        frames.append(int(frame))
        heads.append(np.asarray(T_world_cpf.to_quat_and_translation()[0]).ravel())
        rays.append([np.asarray(T_world_cpf @ p).ravel() for p in (np.zeros(3), endpoint)])
        joints.append([[points[j][c] for c in "xyz"] if j in points else [0, 0, 0] for j in JOINTS])
        visible.append([j in points for j in JOINTS])
    return (np.array(frames, dtype=int), np.array(heads, dtype=float), np.array(rays, dtype=float),
            np.array(joints, dtype=float).reshape(-1, 6, 3), np.array(visible, dtype=bool).reshape(-1, 6))


def read_video(path, wanted):
    wanted, images, index = set(int(i) for i in wanted), {}, 0
    video, last = cv2.VideoCapture(path), max(wanted)
    while index <= last and video.grab():
        if index in wanted:
            image = cv2.resize(video.retrieve()[1], (224, 224))
            images[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        index += 1
    video.release()
    return images


def find_video(root, take):
    camera = next(v for k, v in take["frame_aligned_videos"].items() if "aria" in k)
    folder, name = os.path.split(camera["rgb"]["relative_path"])
    base = os.path.join(root, "takes", take["take_name"], folder)
    for path in (os.path.join(base, "downscaled", "448", name), os.path.join(base, name)):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"no egocentric video for {take['take_name']}")


def process(job):
    root, split, take, out, max_gap = job
    try:
        frames, heads, rays, joints, visible = read_annotations(root, split, take)
        joints, keep = fill_missing_joints(frames, joints, visible, max_gap)
        images = read_video(find_video(root, take), frames[keep])
        keep &= np.isin(frames, list(images))
        with h5py.File(out + ".tmp", "w") as f:
            f.attrs["take_name"] = take["take_name"]
            f["frames"], f["head"], f["gaze"], f["joints"] = frames[keep], heads[keep], rays[keep], joints[keep]
            f.create_dataset("rgb", data=np.stack([images[i] for i in frames[keep]]), chunks=(1, 224, 224, 3))
        os.replace(out + ".tmp", out)
    except Exception as e:  # keep going, report at the end
        return f"{take['take_uid']} ({take['take_name']}): {type(e).__name__}: {e}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--egoexo_root", required=True)
    parser.add_argument("--split_dir", default="data/splits")
    parser.add_argument("--out", default="data/h5")
    parser.add_argument("--max_gap_sec", type=float,
                        help="discard frames in annotation gaps longer than this; the released splits need no limit")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--takes", nargs="*", help="only process these take uids")
    args = parser.parse_args()

    max_gap = args.max_gap_sec * FPS if args.max_gap_sec else None
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.egoexo_root, "takes.json")) as f:
        takes = {t["take_uid"]: t for t in json.load(f)}
    jobs, failed = [], []
    for split in ("train", "val"):
        with open(os.path.join(args.split_dir, f"{split}.txt")) as f:
            uids = sorted({line.split("_")[0] for line in f if line.strip()})
        for uid in uids:
            out = os.path.join(args.out, uid + ".h5")
            if (args.takes and uid not in args.takes) or os.path.exists(out):
                continue
            if uid in takes:
                jobs.append((args.egoexo_root, split, takes[uid], out, max_gap))
            else:
                failed.append(f"{uid}: not in takes.json")
    with ProcessPoolExecutor(args.workers) as pool:
        failed += [r for r in tqdm(pool.map(process, jobs), total=len(jobs)) if r]
    print(f"{len(jobs)} takes processed, {len(failed)} failed", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
