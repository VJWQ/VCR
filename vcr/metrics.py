"""Evaluation metrics. Inputs are numpy arrays [N, T, 28] in metres; position errors are in mm."""
import numpy as np


def procrustes_mpjpe(pred, gt):
    """Mean per-joint error after Procrustes alignment (rotation, translation, scale). [M, J, 3]"""
    mu_p, mu_g = pred.mean(1, keepdims=True), gt.mean(1, keepdims=True)
    p, g = pred - mu_p, gt - mu_g
    norm_p = np.sqrt((p ** 2).sum((1, 2), keepdims=True))
    norm_g = np.sqrt((g ** 2).sum((1, 2), keepdims=True))
    p, g = p / norm_p, g / norm_g

    U, s, Vt = np.linalg.svd(g.transpose(0, 2, 1) @ p)
    V = Vt.transpose(0, 2, 1)
    sign = np.sign(np.linalg.det(V @ U.transpose(0, 2, 1)))
    V[:, :, -1] *= sign[:, None]
    s[:, -1] *= sign
    R = V @ U.transpose(0, 2, 1)
    aligned = s.sum(1)[:, None, None] * norm_g * (p @ R)
    return np.linalg.norm(aligned - g * norm_g, axis=-1).mean()


def rotation_error(q_pred, q_gt):
    """Mean angular difference between quaternions, in degrees."""
    q_pred = q_pred / np.linalg.norm(q_pred, axis=-1, keepdims=True)
    q_gt = q_gt / np.linalg.norm(q_gt, axis=-1, keepdims=True)
    dot = np.clip(np.abs((q_pred * q_gt).sum(-1)), 0, 1)
    return np.degrees(2 * np.arccos(dot)).mean()


def evaluate(pred, gt):
    def dist(start):
        return 1000 * np.linalg.norm(pred[..., start:start + 3] - gt[..., start:start + 3], axis=-1).mean()

    return {
        "PA-MPJPE": 1000 * procrustes_mpjpe(pred[..., 4:].reshape(-1, 8, 3), gt[..., 4:].reshape(-1, 8, 3)),
        "Head Pos.": dist(4),
        "Gaze Pos.": dist(7),
        "Hand Pos.": (dist(22) + dist(25)) / 2,
        "Head Rot.": rotation_error(pred[..., :4], gt[..., :4]),
    }
