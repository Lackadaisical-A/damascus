"""Local SO-101 pad inference on synchronized Orbbec frames.

Same 96x96 masks, OIHW weights and peak test as frontend/src/robot/pad.ts.
No PyTorch, browser-provided pixels or network calls on the motion path.
"""

from functools import lru_cache

import cv2
import numpy as np

from .policy import BASE, BODY, KIN, tool

LAYERS = (
    (12, 5, 2, 1),
    (16, 3, 1, 1),
    (24, 3, 2, 1),
    (24, 3, 1, 1),
    (24, 3, 1, 2),
    (24, 3, 1, 3),
    (1, 1, 1, 1),
)
Y, X = np.mgrid[:96, :96].astype("f")
V, U = np.mgrid[:24, :24]


@lru_cache(maxsize=1)
def network():
    weights = np.fromfile(BASE / "frontend/src/robot/pad.f32", dtype="<f4")
    if not np.isfinite(weights).all():
        raise ValueError("Invalid pad detector weights.")
    channels = 1
    result = []
    for count, k, stride, dilation in LAYERS:
        n = channels * count * k * k
        kernel = weights[:n].reshape(count, channels * k * k)
        bias = weights[n : n + count].reshape(count, 1)
        result.append((kernel, bias, k, stride, dilation))
        weights = weights[n + count :]
        channels = count
    if weights.size:
        raise ValueError("Check the pad detector version.")
    return result


def heatmap(masks):
    batch = len(masks)
    x = np.asarray(masks, dtype="f").reshape(batch, 1, 96, 96)
    for kernel, bias, k, stride, dilation in network():
        pad = k // 2 * dilation
        size = x.shape[-1] // stride
        padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        windows = np.lib.stride_tricks.sliding_window_view(
            padded, (pad * 2 + 1,) * 2, axis=(2, 3)
        )
        patches = windows[:, :, ::stride, ::stride, ::dilation, ::dilation]
        rows = patches.transpose(0, 2, 3, 1, 4, 5).reshape(batch * size * size, -1)
        y = cv2.gemm(rows, kernel, 1.0, None, 0.0, flags=cv2.GEMM_2_T) + bias.T
        if len(kernel) > 1:
            np.maximum(y, 0, out=y)
        x = y.reshape(batch, size, size, -1).transpose(0, 3, 1, 2)
    return x[:, 0]


def project(projection, points):
    rays = np.asarray(projection["rays"])
    v = (np.asarray(points) - projection["eye"]) @ np.linalg.inv(rays).T
    if not np.isfinite(v).all() or np.any(v[..., 2] < 0.1):
        raise ValueError("Pose projects behind the camera.")
    return v[..., :2] / v[..., 2:] * [1280, 720], v[..., 2]


def candidate(masks):
    proposals = []
    for mask, h in zip(masks, heatmap(masks), strict=True):
        row, col = np.unravel_index(h.argmax(), h.shape)
        peak = float(h[row, col])
        dist = np.maximum(abs(U - col), abs(V - row))
        margin = peak - float(h[dist > 2].max())
        if peak < 3.5 or margin < 0.75:
            continue
        w = np.exp(h - peak) * (dist <= 1)
        x, y = 4 * np.array([(U * w).sum(), (V * w).sum()]) / w.sum()
        if (mask & ((X - x) ** 2 + (Y - y) ** 2 < 16)).sum() >= 4:
            proposals.append((x, y, peak, margin))
    if len(proposals) < 2 or not any(
        g >= 1.25 or (len(proposals) == 3 and g >= 1 and p >= 4.2)
        for _, _, p, g in proposals
    ):
        return None
    points = np.array(proposals)[:, :2]
    center = points.mean(0)
    if np.max(np.linalg.norm(points - center, axis=1)) > 2:
        return None
    return center


def detect_pad(frame, pose):
    """Return the visible candidate in original RGB pixels, never a fallback TCP."""
    if frame.color.shape != (720, 1280, 3):
        raise ValueError("Use the 1280 × 720 Orbbec profile.")
    t = tool(pose)
    tip = t[:3, 3]
    wrist = KIN.frames(dict(zip(BODY, np.deg2rad(pose[:5]))))["wrist_roll"][0]
    projection = frame.projection
    (pad, base, side), z = project(projection, [tip, wrist, tip + 0.018 * t[:3, 0]])
    shift = 2.2 * 1.28 / np.linalg.norm(np.asarray(projection["rays"])[:, 0]) / z[0]
    dy = pad - base
    if np.linalg.norm(dy) < 12 * shift:
        return None
    dy = dy / np.linalg.norm(dy)
    dx = np.array([dy[1], -dy[0]])
    if abs((side - pad) @ dx) < 0.5:
        return None
    if (side - pad) @ dx < 0:
        dx = -dx
    grid = (pad + shift * ((X - 48)[..., None] * dx + (Y - 56)[..., None] * dy)).astype(
        "f"
    )
    b, g, r = cv2.split(
        cv2.remap(frame.color, grid, None, cv2.INTER_LINEAR).astype("f")
    )
    color = (r > g * 1.35) & (r > b * 1.18) & (r > g + 30) & (r > b + 16)
    masks = [color & (r > level) for level in (74, 84, 94)]
    if not masks[0].any():
        return None
    point = candidate(masks)
    if point is None:
        return None
    u, v = pad + shift * ((point[0] - 48) * dx + (point[1] - 56) * dy)
    if not (6 < u < 1274 and 6 < v < 714):
        return None
    # Reject distant red distractors. Only sample red pixels, since adjacent
    # depth pixels can be the table behind a thin finger.
    i, j = round(v), round(u)
    window = np.s_[i - 6 : i + 7, j - 6 : j + 7]
    b, g, r = cv2.split(frame.color[window].astype("f"))
    depths = frame.images.depth[window]
    support = (
        (r > 74)
        & (r > g * 1.35)
        & (r > b * 1.18)
        & (depths > 0.1)
        & (abs(depths - z[0]) < 0.105)
    )
    if support.sum() < 5:
        return None
    return np.array([u, v])
