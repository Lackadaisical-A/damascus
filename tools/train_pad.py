"""Fit a fixed-finger image landmark from the local SO-101 URDF and binary STLs.

Run in the existing CUDA policy environment. No robot, sensor or saved take
is used. The output is a sequence of convolution weights, never motor settings.
"""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "so101_sim/model"
URDF = ET.parse(MODEL / "so101_new_calib.urdf")
SIZE = 96
BATCH = 48


def origin(element):
    o = element.find("origin")
    return (
        np.fromstring(o.get("xyz"), sep=" "),
        Rotation.from_euler("xyz", np.fromstring(o.get("rpy"), sep=" ")).as_matrix(),
    )


def sample(link, i, n, rng):
    visual = URDF.find(f"link[@name='{link}']").findall("visual")[i]
    path = MODEL / visual.find("geometry/mesh").get("filename")
    triangles = np.fromfile(
        path,
        dtype=[("normal", "3f"), ("points", "(3,3)f"), ("data", "u2")],
        offset=84,
    )["points"].astype(float)
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    faces = triangles[rng.choice(len(area), n, p=area / area.sum())]
    weights = rng.dirichlet([1, 1, 1], n)
    pos, rotation = origin(visual)
    return np.einsum("nki,nk->ni", faces, weights) @ rotation.T + pos


def tensor(value):
    return torch.as_tensor(value, device="cuda", dtype=torch.float32)


def uniform(low, high):
    return low + (high - low) * torch.rand((BATCH, 1), device="cuda")


def rotate(a, b, angle):
    return a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()


class Renderer:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        pad, frame = origin(URDF.find("joint[@name='gripper_frame_joint']"))
        jaw, hinge = origin(URDF.find("joint[@name='gripper']"))
        fixed = sample("gripper_link", 1, 11000, rng)
        motor = sample("gripper_link", 0, 5000, rng)
        self.static = tensor((np.vstack((fixed, motor)) - pad) @ frame * 1000)
        self.jaw = tensor(sample("moving_jaw_so101_v1_link", 0, 6000, rng) * 1000)
        self.hinge = tensor(hinge.T @ frame)
        self.offset = tensor((jaw - pad) @ frame * 1000)
        self.y, self.x = torch.meshgrid(
            *[torch.arange(SIZE, device="cuda")] * 2, indexing="ij"
        )

    def batch(self):
        # Rotate the moving jaw about its own pivot. The label stays exactly
        # at the fixed gripper_frame_joint, not at the furthest silhouette.
        a, b, c = self.jaw.T
        a, b = rotate(a, b, uniform(-0.15, 1.15))
        moving = torch.stack((a, b, c.expand_as(a)), -1) @ self.hinge + self.offset
        xyz = torch.cat((self.static.expand(BATCH, -1, -1), moving), 1)
        x, y, z = xyz.unbind(-1)
        x, y = rotate(x, y, uniform(-2, 2))
        y, z = rotate(y, z, uniform(-2.62, -0.52))
        x, y = rotate(x, y, uniform(-0.65, 0.65))
        scale = uniform(0.37, 0.56) / (1 + z / uniform(380, 1200))
        tx, ty = uniform(20, 76), uniform(29, 82)
        u, v = (x * scale + tx).round().long(), (y * scale + ty).round().long()
        index = torch.where(
            (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE), v * SIZE + u, SIZE**2
        )

        # Render only red plastic, with the black motor occluding it.
        def zbuf(indices, values):
            buf = z.new_full((BATCH, SIZE**2 + 1), 1000)
            buf.scatter_reduce_(1, indices, values, "amin")
            return buf[:, :-1].reshape(BATCH, 1, SIZE, SIZE)

        depth = zbuf(index, z)
        index[:, 11000:16000] = SIZE**2
        mask = (zbuf(index, z) == depth) & (depth < 999)
        present = (uniform(0, 1) > 0.12)[:, :, None, None]
        mask = mask & present
        # Add holes, unrelated red patches, and partial obstructions.
        mask &= torch.rand(mask.shape, device="cuda") > 0.045

        def rectangle():
            return (
                (abs(self.x.flatten() - uniform(0, SIZE)) < uniform(2, 21))
                & (abs(self.y.flatten() - uniform(0, SIZE)) < uniform(2, 30))
            ).reshape_as(mask)

        cover = rectangle() & (uniform(0, 1) < 0.55)[:, :, None, None]
        mask &= ~cover
        near = (self.x.flatten() - tx) ** 2 + (self.y.flatten() - ty) ** 2 < 16
        visible = (mask.flatten(1) & near).sum(1) >= 4
        mask |= rectangle() & (uniform(0, 1) < 0.65)[:, :, None, None] & ~cover
        output_y, output_x = self.y[::4, ::4].flatten(), self.x[::4, ::4].flatten()
        d2 = (output_x - tx) ** 2 + (output_y - ty) ** 2
        label = torch.exp(-d2 / 16).reshape(BATCH, 1, 24, 24)
        label *= visible[:, None, None, None]
        return mask.float(), label, torch.cat((tx, ty), 1)


def network():
    layers = []
    for source, dest, size, stride, dilation in [
        (1, 12, 5, 2, 1),
        (12, 16, 3, 1, 1),
        (16, 24, 3, 2, 1),
        (24, 24, 3, 1, 1),
        (24, 24, 3, 1, 2),
        (24, 24, 3, 1, 3),
        (24, 1, 1, 1, 1),
    ]:
        layers.extend(
            [
                nn.Conv2d(
                    source,
                    dest,
                    size,
                    stride,
                    (size // 2) * dilation,
                    dilation=dilation,
                ),
                nn.ReLU(),
            ]
        )
    return nn.Sequential(*layers[:-1]).cuda()


@torch.no_grad()
def evaluate(model, renderer):
    errors, empty, peaks, accepted = [], [], [], []
    for _ in range(20):
        mask, label, xy = renderer.batch()
        y = model(mask).flatten(1)
        present = label.flatten(1).amax(1) > 0
        peak, idx = y.max(1)
        pred = torch.stack((idx % 24, idx // 24), 1) * 4
        error = (pred - xy).norm(dim=1)
        errors.append(error[present])
        other = (
            y.masked_fill(
                ((torch.arange(576, device="cuda") % 24 - idx[:, None] % 24).abs() <= 2)
                & (
                    (torch.arange(576, device="cuda") // 24 - idx[:, None] // 24).abs()
                    <= 2
                ),
                -100,
            )
            .max(1)
            .values
        )
        keep = (peak >= 3.5) & (peak - other > 1.25)
        accepted.append(error[present & keep])
        peaks.append(peak[present])
        empty.append(peak[~present])
    for name, values in (
        ("synthetic crop error px", errors),
        ("present logits", peaks),
        ("absent or hidden logits", empty),
        ("accepted crop error px", accepted),
    ):
        vals = torch.cat(values)
        if vals.numel():
            print(
                name,
                len(vals),
                torch.quantile(vals, tensor([0.1, 0.5, 0.9])).cpu().numpy().round(2),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3300)
    parser.add_argument("--out", type=Path, default=ROOT / ".runtime/pad.f32")
    args = parser.parse_args()
    torch.manual_seed(314)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    renderer = Renderer(7)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.002, total_steps=args.steps, pct_start=0.08
    )
    for i in range(args.steps):
        image, target, _ = renderer.batch()
        logits = model(image)
        loss = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=tensor([65])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if i % 400 == 0:
            print(i, round(loss.item(), 5), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    # Raw little-endian out-channel, in-channel, y, x weights then biases.
    np.concatenate(
        [p.detach().cpu().numpy().ravel() for p in model.parameters()]
    ).astype("<f4").tofile(args.out)
    evaluate(model, Renderer(811))


if __name__ == "__main__":
    main()
