"""Matched camera perturbations for the frozen four-step contact controller.
Only the rendered observation moves. The physical world and action frame stay fixed.
"""

import argparse
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import torch
import controller
import expert
from bank import atomic_json, sha
from closed import PIN
from fit import ContactWorld
from online import Run, run
from rails import estimate

FIRST = 42000000
CASES = {
    "base": (0, 0, 0),
    "body90": (0, 0, 0),
    "x1": (1, 0, 0),
    "x2": (2, 0, 0),
    "rot1": (0, 0, 1),
    "rot5": (0, 0, 5),
    "both": (1, 0, 5),
    "neg": (-1, 0, -5),
    "rot15": (0, 0, 15),
    "xy": (2, -1, 10),
    "varied": None,
}
S = 512 / 96


def affine(dx, dy, deg):
    M = cv2.getRotationMatrix2D((47.5, 47.5), deg, 1.0)
    M[:, 2] += (dx, dy)
    return M


def warp(rgb, M):
    return cv2.warpAffine(
        rgb,
        M,
        (96, 96),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def undo(pose, dx, dy, deg):
    c, u, p = pose
    rot = np.exp(1j * np.deg2rad(deg))
    shift = S * complex(dx, dy)
    # The block detector subtracts a half-pixel in world coordinates.
    if c is not None:
        center = 255.5 + 255.5j
        c = center + (c - shift - center) * rot
        u *= rot
    if p is not None:
        center = 256 + 256j
        p = center + (p - shift - center) * rot
    return c, u, p


def body_reset(env, seed):
    # Same reset draws as Gym PushT 0.1.8. Only rotate the actual T around its CoG.
    rng = np.random.default_rng(seed)
    s = [
        *rng.integers(50, 450, 2),
        *rng.integers(100, 400, 2),
        rng.uniform(-np.pi, np.pi),
    ]
    s[-1] += np.pi / 2
    return env.reset(seed=seed, options=dict(reset_to_state=s))


class RotatedRun(Run):
    def __init__(self, seed, table):
        super().__init__(seed, table)
        self.rgb, _ = body_reset(self.env, seed)


def pose_for(case, seed):
    if case == "varied":
        return np.random.default_rng(seed + 51000000).uniform([-2, -2, -15], [2, 2, 15])
    return CASES[case]


class Camera:
    def __init__(self, case, mode, seed=FIRST):
        self.case = case
        self.mode = mode
        self.offset = pose_for(case, seed)
        self.estimate = None
        self.fallback = 0
        self.M = affine(*self.offset)
        self.frames = 0
        self.no_block = 0
        self.no_pusher = 0

    def __call__(self, rgb):
        img = rgb if self.case in ("base", "body90") else warp(rgb, self.M)
        pose = expert.measure(img)
        self.frames += 1
        self.no_block += int(pose[0] is None)
        self.no_pusher += int(pose[2] is None)
        if self.mode == "raw":
            return pose
        if self.mode == "known":
            return undo(pose, *self.offset)
        if self.mode == "auto":
            if self.estimate is None:
                self.estimate = estimate(img)
                if self.estimate is None:
                    self.estimate = (0.0, 0.0, 0.0)
                    self.fallback = 1
            return undo(pose, *self.estimate)
        raise ValueError(self.mode)


def evaluate(model, table, out, case, mode, n):
    if mode == "auto" or case == "varied":
        return evaluate_static_camera(model, table, out, case, mode, n)
    cam = Camera(case, mode)
    name = case + "-" + mode
    with patch.object(controller, "measure", cam):
        run(
            model,
            table,
            out,
            name,
            4,
            RotatedRun if case == "body90" else Run,
            (FIRST, n),
        )
    atomic_json(
        out / (name + "-detection.json"),
        dict(frames=cam.frames, no_block=cam.no_block, no_pusher=cam.no_pusher),
    )


def evaluate_static_camera(model, table, out, case, mode, n):
    # Allow a different fixed camera in each rollout. Each estimate is made
    # once, on the first observed frame of that episode. It never reads metadata.
    cameras = []

    class Mounted(Run):
        def __init__(self, seed, table):
            super().__init__(seed, table)
            self.camera = Camera(case, mode, seed)
            cameras.append(self.camera)

        def observe(self):
            with patch.object(controller, "measure", self.camera):
                return super().observe()

    assert case not in ("body90", "base")
    name = case + "-" + mode
    run(model, table, out, name, 4, Mounted, (FIRST, n))
    stats = {
        k: sum(getattr(c, k) for c in cameras)
        for k in ("frames", "no_block", "no_pusher", "fallback")
    }
    if mode == "auto":
        errors = np.abs(np.array([np.asarray(c.estimate) - c.offset for c in cameras]))
        stats["mean_absolute_calibration_xy_deg"] = errors.mean(0).tolist()
    atomic_json(out / (name + "-detection.json"), stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=["raw", "known", "auto"])
    p.add_argument("cases", nargs="+", choices=list(CASES))
    p.add_argument("--n", type=int, default=100)
    args = p.parse_args()
    assert args.n > 0 and args.n % 100 == 0
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert sha(expert.__file__) == PIN
    ck = torch.load(
        args.root / "last.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert ck["history"][-1]["step"] == 3543
    world = ContactWorld()
    world.load_state_dict(ck["model"], strict=True)
    world.cuda().eval()
    table = controller.effects(np.load(args.root / "responses.npy"))
    for case in args.cases:
        evaluate(world, table, args.out, case, args.mode, args.n)
