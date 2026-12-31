"""Evaluate frozen PushT rules through the LeRobot simulator and policy stack.

Run from this directory with lerobot[evaluation,pusht]. The optional Gym replay
sees completed actions only. LeRobot supplies every reported success flag.
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from evaluate import PANELS as GYM_PANELS
from evaluate import save_new, score
from pure_pixels import FROZEN

PANELS = {**GYM_PANELS, "independent": (31000000, 10000), "demo": (44113, 3)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_episode(data, episode, env, policy_factory):
    """Reproduce a completed LeRobot episode in a separate, RGB-only Gym instance."""
    from lerobot.utils.constants import ACTION, DONE, OBS_IMAGE, REWARD

    from lerobot_policy import decode_rgb

    mask = data["episode_index"] == episode["episode_ix"]
    # eval_policy pads the terminal observation with a duplicate command and flags.
    actions = data[ACTION][mask][:-1].numpy()
    rewards = data[REWARD][mask][:-1].numpy()
    done = data[DONE][mask][:-1].numpy()
    success = data["next.success"][mask][:-1].numpy()
    frames = decode_rgb(data[OBS_IMAGE][mask])
    n = len(actions)
    assert len(frames) == n + 1 and 1 <= n <= 300
    assert np.array_equal(data["frame_index"][mask].numpy(), np.r_[0:n, n - 1])
    assert done[-1] and not done[:-1].any() and not success[:-1].any()
    assert bool(success[-1]) == bool(episode["success"])
    assert n == 300 or bool(success[-1])
    np.testing.assert_allclose(rewards.sum(), episode["sum_reward"], atol=2e-5, rtol=1e-6)
    policy = policy_factory()
    rgb, _ = env.reset(seed=episode["seed"])
    poses, coverage = [], []
    for i, command in enumerate(actions):
        assert np.array_equal(rgb, frames[i]), (episode["seed"], i, "observation")
        direct = policy.act(rgb)
        assert command.tobytes() == direct.tobytes(), (episode["seed"], i, "command")
        assert env.action_space.contains(command)
        rgb, reward, hit, timeout, info = env.step(command)
        assert bool(hit or timeout) == bool(done[i])
        assert bool(info["is_success"]) == bool(hit) == bool(success[i])
        assert bool(hit) == (info["coverage"] > 0.95)
        assert np.float32(reward) == rewards[i]
        poses.append(info["block_pose"].copy())
        coverage.append(info["coverage"])
    assert np.array_equal(rgb, frames[-1])
    return dict(
        seed=int(episode["seed"]),
        **score(poses, coverage, bool(episode["success"])),
        actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
        rgb_sha256=hashlib.sha256(frames.tobytes()).hexdigest(),
    )


def evaluate_shard(args):
    start, count, batch_size, align, videos = args
    import cv2
    import gymnasium as gym
    import torch
    from lerobot.envs import close_envs, make_env, make_env_pre_post_processors, validate_checkpoint
    from lerobot.envs.configs import PushtEnvConfig
    from lerobot.scripts.lerobot_eval import eval_policy

    import expert
    from lerobot_policy import RuleConfig, RulePolicy, processors
    from table_frame import TableRegistered

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert sha(expert.__file__) == FROZEN
    cfg = PushtEnvConfig()
    assert cfg.gym_id == "gym_pusht/PushT-v0" and cfg.episode_length == 300
    policy = RulePolicy(RuleConfig(align_rails=align))
    assert not list(policy.parameters()) and not policy.state_dict()
    pre, post = processors()
    before, after = make_env_pre_post_processors(cfg, policy.config)
    envs = make_env(cfg, n_envs=batch_size, use_async_envs=False)
    rows = []
    eval_time = 0.0
    try:
        env = envs["PushT-v0"][0]
        assert env.descriptor.control_mode == "position"
        assert env.descriptor.max_episode_steps == 300 and env.descriptor.fps == 10
        assert env.metadata["canonical_observations"]
        validate_checkpoint(
            env.descriptor, policy.config, {}, env_preprocessor=before, env_postprocessor=after
        )
        # The second simulator receives no LeRobot state and cannot influence eval_policy.
        with contextlib.closing(gym.make(cfg.gym_id, obs_type="pixels")) as oracle:
            for offset in range(0, count, batch_size):
                seed = start + offset
                # Keep episode tensors bounded to one vector batch at a time.
                with open(os.devnull, "w") as sink, contextlib.redirect_stderr(sink):
                    result = eval_policy(
                        env,
                        policy,
                        before,
                        after,
                        pre,
                        post,
                        n_episodes=batch_size,
                        start_seed=seed,
                        return_episode_data=True,
                        max_episodes_rendered=batch_size if videos else 0,
                        videos_dir=videos,
                    )
                agg = result["aggregated"]
                assert agg["n_episodes"] == len(result["per_episode"]) == batch_size
                assert [r["seed"] for r in result["per_episode"]] == list(
                    range(seed, seed + batch_size)
                )
                assert sum(bool(r["success"]) for r in result["per_episode"]) == agg["n_success"]
                eval_time += agg["eval_s"]
                for record in result["per_episode"]:
                    rows.append(
                        verify_episode(
                            result["episodes"],
                            record,
                            oracle,
                            TableRegistered if align else expert.Rules,
                        )
                    )
                if videos:
                    assert len(result["video_paths"]) == batch_size
                    assert all(Path(x).stat().st_size > 0 for x in result["video_paths"])
                del result
    finally:
        close_envs(envs)
    assert len(rows) == count and sha(expert.__file__) == FROZEN
    return rows, eval_time


def summarize(rows):
    from lerobot.utils.eval_stats import success_summary

    summary = success_summary([r["success"] for r in rows])
    steps = [r["steps"] for r in rows]
    summary.update(
        actions=sum(steps),
        mean_steps=float(np.mean(steps)),
        max_steps=max(steps),
        median_steps=float(np.median(steps)),
        p99_steps=float(np.percentile(steps, 99)),
        mean_peak=float(np.mean([r["coverage"] for r in rows])),
        reached90=sum(r["reach90"] for r in rows),
        converted=sum(r["reach90"] and r["success"] for r in rows),
        slipped=sum(r["slip"] for r in rows),
        stall24=sum(r["stall24"] for r in rows),
        observed24=sum((r["after90_steps"] or 0) >= 24 for r in rows),
        verified_rgb_frames=sum(steps) + len(rows),
        verified_commands=sum(steps),
    )
    return summary


def compare(rows, file):
    """Optional cross-runtime comparison with independently collected Gym rows."""
    report = json.loads(file.read_bytes())
    assert report["controller_sha256"] == FROZEN
    old = report["rows"]
    assert [r["seed"] for r in rows] == [r["seed"] for r in old]

    def same(key):
        return sum(a[key] == b[key] for a, b in zip(rows, old, strict=True))

    return dict(
        n=len(rows),
        success_agreement=same("success"),
        same_steps=same("steps"),
        identical_action_sequences=same("actions_sha256"),
        gym_versions=report["versions"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument(
        "--panels", nargs="+", choices=PANELS, default=["fixed", "reserved", "fresh"]
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--align-rails", action="store_true")
    parser.add_argument("--gym-results", type=Path, help="Existing evaluate.py results to compare")
    parser.add_argument("--videos", action="store_true", help="Only with --panels demo")
    args = parser.parse_args()
    if (
        not __debug__
        or args.workers < 1
        or args.batch < 1
        or len(args.panels) != len(set(args.panels))
    ):
        parser.error("Enable assertions and choose positive counts and distinct panels")
    if args.videos and args.panels != ["demo"]:
        parser.error("Use --panels demo for videos")
    if args.gym_results and (args.align_rails or not set(args.panels) <= GYM_PANELS.keys()):
        parser.error("Compare the same Gym panels with unchanged rules")
    args.out.mkdir(parents=True, exist_ok=False)
    import cv2
    from lerobot_policy import RulePolicy

    assert not list(RulePolicy().parameters())
    source = Path(__file__).parent
    hashes = {
        k: sha(source / k)
        for k in (
            "expert.py",
            "table_frame.py",
            "lerobot_policy.py",
            "run_lerobot.py",
            "evaluate.py",
        )
    }
    assert hashes["expert.py"] == FROZEN
    deps = {
        k: version(k)
        for k in (
            "lerobot",
            "gym-pusht",
            "gymnasium",
            "pymunk",
            "pygame-ce",
            "shapely",
            "torch",
            "numpy",
        )
    }
    deps.update(opencv=cv2.__version__, python=sys.version.split()[0])
    with contextlib.ExitStack() as stack:
        dispatch = map
        if args.workers > 1:
            dispatch = stack.enter_context(
                ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
            ).map
        for panel in args.panels:
            start, n = PANELS[panel]
            batch = min(args.batch, n)
            if n % batch or (args.videos and batch != n):
                parser.error(
                    "Choose a batch size dividing the panel size, with all three demos together"
                )
            tasks = []
            shard = batch * 10
            for i in range(0, n, shard):
                tasks.append(
                    (
                        start + i,
                        min(n - i, shard),
                        batch,
                        args.align_rails,
                        args.out / "videos" if args.videos else None,
                    )
                )
            before = time.monotonic()
            rows = []
            elapsed = 0.0
            for rr, t in dispatch(evaluate_shard, tasks):
                rows.extend(rr)
                elapsed += t
                if len(rows) % 1000 == 0:
                    print(panel, len(rows), "/", n, flush=True)
            assert [r["seed"] for r in rows] == list(range(start, start + n))
            summary = summarize(rows)
            summary.update(wall_s=time.monotonic() - before, eval_process_s=elapsed)
            if args.gym_results:
                summary["prior_gym"] = compare(rows, args.gym_results / (panel + ".json"))
            assert all(sha(source / k) == v for k, v in hashes.items())
            record = dict(
                panel=panel,
                start=start,
                count=n,
                batch=batch,
                workers=args.workers,
                versions=deps,
                source_sha256=hashes,
                align_rails=args.align_rails,
                summary=summary,
            )
            save_new(args.out / (panel + ".json"), dict(record, rows=rows))
            save_new(args.out / (panel + ".summary.json"), record)
            print(panel, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
