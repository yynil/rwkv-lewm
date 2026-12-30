"""Four independent PushT fits. Each local batch is one optimizer update.

The caller supplies the verified frozen runtime, precomputed demonstration
inputs, model pair interface, and paired_train's state helpers. No optimizer
or gradient communication occurs between workers.
"""

from pathlib import Path
import os
import time
import math
import hashlib

import torch

from execute_eight import run as rollout

TOTAL = 20_000
WARM = 1_000
BATCH = 32
N = 25_650
EVAL = (5000, 10000, 15000, 20000)
JOBS = (("SmolVLA", 1000), ("Hybrid", 1000), ("SmolVLA", 2000), ("Hybrid", 2000))


def sample_order(seed, total=TOTAL):
    # Carry all 18 tail frames into the next shuffled pass.
    generator = torch.Generator().manual_seed(seed)
    passes = math.ceil(total * BATCH / N)
    return torch.cat([torch.randperm(N, generator=generator) for _ in range(passes)])[
        : total * BATCH
    ].reshape(total, BATCH)


def boundaries(total=TOTAL):
    return set(range(50, total + 1, 50)) | epoch_steps(total) | {2, 10}


def epoch_steps(total=TOTAL):
    return {math.ceil(i * N / BATCH) for i in range(1, total * BATCH // N + 1)}


def check_state(ck, spec, digest):
    assert ck["spec"] == spec
    step = ck["step"]
    assert 1 <= step <= spec["steps"] and len(ck["model"]) == 155
    assert digest(ck["model"]) == ck["sha"]
    assert len(ck["opt"]["state"]) == 155 and len(ck["opt"]["param_groups"]) == 1
    assert {int(s["step"]) for s in ck["opt"]["state"].values()} == {step}
    assert all(torch.isfinite(v).all() for v in ck["model"].values())
    assert all(
        torch.isfinite(v).all()
        for s in ck["opt"]["state"].values()
        for v in s.values()
        if torch.is_tensor(v)
    )
    assert all(t.dtype == torch.uint8 and t.numel() > 0 for t in ck["rng"])
    if step > 1:
        assert [x["step"] for x in ck["rows"]] == sorted(
            t for t in boundaries(spec["steps"]) if t <= step
        )
        assert ck["rows"][-1]["stream"] == ck["stream"]


def sync_link(original, alias):
    if alias.exists():
        assert os.path.samefile(original, alias)
        return
    os.link(original, alias)
    fd = os.open(alias.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_state(path, state, atomic, digest):
    # Validate the durable candidate before changing the resume pointer.
    pending = path.with_name(path.name + ".pending")
    atomic(pending, state, True)
    reread = torch.load(pending, weights_only=True, map_location="cpu", mmap=True)
    check_state(reread, state["spec"], digest)
    assert reread["sha"] == state["sha"] and reread["step"] == state["step"]
    del reread
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seed_current(seed):
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def cursors():
    return (torch.get_rng_state(), torch.cuda.get_rng_state())


def restore(ck, net, opt, tr):
    params = net.parameters_for_sft()
    assert set(params) == set(ck["model"])
    with torch.no_grad():
        for k, v in params.items():
            assert ck["model"][k].dtype == v.dtype
            v.copy_(ck["model"][k])
    opt.load_state_dict(ck["opt"])
    assert tr.digest(tr.saved_state(net)) == ck["sha"]
    torch.set_rng_state(ck["rng"][0])
    torch.cuda.set_rng_state(ck["rng"][1])


def evidence(stream, indices, draws, times, masks):
    h = hashlib.sha256(bytes.fromhex(stream))
    for tensor in (indices, torch.stack(draws), torch.stack(times), torch.stack(masks)):
        h.update(tensor.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def evaluate(q, actor, net, folder, spec, step, sha, stop, status, validate, *, held=False):
    prefix = "new" if held else "eval"
    path = folder / f"{prefix}-{step:05}.json"
    first, last = spec["new_starts" if held else "starts"]
    assert last == first + 99

    def verify(r):
        assert r["spec"] == spec and r["step"] == step and r["sha"] == sha
        validate(r["rows"], range(first, last + 1))
        assert q.summarize(r["rows"]) == r["summary"]
        assert len(r["blocks"]) == 10

    if path.exists():
        verify(q.read(path))
        return
    actor.net = net.eval()
    rows, blocks = [], []
    start = time.monotonic()
    status("eval", step, 0)
    before = cursors()
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        pool = q.Pool(3)
        try:
            seed_current(spec["new_seed" if held else "eval_seed"])
            for i in range(10):
                stop()
                item = rollout(pool, actor, first + 10 * i, stream="study", first=first)
                rows.extend(item.pop("rows"))
                blocks.append(item)
                # Keep block-level draws synchronized if all ten finish early.
                for _ in range(item["calls"], 38):
                    torch.normal(mean=0.0, std=1.0, size=(10, 50, 32), device="cuda")
                status("eval", step, len(rows))
        finally:
            pool.close()
    assert all(torch.equal(a, b) for a, b in zip(before, cursors(), strict=True))
    net.train()
    out = dict(
        spec=spec,
        step=step,
        sha=sha,
        blocks=blocks,
        rows=rows,
        summary=q.summarize(rows),
        seconds=time.monotonic() - start,
    )
    verify(out)
    q.tower.atomic(path, out)
    verify(q.read(path))
    print(folder.name, prefix, step, "closed loop", out["summary"], flush=True)


def fit(folder, net, dataset, actor, spec, q, tr, lr_fn, stop, validate, *, parent=None):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    atomic = q.tower.atomic
    name = spec["model"]
    seed = spec["seed"]
    assert (name, seed) in JOBS and net.hybrid == (name == "Hybrid")
    total, milestones = TOTAL, EVAL
    if parent is not None:
        import study40 as extension

        parent = Path(parent)
        assert parent.resolve() != folder.resolve() and parent.name == folder.name
        total, milestones, lr_fn = extension.END, extension.MILESTONES, extension.rate
    order = sample_order(seed, total)
    if parent is None:
        spec = dict(spec, order=hashlib.sha256(order.numpy().tobytes()).hexdigest())
    else:
        spec = extension.specification(parent, spec, order, q)
    assert (spec["steps"], spec["eval_steps"]) == (total, list(milestones))
    if (folder / "spec.json").exists():
        assert q.read(folder / "spec.json") == spec
    else:
        atomic(folder / "spec.json", spec)
    path = folder / "last.pt"
    proof = folder / "restart-test.pt"
    net.train()
    params = list(net.parameters_for_sft().values())
    assert len(params) == 155 and sum(v.numel() for v in params) == 99880992
    assert tr.digest(tr.saved_state(net)) == spec["initial"]
    c = net.config
    c.scheduler_warmup_steps = WARM
    c.scheduler_decay_steps = TOTAL
    assert c.freeze_vision_encoder and c.train_expert_only and c.train_state_proj
    assert (c.optimizer_lr, c.scheduler_decay_lr, c.optimizer_grad_clip_norm) == (
        1e-4,
        2.5e-6,
        10.0,
    )
    # Match the default LeRobot SmolVLA optimizer preset.
    opt = torch.optim.AdamW(
        params,
        lr=c.optimizer_lr,
        betas=tuple(c.optimizer_betas),
        eps=c.optimizer_eps,
        weight_decay=c.optimizer_weight_decay,
        fused=None,
    )
    rows = []
    stream = spec["order"]
    seed_current(seed)
    last = 0
    last_sha = None
    checkpoint_step = 0

    def status(phase, step, n=0):
        atomic(
            folder / "status.json",
            dict(
                model=name,
                seed=seed,
                phase=phase,
                step=step,
                evaluated=n,
                checkpoint=checkpoint_step,
                utc=time.time(),
                last=rows[-1] if rows else None,
            ),
        )

    def save(target, step):
        state = tr.saved_state(net)
        sha = tr.digest(state)
        ck = dict(
            model=state,
            sha=sha,
            step=step,
            opt=opt.state_dict(),
            spec=spec,
            rng=cursors(),
            rows=rows,
            stream=stream,
        )
        atomic_state(target, ck, atomic, tr.digest)
        return sha

    def load(target):
        # A private mmap is fine for checking. Load into owned storage for AdamW.
        ck = torch.load(target, weights_only=True, map_location="cpu")
        check_state(ck, spec, tr.digest)
        if parent is None:
            restore(ck, net, opt, tr)
        else:
            assert ck["step"] > TOTAL
            extension.reload_checked(ck, net, opt, tr)
        return ck["step"], ck["sha"], ck["rows"], ck["stream"]

    def update(i):
        v, w, p, a, mask = dataset.load(order[i].numpy())
        noise = net.flow.sample_noise((BATCH, 50, 32), v.device)
        t = net.flow.sample_time(BATCH, v.device)
        opt.zero_grad(set_to_none=True)
        rate = lr_fn(c, i, total)
        opt.param_groups[0]["lr"] = rate
        loss = net(v, w if net.hybrid else None, p, a, mask, noise, t) / (2 * mask.sum()).clamp_min(
            1
        )
        loss.backward()
        if i == (0 if parent is None else TOTAL):
            assert all(x.grad is not None for x in params)
            assert all(x.grad is None for x in net.flow.vlm_with_expert.vlm.parameters())
            assert (
                net.flow.state_proj.weight.grad.norm() > 0
                and net.flow.action_out_proj.weight.grad.norm() > 0
            )
            assert all(
                next(x.parameters()).grad.norm() > 0
                for x in net.flow.vlm_with_expert.lm_expert.layers
            )
        grad = torch.nn.utils.clip_grad_norm_(
            params, c.optimizer_grad_clip_norm, error_if_nonfinite=True
        )
        opt.step()
        scores = torch.stack((loss.detach(), grad, (grad > c.optimizer_grad_clip_norm).float()))
        return scores, noise, t, mask

    if path.exists():
        last, last_sha, rows, stream = load(path)
        checkpoint_step = last
        atomic(folder / "curve.json", rows)
        for done in milestones:
            if done < last:
                assert (folder / f"eval-{done:05}.json").is_file()
                assert (folder / f"step-{done:05}.pt").is_file()
        if last in milestones:
            sync_link(path, folder / f"step-{last:05}.pt")
            evaluate(q, actor, net, folder, spec, last, last_sha, stop, status, validate)
    elif parent is not None:
        assert not any(folder.glob("step-*.pt")) and not any(folder.glob("eval-*.json"))
        checkpoint_step = TOTAL
        status("replay", TOTAL)
        last, last_sha, rows, stream = extension.replay(
            parent, folder, spec, q, tr, net, opt, update
        )
        atomic(folder / "curve.json", rows)
        status("train", last)
    else:
        assert not any(folder.glob("step-*.pt")) and not any(folder.glob("eval-*.json"))
        status("restart_test", 0)
        # Run update two twice and verify model, optimizer, draws and RNG after reload.
        pristine = {k: v.detach().clone() for k, v in net.parameters_for_sft().items()}
        update(0)
        save(proof, 1)

        def second():
            values = update(1)
            state = {
                str(i) + k: v for i, g in opt.state_dict()["state"].items() for k, v in g.items()
            }
            return (
                tr.digest(tr.saved_state(net)),
                tr.digest({k: v.reshape(-1) for k, v in state.items()}),
                tr.digest({str(j): v for j, v in enumerate((*values, *cursors()))}),
            )

        a = second()
        load(proof)
        assert second() == a
        initial = q.read(folder / "spec.json")["initial"]
        atomic(
            folder / "restart.json",
            dict(replayed=True, step=2, model=a[0], optimizer=a[1], draws=a[2], initial=initial),
        )
        proof.unlink()
        with torch.no_grad():
            for k, v in net.parameters_for_sft().items():
                v.copy_(pristine[k])
        del pristine
        opt.zero_grad(set_to_none=True)
        opt.state.clear()
        seed_current(seed)
        assert tr.digest(tr.saved_state(net)) == initial
        print(folder.name, "verified second update from disk", flush=True)
    limits = sorted(t for t in boundaries(total) if t > last)
    for end in limits:
        stop()
        scores, noise, times, masks = [], [], [], []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        for i in range(last, end):
            s, n, t, m = update(i)
            scores.append(s)
            noise.append(n)
            times.append(t)
            masks.append(m)
        torch.cuda.synchronize()
        seconds = time.monotonic() - tick
        peak = torch.cuda.max_memory_allocated() / 2**20
        values = torch.stack(scores)
        assert torch.isfinite(values).all()
        stream = evidence(stream, order[last:end], noise, times, masks)
        loss, grad, clipped = values.mean(0).tolist()
        rows.append(
            dict(
                step=end,
                count=end - last,
                loss=loss,
                grad=grad,
                clip=clipped,
                max_grad=float(values[:, 1].max()),
                lr=lr_fn(c, end - 1, total),
                seconds=seconds,
                peak_MiB=peak,
                stream=stream,
            )
        )
        if end == 2:
            assert tr.digest(tr.saved_state(net)) == q.read(folder / "restart.json")["model"]
        last = end
        atomic(folder / "curve.json", rows)
        status("train", end)
        if end in epoch_steps(total) or end in milestones:
            status("checkpoint", end)
            last_sha = save(path, end)
            checkpoint_step = end
            status("train", end)
            print(folder.name, "saved", end, round(loss, 5), round(grad, 4), flush=True)
        if end in milestones:
            sync_link(path, folder / f"step-{end:05}.pt")
            evaluate(q, actor, net, folder, spec, end, last_sha, stop, status, validate)
            status("train", end)
    assert last == total and last_sha == tr.digest(tr.saved_state(net))
    final = {}
    for end in milestones:
        rec = q.read(folder / f"eval-{end:05}.json")
        assert rec["step"] == end and rec["spec"] == spec
        validate(rec["rows"])
        assert rec["summary"] == q.summarize(rec["rows"])
        assert (folder / f"step-{end:05}.pt").exists()
        final[str(end)] = rec["summary"]
    receipt = dict(step=last, spec=spec, stream=stream, sha=last_sha, scores=final)
    if parent is not None:
        receipt["new"] = extension.generalization(
            parent, folder, spec, q, tr, net, actor, last_sha, stop, status, validate
        )
    atomic(folder / "complete.json", receipt)
    status("complete", last, 100)
