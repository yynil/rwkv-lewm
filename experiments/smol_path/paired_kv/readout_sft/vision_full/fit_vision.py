"""E/F arms derived from readout_v2/fit_readouts. One continuous 40k AdamW stream."""

import hashlib
import os
from pathlib import Path
import time

import torch
from study20 import (
    BATCH,
    TOTAL,
    WARM,
    boundaries,
    cursors,
    epoch_steps,
    evidence,
    restore,
    sample_order,
    seed_current,
    sync_link,
)
from study40 import END, rate as continuation
from sft_alignment import learning_rate
from readouts import ADAPTER
from vision_spec import PARAMETERS, TENSORS, TOWER
from protocol import FIXED, RESERVED, validate_streams, reference_rows


def rate(c, i, total):
    assert total == END
    if i < TOTAL:
        return learning_rate(c, i, TOTAL)
    return continuation(c, i, END)


def optimizer_digest(opt, digest, spec):
    state = opt["state"]
    assert len(state) == spec["tensors"]
    assert all(set(row) == {"step", "exp_avg", "exp_avg_sq"} for row in state.values())
    return digest({f"{i}/{k}": t.reshape(-1) for i, row in state.items() for k, t in row.items()})


def check_state(ck, spec, digest):
    assert ck["spec"] == spec
    assert spec["tensors"] == TENSORS[spec["arm"]] and spec["trainable"] == PARAMETERS[spec["arm"]]
    step = ck["step"]
    assert 1 <= step <= spec["steps"] and len(ck["model"]) == spec["tensors"]
    assert digest(ck["model"]) == ck["sha"]
    assert len(ck["opt"]["state"]) == spec["tensors"] and len(ck["opt"]["param_groups"]) == 1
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

    tower = {k: v for k, v in ck["model"].items() if k.startswith("tuned_vision.")}
    assert sum(v.numel() for v in tower.values()) == TOWER and len(tower) == 197
    assert all(x.dtype == torch.bfloat16 for x in tower.values())
    assert ADAPTER in ck["model"] and ck["model"][ADAPTER].shape == (192, 192)
    assert sum(t.numel() for t in ck["model"].values()) == spec["trainable"]
    assert ck["moments"] == optimizer_digest(ck["opt"], digest, spec)
    assert ck["rng_hash"] == digest({str(i): t for i, t in enumerate(ck["rng"])})
    assert len(ck["rng"]) == 2 and len(ck["stream"]) == 64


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


def evaluate(
    q, actor, net, folder, spec, step, weight, stop, status, validate, *, held=False, reference=None
):
    import cadence

    tag = "new" if held else "eval"
    path = folder / f"{tag}-{step:05}.json"
    assert actor.net is net and (step in RESERVED if held else step in FIXED)
    try:
        cadence.evaluate(
            q, actor, net, folder, spec, step, weight, stop, status, validate, held=held
        )
    finally:
        net.train()
    result = q.read(path)
    if reference is not None:
        from forecast import probe

        net.eval()
        try:
            probe(q, actor, folder, spec, step, weight, stop, held)
        finally:
            net.train()
    if reference is not None:
        anchor = q.read(reference / f"{tag}-40000.json")
        cadence.check_match(result, anchor, same_policy=False)
        for x, y in zip(result["blocks"], anchor["blocks"], strict=True):
            assert x["base_stream"] == y["base_stream"]
    return result


def fit(
    folder, net, dataset, actor, spec, q, tr, stop, validate, fresh, reference, *, proof_only=False
):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    atomic = q.tower.atomic
    name, seed = spec["arm"], spec["seed"]
    assert name in ("E", "F") and seed in (1000, 2000) and net.hybrid
    total, milestones, lr_fn = END, FIXED, rate
    order = sample_order(seed, total)
    for k, ids in (("order", order), ("first_order", order[:TOTAL])):
        assert spec[k] == hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    expected = reference_rows(fresh, seed)
    assert (spec["steps"], spec["eval_steps"]) == (total, list(milestones))
    if (folder / "spec.json").exists():
        assert q.read(folder / "spec.json") == spec
    else:
        atomic(folder / "spec.json", spec)
    path = folder / "last.pt"
    proof = folder / "restart-test.pt"
    net.train()
    params = list(net.parameters_for_sft().values())
    assert len(params) == spec["tensors"] and sum(v.numel() for v in params) == spec["trainable"]
    assert tr.digest(tr.saved_state(net)) == spec["initial"]
    assert tr.digest(actor.front.tower.state_dict()) == spec["initial_tower"]
    c = net.config
    c.scheduler_warmup_steps = WARM
    c.scheduler_decay_steps = TOTAL
    # The native expert preset constructs A. The trainable set is registered before AdamW.
    assert c.train_expert_only and c.train_state_proj
    assert net.flow.tuned_vision is actor.front.tower
    assert all(p.requires_grad for p in actor.front.tower.parameters())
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
    stream = spec["first_order"]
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
            rng_hash=tr.digest({str(i): t for i, t in enumerate(cursors())}),
            moments=optimizer_digest(opt.state_dict(), tr.digest, spec),
            rows=rows,
            stream=stream,
        )
        atomic_state(target, ck, atomic, tr.digest)
        return sha

    def load(target):
        # A private mmap is fine for checking. Load into owned storage for AdamW.
        ck = torch.load(target, weights_only=True, map_location="cpu")
        check_state(ck, spec, tr.digest)
        assert list(ck["model"]) == list(net.parameters_for_sft())
        restore(ck, net, opt, tr)
        assert optimizer_digest(opt.state_dict(), tr.digest, spec) == ck["moments"]
        assert opt.state_dict()["param_groups"] == ck["opt"]["param_groups"]
        assert all(torch.equal(a, b) for a, b in zip(cursors(), ck["rng"], strict=True))
        if ck["step"] > 1:
            validate_streams(ck["rows"], expected)
        return ck["step"], ck["sha"], ck["rows"], ck["stream"]

    groups = [
        list(actor.front.tower.parameters()),
        [p for p in actor.world.m.parameters() if p.requires_grad],
        [p for p in actor.front.connector.parameters() if p.requires_grad],
        [p for p in net.flow.vlm_with_expert.vlm.parameters() if p.requires_grad],
    ]
    assert all(bool(g) == (name == "F") for g in groups[1:])

    def update(i):
        opt.zero_grad(set_to_none=True)
        v, w, p, a, mask = dataset.load(order[i].numpy())
        noise = net.flow.sample_noise((BATCH, 50, 32), v.device)
        t = net.flow.sample_time(BATCH, v.device)
        rate = lr_fn(c, i, total)
        opt.param_groups[0]["lr"] = rate
        loss = net(v, w if net.hybrid else None, p, a, mask, noise, t) / (2 * mask.sum()).clamp_min(
            1
        )
        loss.backward()
        if i == 0:
            assert all(x.grad is not None for x in params)
            assert net.parameters_for_sft()[ADAPTER].grad.norm() > 0
            assert all(p.grad is not None for p in actor.front.tower.parameters())
            assert all(
                next(layer.parameters()).grad.norm() > 0
                for layer in actor.front.tower.encoder.layers
            )
            if name == "E":
                assert all(
                    x.grad is None and not x.requires_grad
                    for mod in (actor.front.connector, actor.world.m, net.flow.vlm_with_expert.vlm)
                    for x in mod.parameters()
                )
            else:
                assert all(p.grad.detach().norm() > 0 for p in params)
            assert (
                net.flow.state_proj.weight.grad.norm() > 0
                and net.flow.action_out_proj.weight.grad.norm() > 0
            )
            assert all(
                next(x.parameters()).grad.norm() > 0
                for x in net.flow.vlm_with_expert.lm_expert.layers
            )
        norms = [
            torch.stack([x.grad.detach().float().norm() for x in group]).norm()
            if group
            else loss.detach().new_zeros(())
            for group in groups
        ]
        grad = torch.nn.utils.clip_grad_norm_(
            params, c.optimizer_grad_clip_norm, error_if_nonfinite=True
        )
        opt.step()
        scores = torch.stack(
            (loss.detach(), grad, (grad > c.optimizer_grad_clip_norm).float(), *norms)
        )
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
            evaluate(
                q,
                actor,
                net,
                folder,
                spec,
                last,
                last_sha,
                stop,
                status,
                validate,
                reference=reference,
            )
    else:
        assert not any(folder.glob("step-*.pt")) and not any(folder.glob("eval-*.json"))
        status("restart_test", 0)
        # Run update two twice and verify model, optimizer, draws and RNG after reload.
        pristine = {k: v.detach().clone() for k, v in net.parameters_for_sft().items()}
        first_loss = float(update(0)[0][0])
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
        for group in groups:
            if group:
                members = {id(x) for x in group}
                assert any(
                    not torch.equal(pristine[k], p)
                    for k, p in net.parameters_for_sft().items()
                    if id(p) in members
                )
        print(folder.name, "two updates and parameter changes", first_loss, flush=True)
        load(proof)
        replay = second()
        assert replay == a, (a, replay)
        initial = q.read(folder / "spec.json")["initial"]
        atomic(
            folder / "restart.json",
            dict(
                replayed=True,
                first_loss=first_loss,
                step=2,
                model=a[0],
                optimizer=a[1],
                draws=a[2],
                initial=initial,
            ),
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
    if not proof_only:
        from ef_guard import wait_pair

        wait_pair(folder, spec, stop)
    if proof_only:
        assert reference is None and folder.name.startswith("accept-")
    limits = sorted(t for t in boundaries(total) if t > last and (not proof_only or t <= 2))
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
        loss, grad, clipped, vision_grad, world_grad, connector_grad, prefix_grad = values.mean(
            0
        ).tolist()
        rows.append(
            dict(
                step=end,
                count=end - last,
                loss=loss,
                vision_grad=vision_grad,
                world_grad=world_grad,
                connector_grad=connector_grad,
                prefix_grad=prefix_grad,
                grad=grad,
                clip=clipped,
                max_grad=float(values[:, 1].max()),
                lr=lr_fn(c, end - 1, total),
                seconds=seconds,
                peak_MiB=peak,
                stream=stream,
            )
        )
        validate_streams(rows, expected)
        if end == 2:
            assert tr.digest(tr.saved_state(net)) == q.read(folder / "restart.json")["model"]
        last = end
        atomic(folder / "curve.json", rows)
        status("train", end)
        if end in epoch_steps(total) or end in milestones or end == 2:
            status("checkpoint", end)
            last_sha = save(path, end)
            checkpoint_step = end
            status("train", end)
            print(folder.name, "saved", end, round(loss, 5), round(grad, 4), flush=True)
        if end in milestones:
            sync_link(path, folder / f"step-{end:05}.pt")
            evaluate(
                q,
                actor,
                net,
                folder,
                spec,
                end,
                last_sha,
                stop,
                status,
                validate,
                reference=reference,
            )
            status("train", end)
    if proof_only:
        assert last == 2
        return last_sha, opt
    assert last == total and last_sha == tr.digest(tr.saved_state(net))
    if name == "E":
        assert all(
            not x.requires_grad and x.grad is None
            for m in (actor.world.m, actor.front.connector)
            for x in m.parameters()
        )
    assert tr.digest(actor.front.tower.state_dict()) != spec["initial_tower"]
    final = {}
    for end in milestones:
        rec = q.read(folder / f"eval-{end:05}.json")
        assert rec["step"] == end and rec["spec"] == spec
        validate(rec["rows"])
        assert rec["summary"] == q.summarize(rec["rows"])
        assert (folder / f"step-{end:05}.pt").exists()
        final[str(end)] = rec["summary"]
    receipt = dict(step=last, spec=spec, stream=stream, sha=last_sha, scores=final)
    atomic(folder / "complete.json", receipt)
    status("complete", last, 100)
