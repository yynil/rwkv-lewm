"""Separate inference process. Receive only RGB and opaque slots to associate policy memory."""

import sys


def serve(pipe, encoder_path, contact_folder):
    assert "cv2" not in sys.modules
    sys.modules["cv2"] = None
    import torch
    import numpy as np
    from fit import ContactWorld
    from bank import sha
    from student import Encoder, pose_xy
    from router import ContactPolicy, choose, effects
    import json

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    state = torch.load(encoder_path, map_location="cpu", weights_only=True)
    out_dim = state["view.cnn.14.weight"].shape[0]
    enc = Encoder(wide=out_dim >= 8, lens=out_dim == 9)
    enc.load_state_dict(state, strict=True)
    enc.cuda().eval().to(memory_format=torch.channels_last)
    model = ContactWorld()
    ck = torch.load(
        contact_folder / "last.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert ck["history"][-1]["step"] == 3543 and ck["cfg"]["parent"] is None
    assert json.loads((contact_folder / "query.json").read_text())["responses"] == sha(
        contact_folder / "responses.npy"
    )
    model.load_state_dict(ck["model"], strict=True)
    model.cuda().eval()
    table = effects(np.load(contact_folder / "responses.npy"))
    for name in (
        "cv2",
        "gym_pusht",
        "expert",
        "teacher",
        "rails",
        "augment",
        "studio",
        "video_fit",
    ):
        assert sys.modules.get(name) is None, name
    pipe.send(("ready", sha(encoder_path)))
    with torch.inference_mode():
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            ids, rgb = msg
            if ids is None:
                agents = [ContactPolicy(table) for _ in range(rgb)]
                past = [[] for _ in agents]
                continue
            assert rgb.shape == (len(ids), 96, 96, 3) and rgb.dtype == np.uint8
            result = pose_xy(enc(torch.from_numpy(rgb).cuda())[0]).cpu().numpy()
            assert np.isfinite(result).all()
            cmd = np.empty((len(ids), 2), np.float32)
            batch = {}
            for i, (k, v) in enumerate(zip(ids, result, strict=True)):
                c = complex(*v[:2])
                u = complex(*v[2:4])
                a = complex(*v[4:])
                u = u / abs(u) if abs(u) > 0.01 else 1 + 0j
                agent = agents[k]
                cmd[i] = agent.act((c, u, a))
                t = agent.trace
                if not past[k]:
                    past[k] = [(c, u, a, a)] * 3
                past[k] = past[k][-3:] + [(c, u, a, 0j)]
                if t["state"] == "push":
                    batch[i] = past[k], t["k"], t["d"] * u, t["theta"]
            if batch:
                choices, _ = choose(model, list(batch.values()), 4)
                for i, choice in zip(batch, choices, strict=True):
                    cmd[i] = [choice.real, choice.imag]
                    agents[ids[i]].issued = choice
            for i, k in enumerate(ids):
                past[k][-1] = (*past[k][-1][:3], complex(*cmd[i]))
            assert sys.modules.get("cv2") is None
            pipe.send((cmd, result))
    pipe.close()
