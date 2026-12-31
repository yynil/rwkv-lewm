"""Replay the existing, frozen 10-scene inference path with cached constants."""
import torch
import contextlib


class Constants:
    def __init__(self):
        self.items = {}

    def __getattr__(self, key):
        return getattr(torch, key)

    def tensor(self, value, **kwargs):
        key = (repr(value), repr(kwargs))
        if key not in self.items:
            assert not torch.cuda.is_current_stream_capturing()
            self.items[key] = torch.tensor(value, **kwargs)
        return self.items[key]


@contextlib.contextmanager
def literals():
    import native_flow, lerobot_tensor
    const = Constants()
    assert native_flow.torch is lerobot_tensor.torch is torch
    try:
        native_flow.torch = lerobot_tensor.torch = const
        yield const
    finally:
        native_flow.torch = lerobot_tensor.torch = torch


def capture(fn, *tensors):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        slots = [t.clone() for t in tensors]
        with literals() as const:
            for _ in range(3):
                want = fn(*slots)
            with torch.cuda.graph(graph, stream=stream):
                out = fn(*slots)
        graph.replay()
        assert torch.equal(out, want), (out-want).abs().max()
    torch.cuda.current_stream().wait_stream(stream)

    def call(*args):
        _ = const, fn
        for src, slot in zip(args, slots, strict=True):
            assert src.shape == slot.shape and src.dtype == slot.dtype
            slot.copy_(src)
        graph.replay()
        return out.clone()
    return call


def fast_front(front, rgb):
    model = front.tower
    emb = model.embeddings
    ids = []
    hook = emb.position_embedding.register_forward_pre_hook(lambda _m, a: ids.append(a[0].clone()))
    try:
        ref = front(rgb)
    finally:
        hook.remove()
    assert len(ids) == 1
    position = emb.position_embedding(ids[0])
    def fn(pixels):
        raw = emb.patch_embedding(front.prepare(pixels)).flatten(2).transpose(1, 2)
        x = model.encoder(inputs_embeds=raw + position, attention_mask=None).last_hidden_state
        return front.connector(model.post_layernorm(x))
    optimized = capture(fn, rgb)
    assert torch.equal(optimized(rgb), ref)
    other = rgb.roll(7, dims=2)
    assert torch.equal(optimized(other), front(other))
    return optimized
