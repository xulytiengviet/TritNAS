"""Named-axis contraction and reusable plan/run CPU reference."""
from dataclasses import dataclass
import string
import torch

@dataclass(frozen=True)
class Plan:
    equation: str
    shapes: tuple
    dtype: torch.dtype
    device: torch.device

    def run(self, *xs):
        if tuple(tuple(x.shape) for x in xs) != self.shapes:
            raise ValueError("shape changed; replan")
        if any(x.dtype != self.dtype or x.device != self.device for x in xs):
            raise ValueError("dtype/device changed; replan")
        return torch.einsum(self.equation, *xs)

def plan(inputs, output, *xs):
    axes = [tuple(s.split()) for s in inputs]
    out = tuple(output.split())
    if not xs or len(xs) != len(axes):
        raise ValueError("operand count")
    names = list(dict.fromkeys(n for a in axes for n in a))
    if len(names) > 52 or len(set(out)) != len(out) or not set(out) <= set(names):
        raise ValueError("invalid output axes")
    sizes = {}
    for a, x in zip(axes, xs):
        if len(a) != x.ndim or x.dtype != xs[0].dtype or x.device != xs[0].device:
            raise ValueError("invalid rank/dtype/device")
        for n, size in zip(a, x.shape):
            if n in sizes and sizes[n] != size:
                raise ValueError("dimension mismatch")
            sizes[n] = size
    mapping = dict(zip(names, string.ascii_letters))
    eq = ",".join("".join(mapping[n] for n in a) for a in axes) + "->" + "".join(mapping[n] for n in out)
    return Plan(eq, tuple(tuple(x.shape) for x in xs), xs[0].dtype, xs[0].device)

def ternary_linear(x, q, scale):
    """Reference contraction, no fused kernel or GPU speed claim."""
    return plan(["batch input", "output input"], "batch output", x, q).run(x, q) * scale.reshape(1,-1)
