"""One synthetic training tick of U and D with a small differentiable readout.
Run at the repo root after patch 02. Does not read EEG, start any jobs or write weights.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from mindseye.stage8_7_model import Edges, Loop, Space, State


def unshared(self, anchor, context, state, steps, start=None):
    r = torch.zeros_like(anchor) if start is None else start
    for k in range(steps):
        end = self(r, k / steps, anchor, context, state)
        r = end if k == steps - 1 else r + (end - r) / (steps - k)
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    dev = torch.device(args.device)
    cfg = json.loads(Path("configs/stage8_7_resolved.json").read_text())["model"]
    torch.manual_seed(880)
    units = {k: torch.tensor(1.) for k in Space.NAMES}
    units.update(u_mean=torch.zeros(63, 768), u_scale=torch.ones(63, 768), d_scale=torch.ones(16, 768),
                 u_residual=torch.ones(768), d_residual=torch.ones(16, 768), feature_mean=torch.zeros(7), feature_scale=torch.ones(7))
    m = Loop(Space(units), cfg).to(dev).train()
    for c in (m.u, m.d):
        torch.nn.init.normal_(c.out.weight, std=0.01)
    shared = [c.correction for c in (m.u, m.d)]
    rand = lambda *s: torch.randn(*s, device=dev)
    n = 8
    u0, raw = rand(n, 63, 768), rand(n, 10, 128)
    present = torch.ones(n, 63, dtype=torch.bool, device=dev)
    state = State(present[:, 0], rand(n, 63, 768), rand(n, 16, 768), rand(n, 16, 768))
    q, same = rand(n).sigmoid(), rand(n).sigmoid()
    w = rand(17, 63) / 8

    def read(tokens):
        z = w @ tokens
        return z[:, 0], z[:, 1:] - z[:, 1:].mean(1, keepdim=True)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def tick(reuse, seed, collect=False):
        for c, faster in zip((m.u, m.d), shared):
            c.correction = faster if reuse else unshared.__get__(c)
        m.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        sync()
        t = time.perf_counter()
        u, a, d, info = m.correct(u0, raw, present, state, same, q, Edges(), read)
        (u.square().mean() + d.square().mean() + a.square().mean() + info["keep"].mean()).backward()
        sync()
        elapsed = (time.perf_counter() - t) * 1000
        if collect:
            g = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
            assert torch.isfinite(g).all() and g.norm() > 0
            return d.detach(), g
        return elapsed

    ref, grad = tick(False, 100, True)
    new, grad2 = tick(True, 100, True)
    delta, rel = float((ref - new).abs().max()), float((grad - grad2).norm() / grad.norm())
    del ref, grad, new, grad2
    times = [[], []]
    for i in range(-2, args.pairs):
        for j in (i % 2, 1 - i % 2):
            elapsed = tick(bool(j), 1000 + i)
            if i >= 0:
                times[j].append(elapsed)
    old, new = map(statistics.median, times)
    print(json.dumps(dict(torch=torch.__version__, device=str(dev), threads=torch.get_num_threads(), pairs=args.pairs,
                          unshared_ms=old, shared_ms=new, percent_time_saved=100*(1-new/old), max_abs_d=delta,
                          relative_gradient_l2=rel, times_ms=times), indent=2))


if __name__ == "__main__":
    main()
