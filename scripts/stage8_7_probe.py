"""Probes after F-D: can the denoiser learn at all, and which level carries the gain of E2? Runs with the F-D schedule of commit a2684bc."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
args = ["run_stage8_7.py", "--config", "configs/stage8_7.json", "--out-dir", "/tmp/out/b", "--phase", "F", "--arm", "F-D"]
sys.argv = [args[0], "--phases", "inventory", "--out-dir", "/tmp/out/b"]
import run_stage8_5  # noqa
import numpy as np, torch
import torch.nn.functional as F
import stage8_7_diffusion as f
import mindseye.stage8_7_flow as flow
OUT = Path("/workspace/things-eeg2/stage8_7/recurrent/f/probe.json")

def probe(lab, inv, out, a, seed, arm, smoke):
    cfg = inv.cfg; home = out / "recurrent/mixed_v2_short"
    begin = f.opened(home / f"E1_s{seed}.pt")["best"]
    streams, _, _ = f.streams_.prepared(lab, inv, out, a, seed, False)
    loop = f.Loop(f.Space({k: begin[f"space.{k}"] for k in f.Space.NAMES}), cfg["model"]).to(lab.run.dev)
    for s in streams.values(): s.disturbed.keep = 400
    boot, res = cfg["given"]["seeds"]["bootstrap"], {"levels": {}, "denoiser": {}}
    ends = {"NOD": ("pairwise, late", "pairwise, early"), "THINGS": ("pairwise, nearest", "4x4, aligned")}
    def told(diff, n): return {k: {q: round(100 * v, 2) for q, v in r.items() if q in ("mean", "low", "high")} for k, r in f.tested({"x": {k: diff[k] for k in ends[n]}}, boot)["x"].items()}
    for file in ("E2_s33.epoch6", "E2_without_history_s33.epoch6"):
        f.restore(loop, f.opened(home / f"{file}.pt")["model"]); loop.eval()
        for n, s in streams.items():
            h, parts = f.Held(loop, s), {k: [] for k in ("U only", "D only", "both")}
            with torch.no_grad():
                for k in f.s85._slices(len(h.rows), 512):
                    o = h.part(k); u = f.solve(loop, s, h.rows[k], o, "u", None)
                    parts["U only"].append(u["d"].half().cpu())
                    parts["D only"].append(f.solve(loop, s, h.rows[k], o, "d", None)["d"].half().cpu())
                    parts["both"].append(f.solve(loop, s, h.rows[k], o | {"direct": u["d"], "u": u["u"]}, "d", None)["d"].half().cpu())
            base = h.score(loop, h.direct)
            for k, v in parts.items():
                v = h.score(loop, torch.cat(v)); res["levels"][f"{file}, {n}, {k}"] = told({m: v[m] - base[m] for m in ends[n]}, n)
                print(file, n, k, res["levels"][f"{file}, {n}, {k}"], flush=True)
            del h
        OUT.write_text(json.dumps(res))
    f.restore(loop, begin); held = {n: f.Held(loop, s) for n, s in streams.items()}
    plan = [c for e in f.planned(streams, cfg, seed, 1) for c in e]
    pick = {n: np.sort(np.random.default_rng(5).choice(len(h.rows), 1024, replace=False)) for n, h in held.items()}
    def bridged(s, rows, o, draw, at):
        image = torch.as_tensor(s.table["image"][rows], device=s.dev)
        y = loop.space.pack(s.d.targets["glob"][image].float(), s.d.targets["grid"][image].float())
        with torch.no_grad(): ctx = f.solve(loop, s, rows, o, "d", None)["context"]
        t = flow.target_of(loop.space, "d", y, o["direct"])
        return flow.bridge(loop.d, t, f.drawn(s, rows, "d", flow.BRIDGE, seed, draw), at, o["direct"], ctx, o["note"]), t
    @torch.no_grad()
    def unseen():
        loop.eval(); r = {}
        for n, h in held.items():
            for x in (0.0, 0.2, 0.4, 0.6, 0.8):
                m, t = bridged(h.s, h.rows[pick[n]], h.part(torch.as_tensor(pick[n])), 777, torch.full((1024,), x, device=h.s.dev))
                r[f"{n}, s={x}"] = round(float(m.mean()), 4)
            z = F.smooth_l1_loss(torch.zeros_like(t), t, reduction="none").mean(2); r[f"{n}, answer zero"] = round(float(((z[:, 0] + z[:, 1:].mean(1)) / 2).mean()), 4)
        return r
    res["denoiser"]["F-D as trained, epoch 5"] = (f.restore(loop, f.opened(OUT.parent / "F-D_s33.epoch5.pt")["model"]), unseen())[1]
    print("F-D as trained", res["denoiser"]["F-D as trained, epoch 5"], flush=True)
    for lr in (1e-4, 5e-4):
        f.restore(loop, begin)
        for p in loop.parameters(): p.requires_grad_(False)
        ps = [p for v in f.groups_of(loop, "d").values() for p in v]
        for p in ps: p.requires_grad_(True)
        adam = torch.optim.AdamW(ps, lr=lr)
        for k, (n, rows) in enumerate(plan):
            s = streams[n]; o = f.seen(loop, s, rows, 0); loop.d.train()
            m, _ = bridged(s, rows, o, 0, flow.levels_of_noise(len(rows), (seed, 7, k)).to(s.dev))
            m.mean().backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); adam.step(); adam.zero_grad(set_to_none=True)
            if k + 1 in (250, 500, len(plan)):
                name = f"bridge only, lr {lr}, step {k + 1}"; res["denoiser"][name] = unseen(); print(name, res["denoiser"][name], flush=True)
        for n, h in held.items():
            v, base = h.score(loop, h.play(loop, "d", seed, 0)["d"]), h.score(loop, h.direct)
            name = f"bridge only, lr {lr}, from pure noise, {n}"; res["denoiser"][name] = told({m: v[m] - base[m] for m in ends[n]}, n); print(name, res["denoiser"][name], flush=True)
        OUT.write_text(json.dumps(res))

f.diffusion = probe
import run_stage8_7
sys.argv = args
run_stage8_7.main()
