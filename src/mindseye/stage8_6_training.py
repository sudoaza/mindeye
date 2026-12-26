"""Stage 8.6 — learning rates that follow the validation of every group, and the check that auxiliary losses do not work against the images."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

PEAKS = {"queries": 2e-4, "adapter": 1e-4, "semantics": 3e-4, "appearance": 3e-4, "l06": 1e-4, "attention": 3e-5, "projection": 3e-5, "ridge": 1e-5, "lora": 3e-6, "affine": 3e-6}
BLOCK = {"queries": 1, "adapter": 1, "semantics": 1, "appearance": 1, "l06": 1, "attention": 2, "projection": 2, "ridge": 2, "lora": 3, "affine": 3}
PLATEAU = {"projection": ("global", 0.002, 3), "ridge": ("spatial", 0.0005, 4), "semantics": ("semantics", 0.002, 3), "appearance": ("appearance", 0.002, 3), "l06": ("l06", 0.001, 3)} | {
    k: ("J", 0.01, 4) for k in ("queries", "attention", "adapter", "lora", "affine")}
CLIP = {"lora": 0.25}  # every other group is clipped to a norm of 1
PRIMARY_TERMS = ("global", "spatial", "teacher")


def base(group: str) -> str:
    return group.removesuffix(" plain")


class GroupSchedule:
    """5% warmup when a group is unlocked, then its peak rate; half of it on a plateau. The third plateau freezes the group."""

    def __init__(self, groups: Mapping[str, Sequence[nn.Parameter]], peaks: Mapping[str, float] = PEAKS) -> None:
        self.peaks = dict(peaks)
        if unknown := {base(k) for k in groups} - self.peaks.keys():
            raise ValueError(f"groups without a learning rate: {unknown}")
        self.groups = {k: list(v) for k, v in groups.items()}
        ids = [id(p) for v in self.groups.values() for p in v]
        if len(ids) != len(set(ids)):
            raise ValueError("a parameter is in two groups")
        self.adam = torch.optim.AdamW([{"params": v, "lr": 0.0, "name": k, "weight_decay": 0.0 if k.endswith(" plain") or base(k) == "affine" else 0.01} for k, v in self.groups.items()],
                                      betas=(0.9, 0.999), eps=1e-8)
        self.state = {k: {"unlocked": False, "steps": 0, "warmup": 1, "halvings": 0, "best": None, "bad": 0, "frozen": False} for k in dict.fromkeys(map(base, self.groups))}
        self.scale = 1.0
        self.apply()

    def unlock(self, names: Sequence[str], steps: int) -> None:
        for k in names:
            if k in self.state and not self.state[k]["unlocked"]:
                self.state[k] |= {"unlocked": True, "warmup": max(1, round(0.05 * steps))}
        self.apply()

    def freeze(self, name: str) -> None:
        self.state[name]["frozen"] = True
        self.apply()

    def on(self, name: str) -> bool:
        s = self.state[name]
        return s["unlocked"] and not s["frozen"]

    def apply(self) -> None:
        for k, ps in self.groups.items():
            for p in ps:
                p.requires_grad_(self.on(base(k)))

    def rate(self, name: str) -> float:
        s = self.state[name]
        return self.scale * self.peaks[name] * 0.5 ** s["halvings"] * min(1.0, (s["steps"] + 1) / s["warmup"]) if self.on(name) else 0.0

    def step(self) -> dict[str, float]:
        for g in self.adam.param_groups:
            g["lr"] = self.rate(base(g["name"]))
        norms = {}
        for k in self.state:  # one large group must not shrink the steps of the others
            own = [p for name, ps in self.groups.items() if base(name) == k for p in ps if p.grad is not None]
            if own:
                norms[k] = float(nn.utils.clip_grad_norm_(own, CLIP.get(k, 1.0), error_if_nonfinite=True))
        self.adam.step()
        self.adam.zero_grad(set_to_none=True)
        for k, s in self.state.items():
            s["steps"] += self.on(k)
        return norms

    def observe(self, metrics: Mapping[str, float]) -> dict[str, str]:
        """After every validation. Returns what happened to which group."""
        events = {}
        for k, s in self.state.items():
            name, delta, patience = PLATEAU[k]
            if not self.on(k) or name not in metrics:
                continue
            if s["best"] is None or metrics[name] > s["best"] + delta:
                s |= {"best": metrics[name], "bad": 0}
                continue
            s["bad"] += 1
            if s["bad"] >= patience:
                s["bad"] = 0
                if s["halvings"] == 2:
                    s["frozen"], events[k] = True, "frozen"
                else:
                    s["halvings"], events[k] = s["halvings"] + 1, "halved"
        self.apply()
        return events

    def state_dict(self) -> dict[str, Any]:
        return {"adam": self.adam.state_dict(), "state": {k: dict(v) for k, v in self.state.items()}, "scale": self.scale}

    def load_state_dict(self, saved: Mapping[str, Any]) -> None:
        """Groups that the saved run did not have (LoRA) start fresh, the others keep their moments."""
        mine, theirs = self.adam.state_dict(), saved["adam"]
        at = {g["name"]: g["params"] for g in theirs["param_groups"]}
        mine["state"] = {i: theirs["state"][j] for g in mine["param_groups"] for i, j in zip(g["params"], at.get(g["name"], ())) if j in theirs["state"]}
        self.adam.load_state_dict(mine)
        self.scale = saved["scale"]
        for k, v in saved["state"].items():
            if k in self.state:
                self.state[k] = dict(v)
        self.apply()


class Audit:
    """Every 100 steps: gradient of each auxiliary loss on shared weights against that of all primary losses together."""

    def __init__(self) -> None:
        self.bad: dict[str, int] = {}
        self.cuts: dict[str, int] = {}
        self.log: list[dict[str, Any]] = []

    def __call__(self, step: int, terms: Mapping[str, torch.Tensor], shared: Sequence[nn.Parameter], weights: dict[str, float]) -> None:
        """Three bad measurements in a row halve the weight of a loss, the third cut removes it."""
        extra = [k for k in terms if k not in PRIMARY_TERMS]
        if not extra or not shared:
            return
        flat = lambda v: torch.cat([(torch.zeros_like(p) if g is None else g).float().flatten() for g, p in zip(torch.autograd.grad(v, list(shared), retain_graph=True, allow_unused=True), shared)])  # noqa: E731
        main = flat(sum(terms[k] for k in PRIMARY_TERMS if k in terms))
        for k in extra:
            g = flat(terms[k])
            ratio, cosine = float(g.norm() / main.norm().clamp(min=1e-12)), float(torch.nn.functional.cosine_similarity(g, main, dim=0))
            self.bad[k] = self.bad.get(k, 0) + 1 if ratio > 2 or cosine < -0.2 else 0
            if self.bad[k] == 3:
                self.bad[k], self.cuts[k] = 0, self.cuts.get(k, 0) + 1
                weights[k] = 0.0 if self.cuts[k] > 2 else weights[k] / 2
            self.log.append({"step": step, "loss": k, "norm_ratio": ratio, "cosine": cosine, "weight": weights[k]})

    def state_dict(self) -> dict[str, Any]:
        return {"bad": dict(self.bad), "cuts": dict(self.cuts), "log": list(self.log)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.bad, self.cuts, self.log = dict(s["bad"]), dict(s["cuts"]), list(s["log"])


def improvement(now: Mapping[str, float], reference: Mapping[str, float]) -> float:
    """J: two points of global identification count as much as 0.005 of spatial cosine."""
    return (now["global"] - reference["global"]) / 0.02 + (now["spatial"] - reference["spatial"]) / 0.005


def acceptable(now: Mapping[str, float], reference: Mapping[str, float]) -> bool:
    return now["global aligned"] >= reference["global aligned"] - 0.01 and now["spatial aligned"] >= reference["spatial aligned"] - 0.002
