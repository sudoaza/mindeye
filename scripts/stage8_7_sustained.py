"""Stage 8.7, phase C — the direct model on images that stay for 800 ms, and what the later EEG of one presentation adds. Imported by `run_stage8_7.py`."""

from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage8_0 as s80
import run_stage8_1_nod as nod
import stage8_7_data as data
import stage8_7_evidence as evidence
import numpy as np
import torch
import torch.nn.functional as F

import mindseye.stage8_6_training as schedules
import mindseye.stage8_7_train as task
from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage6_2_rae import set_ubm_lora_trainable
from mindseye.stage7_10_spatial import spatial_to_dct15
from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_6_model import Student
from mindseye.stage8_6_training import GroupSchedule
from mindseye.stage8_7_stream import quality, ticks
from mindseye.stage8_7_train import gallery, identity_schedule, lanes, presentation_weights, task_loss
from mindseye.stage8_spatial import bootstrap, by_image, expanded, nearest_tick, pooled
from mindseye.stage8_stream import WINDOW
from mindseye.stage8_validity import retrieval_scores

UNLOCK = {1: ("projection", "ridge", "adapter"), 5: ("queries", "attention"), 11: ("lora",)}  # first epoch of each group
PEAKS = {"extra_queries": "queries", "adapter": "adapter", "projection": "projection", "ridge": "ridge", "lora": "lora"}
BATCH, BINS = 128, ("early", "late")
MEASURES = ("pairwise", "top10", "cosine", "4x4", "4x4 direct")
_log = data._log


class Sustained:
    """EEG, updates and targets of the open NOD runs. Outer runs have no signal here, and their images no target."""

    def __init__(self, lab: s85.Lab, inv: data.Inventory, out: Path) -> None:
        self.lab, self.inv, self.cfg, self.dir, self.dev = lab, inv, inv.cfg["nod"], out / "nod", lab.run.dev
        self.dir.mkdir(parents=True, exist_ok=True)
        self.people = list(self.cfg["subjects"])
        runs = {k: v for k, v in inv.nod_runs.items() if v["role"] != "outer"}
        self.names = sorted({i for v in runs.values() for i, own in zip(v["image"], v["own"]) if own})
        self.role = np.array([inv.nod_role[i] for i in self.names])
        self.targets()
        self.updates(runs)

    # -- images ---------------------------------------------------------------

    @torch.no_grad()
    def targets(self) -> None:
        """Every open image encoded once, compared with the stored target, and centered with the mean of the fit images."""
        path, run, mean = self.dir / "targets.pt", self.lab.run, self.lab.run.position_mean.float()
        paths = {i: str(nod.NOD_ROOT / "stimuli/ImageNet" / f"{i}.JPEG") for i in self.names}
        if not path.is_file():
            parts, load = [], lambda s: s710.s71.load_gt_rgb_256(paths, self.names[s])
            with ThreadPoolExecutor(16) as pool:
                for rgb in pool.map(load, s85._slices(len(self.names), 32)):
                    g, f = decompose_dino_patches(run.image.rae._encode_rgb(rgb.to(self.dev)).float().flatten(2).transpose(1, 2), mean)
                    parts.append((g.cpu(), f.half().cpu()))
            torch.save({"names": self.names, "glob": torch.cat([p[0] for p in parts]), "field": torch.cat([p[1] for p in parts])}, path)
        t = torch.load(path, weights_only=True)
        if t["names"] != self.names:
            raise ValueError("the stored NOD targets belong to other images")
        self.native = {"glob": t["glob"], "field": t["field"]}
        grid = torch.cat([pooled(t["field"][s].to(self.dev).float(), 4) for s in s85._slices(len(self.names), 512)])
        old = torch.load(s80.W / "stage8_1/nod/targets.pt", weights_only=True, mmap=True)
        at = {n: k for k, n in enumerate(old["ids"])}
        some = np.flatnonzero(self.role == "fit")[:: max(1, (self.role == "fit").sum() // 32)][:32]
        want = run.model.dino_native(old["dino"][[at[self.names[k]] for k in some]].float().to(self.dev))
        got = {"global": F.cosine_similarity(t["glob"][some].to(self.dev), want[:, 0]), "coefficients": F.cosine_similarity(spatial_to_dct15(grid[some]).flatten(1), want[:, 1:].flatten(1))}
        self.agreement = {k: float(v.min()) for k, v in got.items()}
        if min(self.agreement.values()) < 0.999:
            _log(f"the stored NOD targets are not used: {self.agreement}")  # the fresh ones are
        fit = torch.as_tensor(np.flatnonzero(self.role == "fit"), device=self.dev)
        glob = t["glob"].to(self.dev)
        self.center = {"glob": glob[fit].mean(0), "grid": grid[fit].mean(0)}
        self.bank = {"glob": glob - self.center["glob"], "grid": grid - self.center["grid"]}
        self.energy, self.pool = float(self.bank["grid"][fit].square().mean()), fit
        self.shown = torch.as_tensor(np.flatnonzero(self.role == "inner"), device=self.dev)  # the gallery of all scores here

    # -- updates --------------------------------------------------------------

    def updates(self, runs: Mapping[tuple[str, int], Mapping[str, Any]]) -> None:
        """One table of all legal updates. `image` is the newest image that is at least 375 ms old; `active` marks the ages with a target."""
        lo, hi = self.cfg["active_ms"]
        row, table, signals, self.start, first, presentations = {n: k for k, n in enumerate(self.names)}, [], [], {}, 0, 0
        jobs = {(k, p): None for k, v in runs.items() for p in self.inv.cfg["stream"]["train_phases_ms" if v["role"] == "fit" else "inner_phases_ms"]}
        with ThreadPoolExecutor(24) as pool:
            good = dict(zip(jobs, pool.map(lambda j: quality(runs[j[0]]["signal"], j[1]), jobs)))
        for (k, p), ok in good.items():
            v = runs[k]
            if k not in self.start:
                self.start[k] = (first, presentations)
                signals.append(torch.from_numpy(v["signal"]))
                first, presentations = first + v["signal"].shape[1], presentations + len(v["onset"])
            t = ticks(v["parts"], ok, p)
            e = np.searchsorted(v["onset"], t.end - lo, "right") - 1
            age = np.where(e >= 0, t.end - v["onset"][e], 10**6)
            follows = np.append(v["onset"], 10**9)[e + 1]  # the image after the labelled one
            known = (e >= 0) & v["own"][e]
            table.append({"person": np.full(len(t), self.people.index(k[0])), "run": np.full(len(t), k[1]), "phase": np.full(len(t), p), "end": t.end, "prior": t.prior, "age": age, "fresh": t.fresh, "past": t.end - follows,
                          "active": known & (age <= hi), "presentation": np.where(known, self.start[k][1] + e, -1), "image": np.array([row[v["image"][j]] if own else -1 for j, own in zip(e, known)], dtype=int),
                          "at": self.start[k][0] + (t.end - WINDOW) // 5, "role": np.full(len(t), ("fit", "calibration", "inner").index(v["role"]))})
        self.table = {k: np.concatenate([t[k] for t in table]) for k in table[0]}
        self.signal = torch.cat(signals, 1).to(self.dev)
        if (self.role[self.table["image"][(self.table["image"] >= 0) & (self.table["role"] == 0)]] != "fit").any():
            raise ValueError("an image of another role is in a fit run")

    def windows(self, rows: np.ndarray) -> torch.Tensor:
        at = torch.as_tensor(self.table["at"][rows], device=self.dev)
        return self.signal[:, at[:, None] + torch.arange(WINDOW // 5, device=self.dev)].transpose(0, 1).float()

    def rows(self, role: str, people: Sequence[int], active: bool = True) -> np.ndarray:
        t = self.table
        return np.flatnonzero((t["role"] == ("fit", "calibration", "inner").index(role)) & np.isin(t["person"], people) & (t["active"] | (not active)))


class Direct:
    """A finished direct model outside the training code of phase B. Predictions are native and have the fit mean of THINGS removed."""

    def __init__(self, lab: s85.Lab, saved: Mapping[str, Any], tied: bool, people: int) -> None:
        run, w = lab.run, saved["student"]
        count = sum(k.startswith("norms.") and k.endswith(".weight") for k in w)
        self.student = Student(lab.c, lab.s0, count, (1.0, 1.0), len(w["semantics.4.bias"]), len(w["appearance.4.bias"]), tied).to(run.dev)
        self.student.load_state_dict(w)
        self.ubm, self.affine = copy.deepcopy(run.frozen), copy.deepcopy(run.stack.affine)
        set_ubm_lora_trainable(self.ubm, True)
        known = len(self.affine.delta_gamma)
        more = sum(k.startswith("delta_gamma.") for k in saved["affine"]) - known  # participants that a checkpoint of this phase already has
        self.extend(more)
        self.affine.load_state_dict(saved["affine"])
        self.first, self.lab, self.dev = known, lab, run.dev  # affine row of the first NOD participant
        self.extend(people - more)
        self.lora = {n: p for n, p in self.ubm.backbone.named_parameters() if "lora_" in n}
        with torch.no_grad():
            for n, p in self.lora.items():
                p.copy_(saved["lora"][n])
        for p in self.affine.parameters():
            p.requires_grad_(False)
        m = run.model
        self.scale, self.shift = m.dino_scale[0], m.dino_mean[0] - lab.global_mean
        self.grid_center = pooled(lab.stats["center"][None], 4)[0]
        self.train(False)

    def extend(self, people: int) -> None:
        for v in (self.affine.delta_gamma, self.affine.beta_params):
            for _ in range(people):
                v.append(torch.nn.Parameter(torch.zeros_like(v[0]), requires_grad=False))
        self.affine.n_subjects = len(self.affine.delta_gamma)

    def train(self, on: bool) -> None:
        """Dropout only where something is trained. Frozen modules stay in evaluation mode, also those of the encoder around LoRA."""
        m = self.student.eval()
        for part in (m.attention, m.projection, m.ridge, m.norms, m.down, m.up_global, m.up_spatial):
            part.train(on and any(p.requires_grad for p in part.parameters()))
        m.drop.train(on and m.down.weight.requires_grad)
        self.ubm.eval()
        for name, part in self.ubm.named_modules():
            if "lora_" in name:
                part.train(on and next(iter(self.lora.values())).requires_grad)

    def tokens(self, x: torch.Tensor, person: torch.Tensor) -> torch.Tensor:
        """After the affine of NOD participant `person`."""
        with torch.autocast(self.dev.type, dtype=torch.bfloat16):
            t = self.ubm.forward_tokens(x, self.lab.run.position[:1].expand(len(x), *self.lab.run.position.shape[1:]))
            return self.affine(t.unflatten(1, (63, -1)), person + self.first).flatten(1, 2).float()

    def read(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        o = self.student(tokens)
        return o["global"] * self.scale + self.shift, o["grid"] - self.grid_center

    def weights(self) -> dict[str, dict[str, torch.Tensor]]:
        return {k: {n: v.detach().cpu().clone() for n, v in d.items()} for k, d in (("student", self.student.state_dict()), ("lora", self.lora), ("affine", self.affine.state_dict()))}


@torch.no_grad()
def match(model: Direct, s: Sustained, people: Sequence[int]) -> dict[str, Any]:
    """Affine rows from fit EEG alone: spread and mean of every token feature as in the THINGS reference."""
    ref, out = s.lab.run.model, {}
    for i in people:
        rows = np.random.default_rng([s80.SEED, i]).permutation(s.rows("fit", [i], active=False))[:4096]
        x = torch.cat([model.tokens(s.windows(r), torch.full((len(r),), i, device=s.dev)) for r in np.array_split(rows, 16)])
        gain = ref.ubm_scale / (x - x.mean(0)).square().mean((0, 1)).sqrt()
        gamma = gain.clamp(*s.inv.cfg["C"]["affine_gain"])
        model.affine.set_subject_affine(model.first + i, gamma=gamma, beta=ref.ubm_mean.mean(0) - gamma * x.mean((0, 1)))
        out[s.people[i]] = {"gain, quantiles 5 50 95": gamma.flatten().quantile(torch.tensor([0.05, 0.5, 0.95], device=s.dev)).tolist(), "clipped": float((gain != gamma).float().mean())}
    return out


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict(model: Direct, s: Sustained, rows: np.ndarray, silent: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    model.train(False)
    out = []
    for part in s85._slices(len(rows), 512):
        x = s.windows(rows[part])
        out.append(model.read(model.tokens(torch.zeros_like(x) if silent else x, torch.as_tensor(s.table["person"][rows[part]], device=s.dev))))
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def scored(s: Sustained, glob: torch.Tensor, grid: torch.Tensor, image: np.ndarray) -> dict[str, torch.Tensor]:
    """One value per prediction against the inner images of both participants."""
    at = torch.searchsorted(s.shown, torch.as_tensor(image, device=s.dev))
    if not torch.equal(s.shown[at.clamp(max=len(s.shown) - 1)], torch.as_tensor(image, device=s.dev)):
        raise KeyError("a scored image is not in the gallery")
    r = retrieval_scores(glob, s.bank["glob"][s.shown], at)
    want, native = s.bank["grid"][s.shown[at]].flatten(1), grid + s.center["grid"]  # in the native space of NOD
    seen = torch.cat([pooled(expanded(native[k]), 4) for k in s85._slices(len(native), 512)]) - s.center["grid"]  # as the renderer sees it, like all earlier scores
    return {k: r[k].double() for k in ("pairwise", "top10", "cosine")} | {"4x4": F.cosine_similarity(seen.flatten(1), want).double(), "4x4 direct": F.cosine_similarity(grid.flatten(1), want).double(), "at": at}


def per_image(s: Sustained, v: torch.Tensor, at: torch.Tensor, presentation: np.ndarray) -> torch.Tensor:
    return by_image(v, at, len(s.shown), torch.as_tensor(presentation, device=s.dev))


def bins(s: Sustained, rows: np.ndarray) -> dict[str, np.ndarray]:
    age = s.table["age"][rows]
    edge = s.cfg["late_ms"][0]
    return {"early": np.flatnonzero(age < edge), "late": np.flatnonzero(age >= edge)}


def check(model: Direct, s: Sustained, rows: np.ndarray) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    v = scored(s, *predict(model, s, rows), s.table["image"][rows])
    values = {f"{k}, {b}": per_image(s, v[k][at], v["at"][at], s.table["presentation"][rows[at]]) for b, at in bins(s, rows).items() for k in MEASURES}
    mean = {k: float(x.nanmean()) for k, x in values.items()}
    return mean | {"global": (mean["pairwise, early"] + mean["pairwise, late"]) / 2, "spatial": (mean["4x4, early"] + mean["4x4, late"]) / 2}, values


@torch.no_grad()
def curves(model: Direct, s: Sustained, people: Sequence[int]) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Scores by age, both nulls, and the paired panel of one early and one late update of the same presentation and clock."""
    every, t, cfg = s.rows("inner", people, active=False), s.table, s.cfg
    every = every[t["image"][every] >= 0]
    g, f = predict(model, s, every)
    past = t["past"][every]
    gone = np.flatnonzero(past >= 0)  # the next image is on the screen: what is left of the old one is carryover, not decoding
    if t["active"][every[gone]].any():
        raise ValueError("an active update lies after the next onset")
    old = scored(s, g[torch.as_tensor(gone, device=s.dev)], f[torch.as_tensor(gone, device=s.dev)], t["image"][every[gone]])
    carry = {f"{a}": bootstrap(per_image(s, old["pairwise"][at], old["at"][at], t["presentation"][every[gone[at]]])) for a in range(0, cfg["active_ms"][0], 75) if len(at := np.flatnonzero((past[gone] >= a) & (past[gone] < a + 75)))}
    on = np.flatnonzero(past < 0)
    every, g, f = every[on], g[torch.as_tensor(on, device=s.dev)], f[torch.as_tensor(on, device=s.dev)]
    v, age, image, shown = scored(s, g, f, t["image"][every]), t["age"][every], t["image"][every], t["presentation"][every]
    one = lambda x, at: per_image(s, x[at], v["at"][at], shown[at])  # noqa: E731
    by_age = {f"{a}": bootstrap(one(v["pairwise"], np.flatnonzero((age >= a) & (age < a + 50)))) for a in range(cfg["active_ms"][0], int(age.max()) + 1, 50)}
    active = np.flatnonzero(t["active"][every])
    parts = {b: active[at] for b, at in bins(s, every[active]).items()}
    values = {f"{k}, {b}": one(v[k], at) for b, at in parts.items() for k in MEASURES}
    first = np.unique(shown[parts["early"]] * 100 + t["phase"][every[parts["early"]]], return_index=True)[1]
    values["pairwise, first eligible"] = one(v["pairwise"], parts["early"][first])
    other = np.concatenate([np.roll(np.flatnonzero((t["person"][every] == i) & (t["run"][every] == r)), 397) for i in people for r in cfg["inner_runs"] if ((t["person"][every] == i) & (t["run"][every] == r)).any()])
    into = np.concatenate([np.flatnonzero((t["person"][every] == i) & (t["run"][every] == r)) for i in people for r in cfg["inner_runs"]])
    wrong = np.empty(len(every), int)
    wrong[into] = other  # 40 s of stream away: the EEG of other images of the same run
    null = {"shuffled EEG": scored(s, g[wrong], f[wrong], image), "removed EEG": scored(s, *predict(model, s, every, silent=True), image)}
    for name, q in null.items():
        values |= {f"pairwise, {b}, {name}": one(q["pairwise"], at) for b, at in parts.items()}

    pair, middle = [], {}
    for key in {(int(a), int(b), int(c)) for a, b, c in zip(t["person"][every], t["run"][every], t["phase"][every])}:
        at = np.flatnonzero((t["person"][every] == key[0]) & (t["run"][every] == key[1]) & (t["phase"][every] == key[2]))
        run = s.inv.nod_runs[s.people[key[0]], key[1]]
        near = [nearest_tick(run["onset"][run["own"]], t["end"][every[at]], a, cfg["pair_tolerance_ms"]) for a in (*cfg["pair_ms"], 710)]
        ok = (near[0] >= 0) & (near[1] >= 0)
        pair.append(np.stack([at[near[0][ok]], at[near[1][ok]]], 1))
        for j in at[near[2][near[2] >= 0]]:
            middle[int(j)] = None
    pair, middle_at = np.concatenate(pair), np.array(sorted(middle))
    if (image[pair[:, 0]] != image[pair[:, 1]]).any() or (shown[pair[:, 0]] != shown[pair[:, 1]]).any():
        raise ValueError("a pair mixes two presentations")
    e, late = pair[:, 0], pair[:, 1]
    both = scored(s, (g[e] + g[late]) / 2, (f[e] + f[late]) / 2, image[late])
    policy = {k: {"510 ms": v[k][e], "810 ms": v[k][late], "mean of both": both[k]} for k in MEASURES}
    values |= {f"{k}, pair, {n}": per_image(s, x, both["at"], shown[late]) for k, d in policy.items() for n, x in d.items()}
    values["pairwise, 710 ms"] = one(v["pairwise"], middle_at)
    size = {"pairs": len(pair), "presentations in pairs": len(np.unique(shown[late])), "pairs with three updates before 510 ms": float((t["prior"][every[e]] >= 3).mean())}
    diff = {"late minus early": ("810 ms", "510 ms"), "both minus the held 510 ms": ("mean of both", "510 ms"), "both minus 810 ms": ("mean of both", "810 ms")}
    report = {"by age, before the next onset": by_age, "previous image after the next onset": carry, "scores": {k: bootstrap(x) for k, x in values.items()}, "pair": size | {f"{k}, {n}": bootstrap(values[f"{k}, pair, {a}"] - values[f"{k}, pair, {b}"]) for k in MEASURES for n, (a, b) in diff.items()},
              "above shuffled": {b: bootstrap(values[f"pairwise, {b}"] - values[f"pairwise, {b}, shuffled EEG"]) for b in BINS}, "updates": len(every)}
    return report, values


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def single(s: Sustained, people: Sequence[int], epochs: int, seed: int, steps: Sequence[int] = ()) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """One window per presentation and pass, half of them early and half late, at any phase. `steps` are the optimizer steps of every epoch; without it an epoch is one pass."""
    rows, t, rng = s.rows("fit", people), s.table, np.random.default_rng([seed, 87])
    rows = rows[np.lexsort((rows, t["age"][rows] >= s.cfg["late_ms"][0], t["presentation"][rows]))]
    late = t["age"][rows] >= s.cfg["late_ms"][0]
    ids, first, n = np.unique(t["presentation"][rows], return_index=True, return_counts=True)
    early = np.add.reduceat(~late, first)
    image, person = t["image"][rows[first]], t["person"][rows[first]]
    each = -(-len(np.unique(image)) // BATCH)
    steps = list(steps) or [each] * epochs
    order, out, ends = identity_schedule(image, person, sum(steps), BATCH, seed), [], np.cumsum([0, *steps])
    for step in order:
        k = step[step >= 0]
        use_late = np.where(early[k] == 0, True, np.where(early[k] == n[k], False, rng.random(len(k)) < 0.5))
        lo, size = np.where(use_late, early[k], 0), np.where(use_late, n[k] - early[k], early[k])
        out.append((rows[first[k] + lo + (rng.random(len(k)) * size).astype(int)], np.ones(len(k))))
    return [out[a:b] for a, b in zip(ends, ends[1:])]


def streamed(s: Sustained, people: Sequence[int], epochs: int, seed: int) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """The updates that a recurrent model gets: whole recordings at one phase per pass, 8 lanes of 16 updates. Updates without a target are left out here."""
    rows, t, cfg, rng, out = s.rows("fit", people, active=False), s.table, s.inv.cfg["train"], np.random.default_rng([seed, 88]), []
    runs = sorted({(int(a), int(b)) for a, b in zip(t["person"][rows], t["run"][rows])})
    phases = {k: rng.permutation(s.inv.cfg["stream"]["train_phases_ms"]) for k in runs}
    place = {k: rows[(t["person"][rows] == k[0]) & (t["run"][rows] == k[1])] for k in runs}
    for e in range(epochs):
        now = [v[t["phase"][v] == phases[k][e % len(phases[k])]] for k, v in place.items()]
        weight = np.zeros(len(t["end"]))
        used = np.concatenate(now)
        weight[used] = presentation_weights(np.where(t["active"][used], t["presentation"][used], -1))
        steps = [c[c >= 0] for c in lanes(now, cfg["lanes"], cfg["ticks"], rng)]
        out.append([(c[weight[c] > 0], weight[c[weight[c] > 0]]) for c in steps if (weight[c] > 0).any()])
    return out


def equal(s: Sustained, people: Sequence[int], epochs: int, seed: int) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Single windows with as many optimizer steps in every epoch as the stream has: separates the sampler from the length of the training."""
    return single(s, people, epochs, seed, [len(e) for e in streamed(s, people, epochs, seed)])


SAMPLERS = {"single": single, "single, equal steps": equal, "stream": streamed}


def adapt(model: Direct, s: Sustained, people: Sequence[int], sampler: str, seed: int) -> dict[str, Any]:
    """At most 16 passes. The best epoch by the mean identification of both bins that keeps the early score; epoch 0 can win."""
    cfg, inner = s.inv.cfg, s.rows("inner", people)
    epochs = max(b for _, b in cfg["C"]["epochs"].values())
    groups = {k: v for k, v in model.student.groups().items() if k.split()[0] not in ("semantics", "appearance", "l06")} | {"lora": list(model.lora.values())}
    rates = {name: cfg["peak_lr"][k]["B1C"] for k, name in PEAKS.items()}
    schedule = GroupSchedule(groups, rates | {"attention": rates["projection"]})
    torch.manual_seed(1000 * seed + 7)
    plan = SAMPLERS[sampler](s, people, epochs, seed)
    base, _ = check(model, s, inner)
    checks, best, t0 = [base | {"epoch": 0, "acceptable": True}], model.weights(), time.time()
    for e, steps in enumerate(plan, 1):
        if e in UNLOCK:
            stop = min([k for k in UNLOCK if k > e], default=epochs + 1)
            schedule.unlock([k for k in UNLOCK[e] if k in schedule.state], sum(map(len, plan[e - 1 : stop - 1])))
        if not any(schedule.on(k) for k in schedule.state):
            continue  # a later pass may unlock another group
        model.train(True)
        total: dict[str, float] = {}
        expected = sum(float(w.sum()) for _, w in steps) / len(steps)  # presentations per optimizer step
        for k, (rows, weight) in enumerate(steps):
            at = torch.as_tensor(s.table["image"][rows], device=s.dev)
            glob, grid = model.read(model.tokens(s.windows(rows), torch.as_tensor(s.table["person"][rows], device=s.dev)))
            terms = task_loss(glob, grid, at, gallery(at, s.pool, BATCH, (seed, e, k)), s.bank, s.energy, torch.as_tensor(weight, device=s.dev), expected)
            loss = sum(terms.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"epoch {e}, step {k}: {terms}")
            loss.backward()
            schedule.step()
            for n, v in terms.items():
                total[n] = total.get(n, 0.0) + float(v.detach()) / len(steps)
        now, _ = check(model, s, inner)
        now |= {"epoch": e, "J": (now["global"] - base["global"]) / 0.02 + (now["spatial"] - base["spatial"]) / 0.005,
                "acceptable": now["pairwise, early"] >= base["pairwise, early"] - cfg["C"]["max_early_loss"] and now["spatial"] >= base["spatial"] - cfg["B"]["J"]["aligned_spatial_loss"]}
        now |= {"events": schedule.observe(now), "loss": total, "updates": len(steps), "presentations per step": expected, "images per step": float(np.mean([len(np.unique(s.table["image"][r])) for r, _ in steps]))}
        rank = lambda c: (round(c["global"], 4), round(c["spatial"], 5), -c["epoch"])  # noqa: E731
        if now["acceptable"] and rank(now) > max(rank(c) for c in checks if c["acceptable"]):
            best = model.weights()
        checks.append(now)
        _log(f"NOD {sampler} {[s.people[i] for i in people]} seed {seed}, epoch {e}: early {100 * now['pairwise, early']:.2f}, late {100 * now['pairwise, late']:.2f}, 4x4 {now['spatial']:.4f} {now['events'] or ''}, {time.time() - t0:.0f} s")
    used = max((c for c in checks if c["acceptable"]), key=rank)
    return {"best": best, "checks": checks, "used": used, "schedule": schedule.state, "seconds": time.time() - t0}


def parent(lab: s85.Lab, out: Path) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    """T of phase B. The file is the one that the report of B names."""
    r = json.loads((out / "direct.json").read_text())["T"]
    path = (evidence.HOME / "joint" if r["family"] == "E86" else out / "direct") / f"{r['checkpoint']}.pt"
    return torch.load(path, weights_only=True, map_location="cpu")["best"], r["family"] == "B2t", r | {"sha256": sha256_file(path)}


def file(label: str, sampler: str, seed: int) -> str:
    return f"N_{label}_{sampler.replace(',', '').replace(' ', '_')}_s{seed}"


def recipe(s: Sustained, origin: Mapping[str, Any], people: Sequence[int], sampler: str, seed: int) -> str:
    """Everything that decides the result of a training. A checkpoint with another digest is not used."""
    return digest({"parent": origin["sha256"], "configuration": digest(s.inv.cfg), "split": digest(sorted(s.inv.nod_role.items())), "updates": digest([digest(s.table[k].astype(int).tolist()) for k in sorted(s.table)]),
                   "targets": sha256_file(s.dir / "targets.pt"), "code": [sha256_file(Path(f)) for f in (__file__, task.__file__, schedules.__file__)], "people": list(people), "sampler": sampler, "seed": seed})


def sustained(lab: s85.Lab, inv: data.Inventory, out: Path) -> dict[str, Any]:
    """T unchanged on NOD, then a copy trained with sub-01, then another copy with both. The last one becomes N."""
    s = Sustained(lab, inv, out)
    saved, tied, origin = parent(lab, out)
    count, values, arms = len(s.people), {}, {}

    def fresh(people: Sequence[int]) -> tuple[Direct, dict[str, Any]]:
        m = Direct(lab, saved, tied, count)
        return m, match(m, s, people)

    zero, affine = fresh(range(count))
    arms["T, zero-shot"], values["T, zero-shot"] = curves(zero, s, range(count))
    alone = {p: curves(zero, s, [i])[0] for i, p in enumerate(s.people)}
    del zero
    _log(f"T on NOD: {({k: round(v['mean'], 4) for k, v in arms['T, zero-shot']['scores'].items() if 'pairwise' in k})}")
    for label, people, seeds in ((s.people[0], [0], inv.cfg["seeds"][:1]), ("both", [*range(count)], inv.cfg["seeds"])):
        for sampler in SAMPLERS:
            for seed in seeds:
                name = file(label, sampler, seed)
                path, key = s.dir / f"{name}.pt", recipe(s, origin, people, sampler, seed)
                if path.is_file():
                    r = torch.load(path, weights_only=True)
                    if r["recipe"] != key:
                        raise ValueError(f"{path} belongs to another parent, split, configuration or recipe")
                else:
                    model, _ = fresh(people)
                    r = adapt(model, s, people, sampler, seed) | {"parent": origin["sha256"], "recipe": key}
                    del model
                    torch.save(r, path.with_suffix(".partial"))
                    path.with_suffix(".partial").replace(path)
                model = Direct(lab, r["best"], tied, count)
                report, values[name] = curves(model, s, people)
                arms[name] = report | {"used": r["used"], "optimizer steps": sum(c.get("updates", 0) for c in r["checks"]), "checks": r["checks"], "seconds": r["seconds"], "sha256": sha256_file(path)} | ({"people": {s.people[i]: curves(model, s, [i])[0]["scores"] for i in people}} if len(people) > 1 else {})
                write_json(out / "sustained.partial.json", s710._json_safe(arms))
                del model
                torch.cuda.empty_cache()
    seeds = inv.cfg["seeds"]
    for sampler in SAMPLERS:
        names = [file("both", sampler, x) for x in seeds]
        values[f"both, {sampler}, mean of seeds"] = {k: torch.stack([values[n][k] for n in names]).mean(0) for k in values[names[0]]}
    at = lambda sampler, b: float(values[f"both, {sampler}, mean of seeds"][f"pairwise, {b}"].nanmean())  # noqa: E731
    usable = [k for k in SAMPLERS if at(k, "early") >= max(at(q, "early") for q in SAMPLERS) - inv.cfg["C"]["max_early_loss"]]
    chosen = max(usable, key=lambda k: at(k, "late"))
    pairs = [(f"both, {k}, mean of seeds", "T, zero-shot") for k in SAMPLERS] + [(f"both, {a}, mean of seeds", f"both, {b}, mean of seeds") for a, b in (("stream", "single"), ("stream", "single, equal steps"), ("single, equal steps", "single"))]
    report = {"schema": "stage8_7_sustained_v1", "zero_sealed_access": True, "outer_runs_read": False, "T": origin, "targets against the stored ones": s.agreement, "affine": affine,
              "images": {k: int((s.role == k).sum()) for k in ("fit", "inner", "calibration")}, "gallery": digest([s.names[k] for k in s.shown.tolist()]), "T by participant": {k: v["scores"] for k, v in alone.items()}, "arms": arms, "mean of seeds": s85.compare(values, pairs),
              "not measured": ["residual correlation between lags after removing the image mean: no NOD image is shown twice"],
              "N": {"sampler": chosen, "checkpoint": file("both", chosen, inv.cfg["deploy_seed"])}, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(out / "sustained.json", s710._json_safe(report))
    n = arms[report["N"]["checkpoint"]]
    _log(f"N is {report['N']}; pair {({k: round(100 * v['mean'], 2) for k, v in n['pair'].items() if k.startswith('pairwise')})}")
    return report
