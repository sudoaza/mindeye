"""Stage 8.8, phases A to D: target bank, what the targets contain, what EEG predicts of them, and how many dimensions that needs.

Fixed before any result: the common reference is the original image at 256 pixels. A prediction of another resolution is scored against it
through a linear map between the two target spaces, fitted on fit images alone ("R256"), and also without that map ("R256, unmapped").
"""

from __future__ import annotations

import copy
import json
import time
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads the command line before the other runners are imported
import run_stage7_10 as s710
import stage8_7_data as data
import stage8_7_diffusion as diffusion
import stage8_7_history as simple
import stage8_7_recurrent as streams_
import stage8_7_sustained as sustained
import stage8_8_checks as checks
import stage8_8_strength as strength
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import mindseye.stage8_7_flow as flow
from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage7_10_annotations import concept_id_from_folder, read_annotation_csv
from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_7_eval import holm
from mindseye.stage8_7_loop import restore
from mindseye.stage8_7_model import Loop, Space
from mindseye.stage8_8_geometry import Basis, between, by_predictability, linear_map, mapped, predictability, similarities, spectrum
from mindseye.stage8_8_probes import appearance, binary_scores, coded, decoded, ridge, value_scores
from mindseye.stage8_8_targets import Targets, halved, reduced, write_bank
from mindseye.stage8_spatial import bootstrap, by_image, expanded, pooled
from mindseye.stage8_validity import retrieval_scores

LAST_ANIMAL = 2655020  # WordNet offsets of the 1,000 ImageNet classes: the first 398 are animals, up to the puffer
OLD_U = {"tokens after deterministic U": ("F-U_control", False), "tokens after diffusion U": ("F-U", True)}
_log = data._log


class Set:
    """One data set: its stream, its images in the order of the stream table, and their labels."""

    def __init__(self, s: streams_.Stream, names: Sequence[str], paths: Mapping[str, str]) -> None:
        self.s, self.d, self.names, self.paths, self.dev = s, s.d, list(names), paths, s.dev
        self.is_fit = np.zeros(len(names), bool)
        self.is_fit[s.d.pool.cpu().numpy()] = True
        self.fit, self.shown = s.d.pool, s.d.shown
        self.banks: dict[int, Targets] = {}

    def images(self, names: Sequence[str]) -> torch.Tensor:
        return s710.s71.load_gt_rgb_256(self.paths, names)

    def at(self, rows: np.ndarray) -> torch.Tensor:
        """Place in the gallery of the inner images."""
        image = torch.as_tensor(self.s.table["image"][rows], device=self.dev)
        out = torch.searchsorted(self.shown, image).clamp(max=len(self.shown) - 1)
        if not torch.equal(self.shown[out], image):
            raise KeyError("a scored image is not in the gallery")
        return out

    def groups(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        g = self.d.groups(rows)
        if self.s.name == "THINGS":
            off = np.abs(self.s.table["age"][rows] - self.d.inv.cfg["things"]["stream_age_ms"])
            g = {"nearest": g["nearest"], "aligned": g["aligned"], "off-center": np.flatnonzero(off >= 15)}
        else:  # the explicit panels of the plan, 510, 710 and 810 ms within the pair tolerance
            nod = self.d.inv.cfg["nod"]
            given = self.d.inv.cfg.get("given", {}).get("nod", {})
            panels = sorted(set(given.get("primary_endpoints_ms", nod.get("pair_ms", [510, 810]))) | {given.get("secondary_endpoint_ms", 710)})
            g |= {f"panel {m} ms": np.flatnonzero(np.abs(self.s.table["age"][rows] - m) <= nod["pair_tolerance_ms"]) for m in panels}
        return g


class Work:
    def __init__(self, lab: s85.Lab, inv: data.Inventory, args: Any, cfg: Mapping[str, Any], home: Path, out: Path, smoke: bool, chosen: Sequence[str]) -> None:
        self.lab, self.inv, self.args, self.cfg, self.home, self.out, self.smoke, self.dev = lab, inv, args, cfg, home, out, smoke, lab.run.dev
        self.parent, self.chosen = args.out_dir, tuple(chosen)
        self.lab.run.position_mean = lab.run.position_mean.float()

    def run(self, phase: str) -> None:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        report = {"A": self.targets, "B": self.contents, "C": self.predicted, "D": self.pictures, "checks": lambda: checks.run(self, _log), "strength": lambda: strength.run(self, _log)}[phase]()
        report |= {"schema": f"stage8_8_{phase}_v1", "zero_sealed_access": True, "outer_runs_read": False, "smoke": self.smoke, "configuration": digest(self.cfg), "seconds": time.time() - t0,
                   "peak GPU memory, GB": torch.cuda.max_memory_allocated() / 1e9, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_json(self.out / f"{phase}.json", s710._json_safe(report))
        _log(f"8.8 {phase}: finished after {report['seconds']:.0f} s, {report['peak GPU memory, GB']:.1f} GB")

    @cached_property
    def sets(self) -> dict[str, Set]:
        streams, self.origin, self.parents = streams_.prepared(self.lab, self.inv, self.parent, self.args, self.cfg["seed"], self.smoke)
        ids = np.concatenate([np.unique(self.inv.rows["fit"]["image"]), self.lab.selection_bank.ids.cpu().numpy()])
        self.things_ids = ids
        names = [f"stim-train{i + 1:05d}" for i in ids]
        nod = streams["NOD"].d.s.names
        return {"THINGS": Set(streams["THINGS"], names, self.lab.run.paths), "NOD": Set(streams["NOD"], nod, {i: str(sustained.nod.NOD_ROOT / "stimuli/ImageNet" / f"{i}.JPEG") for i in nod})}

    def encoder(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.lab.run.image.rae._encode_rgb(rgb).float().flatten(2).transpose(1, 2)

    # -- A --------------------------------------------------------------------

    def bank(self, name: str, r: int) -> Targets:
        s = self.sets[name]
        if r not in s.banks:
            root = write_bank(self.home / "bank" / name, s.names, s.is_fit, s.images, self.encoder, self.dev, {"encoder": "RecoveryRAE base", "set": name}, log=lambda m: _log(f"{name}, {m}"))
            s.banks[r] = Targets(root, len(s.names), r, self.dev)
        return s.banks[r]

    def targets(self) -> dict[str, Any]:
        out: dict[str, Any] = {"sets": {}}
        old_mean = self.lab.run.position_mean
        for name, s in self.sets.items():
            b = self.bank(name, 256)
            stored = s.d.targets["glob"] + self.lab.global_mean if name == "THINGS" else s.d.s.native["glob"].to(self.dev)
            mine = b.glob + (b.mean.mean(0) - old_mean.mean(0)).float()
            same = {"global, smallest cosine": float(F.cosine_similarity(mine, stored).min()), "global, largest difference": float((mine - stored).abs().max()),
                    "position means, cosine": float(F.cosine_similarity(b.mean.flatten().float(), old_mean.flatten(), dim=0)), "position means, RMS of the difference": float((b.mean - old_mean).square().mean().sqrt())}
            if same["global, smallest cosine"] < 0.999:  # the bound of Stage 8.5; the cause of the small difference is open, see docs/STAGE8_8.md
                raise ValueError(f"{name}: the targets at 256 pixels are not those of Stage 8.7: {same}")
            out["sets"][name] = {"images": len(s.names), "fit images": int(s.is_fit.sum()), "gallery": len(s.shown), "256 pixels against the stored targets": same}
            _log(f"8.8 A {name}: {out['sets'][name]}")
        return out

    # -- B --------------------------------------------------------------------

    @cached_property
    def labels(self) -> dict[str, dict[str, Any]]:
        """Attributes for evaluation alone: `category` and `binary` with -1, 1 and 0 for unknown, `values` from the pixels."""
        folder = s710.ASSETS / "stage7_10"
        frozen = json.loads((folder / "annotation_freeze.json").read_text())
        concept = {r["concept_id"]: r for r in read_annotation_csv(folder / "things_concept_annotations.csv", frozen["things_concept_annotations.csv"])}
        out = {}
        for name, s in self.sets.items():
            if name == "THINGS":
                rows = [concept[concept_id_from_folder(Path(s.paths[n]).parent.name)] for n in s.names]
                kinds = [str(r["supercategory"] or "") for r in rows]
                sign = lambda v: 0 if v in ("", None) else 1 if int(v) else -1  # noqa: E731
                binary = {k: [sign(r[k]) for r in rows] for k in ("animate", "animal", "human_body", "plant", "food", "vehicle", "tool", "manufactured")}
            else:
                kinds = [n.split("_")[0] for n in s.names]
                binary = {"animal": [1 if int(k[1:]) <= LAST_ANIMAL else -1 for k in kinds]}
            known = sorted(set(kinds) - {""})
            path = self.home / f"appearance_{name}_{digest(s.names)[:12]}.pt"
            if not path.is_file():
                parts = [appearance(s.images(s.names[k]).to(self.dev)) for k in s85._slices(len(s.names), 128)]
                torch.save({k: torch.cat([p[k] for p in parts]).cpu() for k in parts[0]}, path)
            out[name] = {"category": torch.tensor([known.index(k) if k else -1 for k in kinds], device=self.dev), "binary": {k: torch.tensor(v, device=self.dev) for k, v in binary.items()},
                         "values": {k: v.to(self.dev) for k, v in torch.load(path, weights_only=True).items()}}
        return out

    def attributes(self, name: str, r: int, x: torch.Tensor | None = None, image: torch.Tensor | None = None) -> dict[str, Any]:
        """Linear readouts fitted on the targets of fit images, applied to the targets of inner images or to one prediction `x` for every image of `image`."""
        s, b, out = self.sets[name], self.bank(name, r), {}
        image = s.shown if image is None else image
        x = b.glob[image] if x is None else x
        for kind in ("binary", "values"):
            for k, y in self.labels[name][kind].items():
                y = y.float()
                fit, seen = (s.fit[y[s.fit] != 0], y[image] != 0) if kind == "binary" else (s.fit, torch.ones(len(image), dtype=torch.bool, device=self.dev))
                scale = y[fit].std().clamp(min=1e-6)
                m = linear_map(b.glob[fit], y[fit][:, None] / scale, 0.1)
                got, own = mapped(x[seen], m)[:, 0], mapped(b.glob[fit], m)[:, 0]
                if kind == "binary":
                    out[k] = binary_scores(got, y[image][seen], float((own[y[fit] > 0].mean() + own[y[fit] < 0].mean()) / 2))
                else:
                    out[k] = value_scores(got * scale, y[image][seen])
        return out

    def contents(self) -> dict[str, Any]:
        out: dict[str, Any] = {"sets": {}}
        for name, s in self.sets.items():
            full, res = self.bank(name, 256), {}
            for r in self.cfg["resolutions"]:
                b = self.bank(name, r)
                g, basis = b.glob, Basis.fit(b.glob[s.fit])
                m = linear_map(g[s.fit], full.glob[s.fit])
                res[str(r)] = {"variance": b.variance, "norm of the global": float(g[s.fit].norm(dim=1).mean()), "norm of the 4x4 field": float(b.grid[s.fit].flatten(1).norm(dim=1).mean()), "global": spectrum(basis.variance),
                               "4x4": spectrum(Basis.fit(coded("4x4", b.grid[s.fit]).unflatten(1, (15, -1)).flatten(0, 1)).variance), "similarity": similarities(g[s.shown], self.labels[name]["category"][s.shown]),
                               "against 256 pixels": {"unmapped": between(g[s.shown], full.glob[s.shown]), "mapped": between(mapped(g[s.shown], m), full.glob[s.shown]),
                                                      "4x4 cosine": float(F.cosine_similarity(b.grid[s.shown].flatten(1), full.grid[s.shown].flatten(1)).mean())}, "attributes": self.attributes(name, r)}
                _log(f"8.8 B {name}, {r} pixels: variance {b.variance['global']:.0f}, rank {res[str(r)]['global']['effective rank']:.0f}, against 256 pixels top-1 {100 * res[str(r)]['against 256 pixels']['mapped']['top1']:.1f}")
            out["sets"][name] = res
        out["not measured"] = ["human face, indoor, outdoor and object size: no labels or masks in these data", "tool and manufactured are added because they are labelled"]
        return out | {"ceiling": self.ceiling()}

    def ceiling(self, dims: Mapping[int, Sequence[int]] | None = None) -> dict[str, Any]:
        """The frozen renderer with exact targets of reduced images, on identities of the older validation. Without `dims` all spatial forms; with it the global in fewer dimensions."""
        lab, s, mean = self.lab, self.sets["THINGS"], self.lab.run.position_mean
        rows = s85.one_per_image(lab.splits["validation"], self.cfg["panel"] if not self.smoke else 32)
        end, bank, spatial_gain = rows["onset"] + s85.CENTRE, lab.selection_bank, lab.parent["gains"]["spatial"]
        at, names = bank.at(rows["image"]), [f"stim-train{i + 1:05d}" for i in rows["image"]]
        coarse = torch.cat([lab.context(lab.tokens(s85._take(rows, k), s85.CENTRE))["coarse"] for k in s85._slices(len(names), 128)])
        rgb, keep, res, pictures = s.images(names), np.arange(len(names)) < 8, {}, {}
        for r in self.cfg["resolutions"] if dims is None else dims:
            g, f = (torch.cat(v) for v in zip(*(decompose_dino_patches(self.encoder(reduced(rgb[k].to(self.dev), r)), mean) for k in s85._slices(len(names), 64))))
            grid = pooled(f, 4)
            if dims is None:
                inputs = {"exact patches": (g, f, 1.0, 1.0), "global and 4x4": (g, expanded(grid), 1.0, 1.0), "global and 2x2": (g, expanded(halved(grid)), 1.0, 1.0),
                          "global and 4x4 of the direct model": (g, coarse, 1.0, spatial_gain), "global alone": (g, torch.zeros_like(f), 1.0, 1.0)}
            else:
                b, shift = self.bank("THINGS", r), (self.bank("THINGS", r).mean.mean(0) - mean.mean(0)).float()
                basis = Basis.fit(b.glob[s.fit])
                inputs = {f"global in {k} dimensions{end_}": (basis.decode(basis.encode(g - shift, k)) + shift, field, 1.0, 1.0) for k in dims[r] for end_, field in ((" and 4x4", expanded(grid)), (" alone", torch.zeros_like(f)))}
            shown = s85.render_rows(lab, rows, end, inputs, bank, seeds=s85.RENDER_SEEDS[:1], keep=keep)
            pictures |= {(r, n): d["DiT and RAE"]["rgb"] for n, d in shown.items()}
            got = {n: s85.stage_values(d, at, len(bank.ids)) for n, d in s85.identified(lab, shown, at, bank).items()}
            res[str(r)] = {n: {k: bootstrap(v) for k, v in d.items() if "products" not in k and "modes" not in k} for n, d in got.items()}
            _log(f"8.8 ceiling {r} pixels: " + "; ".join(f"{n} {100 * d['DiT and RAE: ConvNeXt pairwise']['mean']:.1f}" for n, d in res[str(r)].items()))
        if dims is None:
            self.sheet(self.out / "ceiling.png", [(rgb[:8] * 255).round().to(torch.uint8)] + [pictures[r, n] for r in self.cfg["resolutions"] for n in ("exact patches", "global alone")])
        return {"images": len(names), "gallery": len(bank.ids), "resolutions": res}

    @staticmethod
    def sheet(path: Path, rows: Sequence[torch.Tensor]) -> None:
        whole = torch.cat([torch.cat(list(v), 2) for v in rows], 1).permute(1, 2, 0)
        Image.fromarray(whole.cpu().numpy()).resize((whole.shape[1] // 2, whole.shape[0] // 2)).save(path)

    # -- C --------------------------------------------------------------------

    @cached_property
    def readers(self) -> dict[str, Any]:
        """The pretrained encoder without LoRA, and the finished corrections of Stage 8.7 F."""
        plain = copy.deepcopy(self.lab.run.frozen).eval()
        for n, p in plain.backbone.named_parameters():
            if "lora_B" in n:
                p.data.zero_()
        self.used: dict[str, Any] = {}
        loops, home = {}, self.parent / "recurrent" / diffusion.SCHEDULE["version"]
        for name, (file, noisy) in OLD_U.items():
            path = home / f"{file}_s{self.cfg['seed']}.pt"
            if not path.is_file():
                _log(f"8.8 C: {name} is left out, {path.name} does not exist")
                continue
            w = streams_.opened(path)["last"]  # the block of the primary comparison
            loop = Loop(Space({k: w[f"space.{k}"] for k in Space.NAMES}), self.inv.cfg["model"]).to(self.dev).eval()
            restore(loop, w)
            loops[name], self.used[name] = (loop, noisy), sha256_file(path)
        return {"plain": plain, "loops": loops}

    @torch.no_grad()
    def features(self, s: streams_.Stream, rows: np.ndarray) -> dict[str, torch.Tensor]:
        """All representations of the same windows, flat."""
        x, who, run = s.eeg(rows, None)[0], s.d.person(s.models[0], rows), self.lab.run
        with torch.autocast(self.dev.type, dtype=torch.bfloat16):
            plain = self.readers["plain"].forward_tokens(x, run.position[:1].expand(len(x), *run.position.shape[1:]))
        out = {"raw EEG": x, "pretrained tokens": plain.float()}

        def pools(t: torch.Tensor) -> torch.Tensor:
            h = [torch.as_tensor(np.flatnonzero(s.fold[rows] == k), device=self.dev) for k in np.unique(s.fold[rows])]
            return torch.cat([s.models[k].student.pooled(t[i]) for k, i in zip(np.unique(s.fold[rows]), h)])[torch.cat(h).argsort()]

        t = s.ask(rows, "tokens", x, who)[0]
        q = pools(t)
        out |= {"adapted tokens": t, "attentive pool, first query": q[:, 0], "attentive pool, mean query": q.mean(1), "attentive pool, all queries": q, "global of the direct model": s.ask(rows, "read", t)[0]}
        for name, (loop, noisy) in self.readers["loops"].items():
            o = diffusion.seen(loop, s, rows, None)
            u = diffusion.solve(loop, s, rows, o, "u", diffusion.drawn(s, rows, "u", flow.ROLLOUT, self.cfg["seed"], diffusion.DRAWS[0]) if noisy else None)["u"]
            t = loop.tokens(u, o["present"])
            out |= {name: t, name.replace("tokens", "attentive pool"): pools(t)}
        return {k: v.flatten(1) for k, v in out.items()}

    def components(self, s: streams_.Stream, fit: np.ndarray, inner: np.ndarray) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
        """Every representation in at most 3,072 principal components of fit windows: the same width for all."""
        c, some = self.cfg["features"], np.sort(np.random.default_rng([self.cfg["seed"], 88]).permutation(fit)[: self.cfg["features"]["basis_rows"]])
        parts = [{k: v.half().cpu() for k, v in self.features(s, some[k]).items()} for k in s85._slices(len(some), 256)]
        bases, info = {}, {}
        for k in list(parts[0]):
            x = torch.cat([p.pop(k) for p in parts]).to(self.dev).float()
            total = float(x.double().var(0, unbiased=False).sum())
            bases[k] = Basis.wide(x, c["components"]) if x.shape[1] > c["components"] else Basis.fit(x)
            info[k] = {"width": x.shape[1], "components": bases[k].directions.shape[1], "share of the variance": float(bases[k].variance.sum()) / total}
            del x
        out = []
        for rows in (fit, inner):
            got = [{k: bases[k].encode(v, len(bases[k].variance)).half().cpu() for k, v in self.features(s, rows[p]).items()} for p in s85._slices(len(rows), 256)]  # on the CPU: tens of thousands of windows by eleven sources do not fit the GPU together
            out.append({k: torch.cat([g[k] for g in got]) for k in bases})
        return out[0], out[1], info

    def scored(self, name: str, r: int, rows: np.ndarray, g: torch.Tensor, grid: torch.Tensor | None, m: Any) -> dict[str, torch.Tensor]:
        """One value per image and group."""
        s, own, full = self.sets[name], self.bank(name, r), self.bank(name, 256)
        at, image = s.at(rows), torch.as_tensor(s.s.table["image"][rows], device=self.dev)
        a, b, c = retrieval_scores(g, own.glob[s.shown], at), retrieval_scores(mapped(g, m), full.glob[s.shown], at), retrieval_scores(g, full.glob[s.shown], at)
        v = {"native pairwise": a["pairwise"], "native cosine": a["cosine"], "R256 pairwise": b["pairwise"], "R256 top10": b["top10"], "R256, unmapped pairwise": c["pairwise"], "R256, unmapped top10": c["top10"],
             "global error": (g - own.glob[image]).square().sum(1), "global size": own.glob[image].square().sum(1)}
        if grid is not None:
            y, z = own.grid[image], full.grid[image]
            mirrored = z.unflatten(1, (4, 4)).flip(2).flatten(1, 2)
            v |= {"4x4 cosine": F.cosine_similarity(grid.flatten(1), y.flatten(1)), "2x2 cosine": F.cosine_similarity(halved(grid).flatten(1), halved(y).flatten(1)), "R256 4x4 cosine": F.cosine_similarity(grid.flatten(1), z.flatten(1)),
                  "R256 layout, not mirrored": 0.5 * (1 + torch.sign((grid * z).sum((1, 2)) - (grid * mirrored).sum((1, 2)))), "4x4 error": (grid - y).square().sum((1, 2)), "4x4 size": y.square().sum((1, 2))}
        return {k: q[s.shown].cpu() for k, q in simple.reduced(s.d, {k: q.double() for k, q in v.items()}, rows, s.groups(rows)).items()}

    @cached_property
    def planned(self) -> tuple[Any, Any]:
        return diffusion.planned({n: s.s for n, s in self.sets.items()}, self.inv.cfg, self.cfg["seed"], 12 if self.smoke else 0)

    def predicted(self) -> dict[str, Any]:
        """One ridge per representation, resolution and form of the target, on the same windows. Also the scores in fewer dimensions, for phase D."""
        plan, cover = self.planned
        out: dict[str, Any] = {"windows": cover, "sets": {}}
        for name in self.chosen:
            s = self.sets[name]
            fit = np.concatenate([b[1] for block in plan[: self.cfg["features"]["blocks"]] for b in block if b[0] == name])
            inner = s.s.inner[s.s.table["scored"][s.s.inner]]
            x, z, info = self.components(s.s, fit, inner)
            _log(f"8.8 C {name}: {len(fit)} fit windows, {len(inner)} inner ones, {info}")
            image = s.s.table["image"][fit]
            ids = torch.as_tensor(np.unique(image), device=self.dev)
            maps = {r: linear_map(self.bank(name, r).glob[s.fit], self.bank(name, 256).glob[s.fit]) for r in self.cfg["resolutions"]}
            targets = {f"{r} {kind}": coded(kind, self.bank(name, r).parts(kind))[ids] for r in self.cfg["resolutions"] for kind in ("global", "4x4")}
            values: dict[str, dict[str, torch.Tensor]] = {}
            res: dict[str, Any] = {"fit windows": len(fit), "fit windows, different": len(np.unique(fit)), "fit images": len(ids), "inner windows": len(inner), "representations": info, "ridge": {}, "attributes": {}, "dimensions": {}}
            for source in x:
                small = source in self.cfg["decision_sources"]
                train, test = x[source].to(self.dev).float(), z[source].to(self.dev).float()
                probes, held, res["ridge"][source] = ridge(train, targets, image, keep=[f"{r} global" for r in self.cfg["resolutions"]] if small else (), count=self.cfg["features"]["folds"])
                given: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for r in self.cfg["resolutions"]:
                    g, f = probes[f"{r} global"](test), decoded("4x4", probes[f"{r} 4x4"](test))
                    given[r] = g, f
                    values[f"{source}, {r}"] = self.scored(name, r, inner, g, f, maps[r])
                    if small:
                        shown, one = torch.as_tensor(s.s.table["image"][inner], device=self.dev), []
                        for k in shown.unique():
                            one.append(g[shown == k].mean(0))
                        res["attributes"][f"{source}, {r}"] = self.attributes(name, r, torch.stack(one), shown.unique())
                        res["dimensions"][f"{source}, {r}"] = self.fewer(name, r, inner, g, held[f"{r} global"].to(self.dev), image, maps[r], values, source)
                if source == self.cfg["image_source"] and name == "THINGS":
                    torch.save({"rows": torch.as_tensor(inner), "given": {r: (g.half().cpu(), f.half().cpu()) for r, (g, f) in given.items()}, "gains": {r: [res["ridge"][source][f"{r} {k}"]["gain to the size of the target"] for k in ("global", "4x4")] for r in given}},
                               self.out / "predicted_things.pt")
                _log(f"8.8 C {name}, {source}: " + ", ".join(f"{r}: {100 * float(values[f'{source}, {r}'][f'R256 pairwise, {s.d.primary}'].nanmean()):.2f}" for r in given))
                del train, test, probes, given
                torch.cuda.empty_cache()
            torch.save(values, self.out / f"values_{name}.pt")
            out["sets"][name] = res | self.compared(values, s.d.primary)
        return out | {"corrections": self.used}

    def fewer(self, name: str, r: int, rows: np.ndarray, g: torch.Tensor, held: torch.Tensor, image: np.ndarray, m: Any, values: dict[str, dict[str, torch.Tensor]], source: str) -> dict[str, Any]:
        """The same prediction in its first components: by variance of the images, or by what left-out folds of the fit windows predict. A linear ridge with one strength gives the same as a new one for every size."""
        s, b = self.sets[name], self.bank(name, r)
        basis, who = Basis.fit(b.glob[s.fit]), s.s.table["person"][rows]
        full = basis.directions.shape[1]
        want = basis.encode(b.glob[torch.as_tensor(image, device=self.dev)], full)
        inside = predictability(basis.encode(held, full), want)
        truth = b.glob[torch.as_tensor(s.s.table["image"][rows], device=self.dev)]
        after = {int(p): predictability(basis.encode(g[torch.as_tensor(who == p, device=self.dev)], full), basis.encode(truth[torch.as_tensor(who == p, device=self.dev)], full))["R2"] for p in np.unique(who)}
        table = torch.stack(list(after.values()))
        at = s.at(rows)
        for order, bs in (("variance", basis), ("predictability", by_predictability(basis, inside["R2"]))):
            for k in self.cfg["dimensions"][:-1]:
                z = bs.encode(g, k)
                values[f"{source}, {r}, {k} by {order}"] = self.scored(name, r, rows, bs.decode(z), None, m)
                if order == "variance":
                    w = bs.whitening(k)
                    white = retrieval_scores(z * w, bs.encode(b.glob[s.shown], k) * w, at)
                    values[f"{source}, {r}, {k} by {order}"] |= {q: v[s.shown].cpu() for q, v in simple.reduced(s.d, {"native pairwise, whitened": white["pairwise"].double()}, rows, s.groups(rows)).items()}
        return {"components": {k: v.tolist() for k, v in inside.items()}, "variance": basis.variance.tolist(), "R2 of new images, correlation between participants": float(torch.corrcoef(table).fill_diagonal_(torch.nan).nanmean()) if len(table) > 1 else None,
                "components with R2 above 0 in all participants": int((table > 0).all(0).sum())}

    def compared(self, values: Mapping[str, Mapping[str, torch.Tensor]], primary: str) -> dict[str, Any]:
        """Paired over images. Four resolutions against 256 pixels are one family for each representation."""
        draws, main = self.cfg["bootstrap"], f"R256 pairwise, {primary}"
        scores = {n: {k: bootstrap(v, draws) for k, v in d.items() if "error" not in k and "size" not in k} | {f"{k} R2, {primary}": 1 - float(d[f"{k} error, {primary}"].nansum() / d[f"{k} size, {primary}"].nansum()) for k in ("global", "4x4") if f"{k} error, {primary}" in d}
                  for n, d in values.items()}
        gap = lambda a, b: {k: bootstrap(values[a][k] - values[b][k], draws) for k in values[a] if k in values[b] and "error" not in k and "size" not in k}  # noqa: E731
        diffs, family, enough = {}, {}, {}
        sources = {n.rsplit(", ", 1)[0] for n in values if n.rsplit(", ", 1)[1].isdigit()}
        for source in sorted(sources):
            others = [r for r in self.cfg["resolutions"] if r != 256]
            for r in others:
                diffs[f"{source}: {r} - 256"] = gap(f"{source}, {r}", f"{source}, 256")
            family[source] = holm({str(r): diffs[f"{source}: {r} - 256"][main]["p"] for r in others})
            if source != self.cfg["image_source"]:
                diffs[f"256: {source} - {self.cfg['image_source']}"] = gap(f"{source}, 256", f"{self.cfg['image_source']}, 256")
            if f"{source}, 256, 32 by variance" not in values:
                continue
            best = max(self.cfg["resolutions"], key=lambda r: scores[f"{source}, {r}"][main]["mean"])
            enough[source] = {"best at full size": best, "smallest without a loss": {}}
            for r in self.cfg["resolutions"]:
                for order in ("variance", "predictability"):
                    good = []
                    for k in self.cfg["dimensions"][:-1]:
                        d = gap(f"{source}, {r}, {k} by {order}", f"{source}, {best}")
                        diffs[f"{source}: {r}, {k} by {order} - best"] = {q: d[q] for q in (main, main.replace("pairwise", "top10"))}
                        if all(d[q]["low"] > self.cfg["margins"]["equal"] for q in (main, main.replace("pairwise", "top10"))):
                            good.append(k)
                    enough[source]["smallest without a loss"][f"{r} by {order}"] = min(good) if good else None
        return {"scores": scores, "differences": diffs, "adjusted p of 256 pixels against the others": family, "size": enough}

    # -- D --------------------------------------------------------------------

    def pictures(self) -> dict[str, Any]:
        """Images from predictions of every resolution, and what the compact candidates of phase C would allow."""
        lab, s, c = self.lab, self.sets["THINGS"], json.loads((self.out / "C.json").read_text())
        saved = torch.load(self.out / "predicted_things.pt", weights_only=True)
        rows, t = saved["rows"].numpy(), s.s.table
        near = np.flatnonzero((t["person"][rows] < 2) & (np.abs(t["age"][rows] - self.inv.cfg["things"]["stream_age_ms"]) <= simple.NEAR))
        real = self.things_ids[t["image"][rows[near]]]
        bank = lab.selection_bank if not self.smoke else None
        if bank is None:
            return {"skipped": "the smoke scores fit images, which have no stored pixels", "ceiling": self.ceiling({64: [128, 768]})}
        pick = near[np.unique(real, return_index=True)[1]][: self.cfg["panel"]]
        panel = {"subject": t["person"][rows[pick]], "rec": t["place"][rows[pick]], "image": self.things_ids[t["image"][rows[pick]]], "onset": t["end"][rows[pick]] - t["age"][rows[pick]]}
        at, take = bank.at(panel["image"]), torch.as_tensor(pick)
        shift = lambda r: (self.bank("THINGS", r).mean - lab.run.position_mean).float()  # noqa: E731
        inputs = {}
        size = c["sets"]["THINGS"]["size"][self.cfg["image_source"]]["smallest without a loss"]
        chosen = {r: size[f"{r} by variance"] for r in self.cfg["resolutions"] if size[f"{r} by variance"]}
        for r, (g, f) in saved["given"].items():
            g, f, (gg, sg) = g[take].to(self.dev).float(), expanded(f[take].to(self.dev).float()), saved["gains"][r]
            a, b = shift(r).mean(0), shift(r) - shift(r).mean(0)  # the own position mean of this resolution comes back in the units of the renderer
            inputs[f"{r}, 768"] = gg * g + a, sg * f + b, 1.0, 1.0
            if r in chosen:
                basis = Basis.fit(self.bank("THINGS", r).glob[s.fit])
                inputs[f"{r}, {chosen[r]}"] = gg * basis.decode(basis.encode(g, chosen[r])) + a, sg * f + b, 1.0, 1.0
        keep = np.arange(len(pick)) < 8
        shown = s85.render_rows(lab, panel, t["end"][rows[pick]], inputs, bank, seeds=s85.RENDER_SEEDS[:1], keep=keep)
        values = {n: s85.stage_values(d, at, len(bank.ids)) for n, d in s85.identified(lab, shown, at, bank).items()}
        self.sheet(self.out / "predicted.png", [bank.rgb[at[:8].cpu()]] + [d["DiT and RAE"]["rgb"] for d in shown.values()])
        for n, v in values.items():
            _log(f"8.8 D {n}: ConvNeXt {100 * float(v['DiT and RAE: ConvNeXt pairwise'].nanmean()):.1f}")
        return {"images": len(pick), "chosen": chosen, "predicted": s85.compare(values, [(n, "256, 768") for n in values if n != "256, 768"]), "ceiling": self.ceiling({r: [k, 768] for r, k in chosen.items()}) if chosen else None}


__all__ = ["Set", "Work"]
