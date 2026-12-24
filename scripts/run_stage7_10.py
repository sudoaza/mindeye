#!/usr/bin/env python3
"""Stage 7.10 — corrected semantic evaluation (A), spatial information audit (B), reconstruction check (C).

Everything reads the frozen Stage 7.6b-repair model. No neural training and no sealed access.

    python scripts/run_stage7_10.py --phases extract semantic probes recon
    python scripts/run_stage7_10.py --phases confirm --confirm-probe <name>
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import run_stage7_05_feasibility as s705
import run_stage7_1_unified_base as s71
import run_stage7_3 as s73
from run_stage7_7_conditioning_audit import (
    _across_seed_consistency,
    _collect_sealed_id_sets,
    _encode_rgb_to_dino_l12_global,
    _gallery_retrieval_and_hubness,
    _json_safe,
    _render_contact_grid,
)
from run_stage7_9a_diagnostics import _encode_clip_vith_images, _encode_clip_vith_texts
from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage5_ubm import TargetStandardScaler
from mindseye.stage6_2_rae import DiskStreamingSubjectEEGStore
from mindseye.stage6_protocol import verify_tensor_cache_sha256
from mindseye.stage7_10_annotations import concept_id_from_folder, read_annotation_csv
from mindseye.stage7_10_semantic import exact_concept_wins, score_semantics
from mindseye.stage7_10_spatial import (
    POSTERIOR_CHANNELS,
    PREREGISTRATION,
    RidgeProbe,
    average_by_group,
    build_ridge_system,
    dct15_to_spatial,
    pca_basis,
    predict_chunked,
    select_ridge,
    solve_ridge,
    spatial_metrics,
    spatial_to_dct15,
    stimulus_weights,
)
from mindseye.stage7_1_unified_base import (
    STAGE7_1_SEEDS,
    STAGE7_1_TRAIN_SUBJECTS,
    STAGE7_1_TRANSFER_SUBJECTS,
    ConvNeXtEvaluator,
    compute_or_load_train_mean_rgb,
    freeze_module,
    inverse_subject_image_weights,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    score_decoded_images_stage71,
)
from mindseye.stage7_2_dual_teacher import build_or_load_stage72_clip_bank
from mindseye.stage7_4_direct_l12 import attach_direct_l12_heads, calibrate_direct_l12_global_scale
from mindseye.stage7_7_diagnostics import STAGE7_7_PHASE_B_SUBJECTS, assert_zero_sealed_access, holm_bonferroni_adjust
from mindseye.stage7_8_information import NON_DC_MODES_15, paired_stimulus_bootstrap_ci
from mindseye.stage7_9_geometry import (
    CLIP_TEXT_TEMPLATES,
    apply_dino_to_clip_probe,
    clean_things_concept_name,
    fit_dino_to_clip_linear_probe,
)

W = Path("/workspace/things-eeg2")
ASSETS = ROOT / "docs/assets"
DIM = 768
HOLDOUT_HALVES_SEED = 20260810
DIRECT = ("S1", "S2", "S3", "S4", "S5")
CONDITIONAL = ("S1", "S3", "S5")
CONTRAST_PROMPTS = {
    "animate": ("an animate being, such as an animal or a person", "an inanimate object"),
    "animal": ("an animal", "an object that is not an animal"),
}


def _log(msg: str) -> None:
    print(f"[Stage7.10 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args(phases: Sequence[str], out_dir: Path, scratch: Path, doc: str | None = __doc__) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phases", nargs="+", required=True, choices=list(phases))
    p.add_argument("--confirm-probe", default=None)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=out_dir)
    p.add_argument("--scratch", type=Path, default=scratch)
    p.add_argument("--checkpoint", type=Path, default=W / "stage7_6b_repair/run/selected_76b.pt")
    p.add_argument("--s72-dir", type=Path, default=W / "stage7_2_dual_teacher")
    p.add_argument("--s77-dir", type=Path, default=W / "stage7_7")
    p.add_argument("--s78-dir", type=Path, default=W / "stage7_8")
    p.add_argument("--atm-train-pt", type=Path, default=W / "atm-train.pt")
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", default=s71.DEFAULT_DIT_SUBPATH)
    p.add_argument("--clip-text-model-id", default="laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    p.add_argument("--clip-cache-dir", type=Path, default=Path("/tmp/hf_clip"))
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--k-per-electrode", type=int, default=32)
    p.add_argument("--g-frac", type=float, default=0.50)
    p.add_argument("--s-frac", type=float, default=1.00)
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument("--smoke", action="store_true", help="2 subjects, few stimuli, 1 seed")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Shared context
# ---------------------------------------------------------------------------


@dataclass
class Context:
    args: argparse.Namespace
    device: torch.device
    subjects: list[str]
    image_paths: Mapping[str, Any]
    split_ids: dict[str, list[str]]
    canon: Mapping[str, Any]
    bank: dict[str, Any]
    scaler_g: TargetStandardScaler
    scaler_s: TargetStandardScaler
    scaler_clip: TargetStandardScaler
    clip_bank: Any
    channel_names: list[str]
    cohort: list[dict[str, Any]]

    def bank_rows(self, ids: Sequence[str]) -> list[int]:
        return [self.bank["id_to_idx"][i] for i in ids]

    def dct_targets(self, ids: Sequence[str]) -> torch.Tensor:
        s = self.bank["l12_spatial_4x4"][self.bank_rows(ids)].float()
        s = s - s.mean(1, keepdim=True)
        c = spatial_to_dct15(s)
        assert c.shape == (len(ids), 15, DIM)
        assert torch.allclose(dct15_to_spatial(c), s, atol=1e-5)
        return c


def load_context(args: argparse.Namespace, *, load_l06: bool = False) -> Context:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = list(STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    s705_args = argparse.Namespace(**{k: getattr(args, k) for k in (
        "s70_dir", "neuro_cache_dir", "cache_tag", "sub01_s5_neuro_cache_json", "things_root", "split_seed",
        "k_per_electrode",
    )})
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, subjects, device)
    canon = reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=args.split_seed)
    part = partition_mapper_holdout_ids(canon["train_fit_ids"], holdout_fraction=0.20, seed=args.train_seed)
    holdout = np.array(part["mapper_holdout_ids"])
    perm = np.random.default_rng(HOLDOUT_HALVES_SEED).permutation(len(holdout))
    half = len(holdout) // 2
    manifest = json.loads((W / "stage7_6b_repair/dev_representations/manifest.json").read_text())
    split_ids = {
        "readout_train": list(part["readout_train_ids"]),
        "alpha_select": sorted(holdout[perm[:half]].tolist()),
        "scale_calib": sorted(holdout[perm[half:]].tolist()),
        "dev_select": [str(i) for i in manifest["sel_image_ids"]],
        "dev_calib": list(canon["dev_calib_ids"]),
    }
    if set(split_ids["dev_select"]) != set(canon["dev_select_ids"]):
        raise ValueError("dev_select order file does not match the canonical split")
    all_ids = [i for ids in split_ids.values() for i in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Stage 7.10 splits overlap")
    assert_zero_sealed_access(all_ids, _collect_sealed_id_sets(W))

    bank = load_stage71_base_bank(args.s72_dir / "base_bank/base_bank_manifest.json", load_l02=False, load_l06=load_l06)
    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=list(bank["image_ids"]), atm_train_pt=args.atm_train_pt,
        cache_dir=args.s72_dir / "stage7_2_clip_bank", image_paths=image_paths, device=device,
    )
    rt = [bank["id_to_idx"][i] for i in split_ids["readout_train"]]
    scaler_clip = TargetStandardScaler.fit(torch.as_tensor(clip_bank.select_ordered(split_ids["readout_train"])).float())
    audit = json.loads((args.s78_dir / "token_audit_and_extract_manifest.json").read_text())
    channel_names = list(audit["consistent_token_identity_across_subjects"]["channel_names"])
    missing = set(POSTERIOR_CHANNELS) - set(channel_names)
    if missing or len(channel_names) != 63 or len(set(channel_names)) != 63:
        raise ValueError(f"Montage mismatch: missing={sorted(missing)}, n={len(channel_names)}")

    freeze = json.loads((ASSETS / "stage7_10/annotation_freeze.json").read_text())
    cohort = read_annotation_csv(
        ASSETS / "stage7_10/corrected_semantic_annotations.csv", freeze["corrected_semantic_annotations.csv"]
    )
    if digest([r["stimulus_id"] for r in cohort]) != freeze["cohort_ids_digest"]:
        raise ValueError("Cohort order changed")
    if args.smoke:
        split_ids = {k: v[: {"readout_train": 600, "dev_select": 200}.get(k, 150)] for k, v in split_ids.items()}
        keep = set(split_ids["dev_select"])
        cohort = [r for r in cohort if r["stimulus_id"] in keep]
    return Context(
        args=args, device=device, subjects=subjects, image_paths=image_paths, split_ids=split_ids, canon=canon,
        bank=bank, scaler_g=TargetStandardScaler.fit(bank["l12_global"][rt]),
        scaler_s=TargetStandardScaler.fit(bank["l12_spatial_4x4"][rt].reshape(len(rt), -1)),
        scaler_clip=scaler_clip, clip_bank=clip_bank, channel_names=channel_names, cohort=cohort,
    )


# ---------------------------------------------------------------------------
# Representation extraction
# ---------------------------------------------------------------------------


@dataclass
class Reps:
    """All observations of one split, grouped by subject then stimulus then repetition."""

    stim: np.ndarray
    subj: np.ndarray
    rep: np.ndarray
    t: dict[str, torch.Tensor]
    posterior: list[int]

    def __len__(self) -> int:
        return len(self.stim)

    def x(self, name: str) -> Callable[[slice], torch.Tensor]:
        t, post = self.t, self.posterior
        return {
            "S1": lambda sl: t["pooled"][sl],
            "S2": lambda sl: t["global"][sl],
            "S3": lambda sl: t["tokens"][sl][:, post].flatten(1).float(),
            "S4": lambda sl: t["tokens"][sl].flatten(1).float(),
            "S5": lambda sl: torch.cat([t["pooled"][sl], t["tokens"][sl][:, post].flatten(1).float()], 1),
        }[name]


def load_stack(ctx: Context) -> tuple[Any, dict[str, Any], DiskStreamingSubjectEEGStore, dict[str, Any]]:
    """Frozen Stage 7.6b-repair stack, per-subject rows, EEG store and cache metadata."""
    args, canon = ctx.args, ctx.canon
    paths, rows, metas = {}, {}, {}
    for s in ctx.subjects:
        metas[s] = meta = json.loads((args.neuro_cache_dir / f"{s}{args.cache_tag}.json").read_text())
        paths[s] = args.neuro_cache_dir / f"{s}{args.cache_tag}.safetensors"
        verify_tensor_cache_sha256(paths[s], meta["tensor_sha256"], label=f"neuro cache ({s})")
        rows[s] = s71.build_subject_rows(
            meta, s, tr_set=set(canon["train_fit_ids"]), sel_set=set(canon["dev_select_ids"]),
            cal_set=set(canon["dev_calib_ids"]), eval_set=set(canon["dev_eval_ids"]),
            vh_set=set(canon["val_holdout_ids"]), is_train=True,
        )
    store = DiskStreamingSubjectEEGStore(paths)
    for s in ctx.subjects:
        rows[s].positions = store.read_positions(s)
    stack = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=ctx.subjects, device=ctx.device)
    attach_direct_l12_heads(stack.head)
    stack.head.to(ctx.device)
    s71.load_stage_checkpoint(args.checkpoint, stack)
    for m in (stack.head, stack.affine, stack.ubm.backbone):
        m.eval()
    return stack, rows, store, metas


def split_observations(ctx: Context, rows: Mapping[str, Any], split: str) -> tuple[str, dict[str, list[tuple[int, int, int]]]]:
    """EEG cache key and `{subject: [(stimulus, cache row, repetition)]}` in the stored order of `Reps`."""
    key, attr = {
        "dev_select": ("val_multirep_x", "sel_by_id"), "dev_calib": ("val_multirep_x", "cal_by_id"),
    }.get(split, ("train_x", "train_img_to_trials"))
    return key, {
        s: [(k, r, j) for k, i in enumerate(ctx.split_ids[split]) for j, r in enumerate(getattr(rows[s], attr).get(i, []))]
        for s in ctx.subjects
    }


def extract(ctx: Context) -> None:
    args, dev = ctx.args, ctx.device
    fingerprint = {
        "checkpoint_sha256": sha256_file(args.checkpoint), "subjects": ctx.subjects,
        "splits": {k: digest(v) for k, v in ctx.split_ids.items()}, "schema": "stage7_10_reps_v1",
    }
    fp_path = args.scratch / "reps/manifest.json"
    if fp_path.is_file():
        old = json.loads(fp_path.read_text())
        if old["fingerprint"] == fingerprint and all(sha256_file(args.scratch / "reps" / f) == h for f, h in old["files"].items()):
            return _log("Reusing verified representations")
    stack, rows, store, _ = load_stack(ctx)
    sv = torch.linalg.svdvals(stack.head.reg_proj.weight.detach().double().cpu())
    files, counts = {}, {}
    (args.scratch / "reps").mkdir(parents=True, exist_ok=True)
    for split, ids in ctx.split_ids.items():
        key, observations = split_observations(ctx, rows, split)
        stim, subj, rep = [], [], []
        buf: dict[str, list[torch.Tensor]] = {k: [] for k in ("pooled", "global", "tokens")}
        if split != "readout_train":
            buf |= {"s0_dct": [], "s0_raw_ms": []}
        if split == "dev_select":
            buf["clip"] = []
        for si, s in enumerate(ctx.subjects):
            pos = rows[s].positions.to(dev)
            flat = observations[s]
            stim += [f[0] for f in flat]
            subj += [si] * len(flat)
            rep += [f[2] for f in flat]
            for a in range(0, len(flat), 256):
                chunk = [f[1] for f in flat[a : a + 256]]
                x = store.fetch_rows(s, key, chunk, dtype=torch.float32).to(dev)
                with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    tok = stack.encode(x, pos.unsqueeze(0).expand(len(chunk), -1, -1), stack.affine_idx[s])
                    pooled = stack.head.pool(tok).float()
                    _, reg, _, clip = stack.project(pooled)
                    spatial = stack.head.l12_spatial(tok).float() if "s0_dct" in buf else None
                buf["pooled"].append(pooled.cpu())
                buf["global"].append(ctx.scaler_g.inverse_transform(reg).cpu())
                half = tok.float().to(torch.float16)
                if not torch.isfinite(half).all():
                    raise ValueError("UBM tokens overflow fp16")
                buf["tokens"].append(half.cpu())
                if spatial is not None:
                    nat = ctx.scaler_s.inverse_transform(spatial.flatten(1)).view(-1, 16, DIM)
                    buf["s0_raw_ms"].append(nat.pow(2).mean((1, 2)).cpu())
                    buf["s0_dct"].append(spatial_to_dct15(nat).to(torch.float16).cpu())
                if "clip" in buf:
                    buf["clip"].append(ctx.scaler_clip.inverse_transform(clip).cpu())
        out = {k: torch.cat(v) for k, v in buf.items()}
        if out["tokens"].shape[1:] != (63, DIM):
            raise ValueError(f"Unexpected token shape {tuple(out['tokens'].shape)}")
        out |= {"stim": torch.tensor(stim), "subj": torch.tensor(subj), "rep": torch.tensor(rep)}
        f = args.scratch / "reps" / f"{split}.safetensors"
        save_file(out, str(f))
        files[f.name] = sha256_file(f)
        counts[split] = {"stimuli": len(ids), "observations": len(stim), "max_reps": max(rep) + 1}
        _log(f"extracted {split}: {counts[split]}")
        del out, buf
        gc.collect()
    write_json(fp_path, {
        "fingerprint": fingerprint, "files": files, "counts": counts,
        "reg_proj_singular_values": {
            "max": float(sv[0]), "min": float(sv[-1]), "condition": float(sv[0] / sv[-1]),
            "numerical_rank": int((sv > sv[0] * 1e-6).sum()),
        },
        "posterior_token_indices": {c: ctx.channel_names.index(c) for c in POSTERIOR_CHANNELS},
    })


def load_reps(ctx: Context, split: str, *, drop: Sequence[str] = ()) -> Reps:
    t = load_file(str(ctx.args.scratch / "reps" / f"{split}.safetensors"))
    idx = {k: t.pop(k).numpy() for k in ("stim", "subj", "rep")}
    for k in drop:
        t.pop(k, None)
    return Reps(**idx, t=t, posterior=[ctx.channel_names.index(c) for c in POSTERIOR_CHANNELS])


def by_subject(
    ctx: Context, reps: Reps, values: torch.Tensor, n_stim: int, budgets: Mapping[str, int] | None = None
) -> dict[str, dict[str, torch.Tensor]]:
    """`{mode: {subject: [n_stim, ...]}}`, averaging at most `budgets[mode]` repetitions per stimulus."""
    budgets = budgets or {"first": 1, "avg": 10**6}
    out: dict[str, dict[str, torch.Tensor]] = {m: {} for m in budgets}
    for si, s in enumerate(ctx.subjects):
        rows = np.flatnonzero(reps.subj == si)
        if not np.array_equal(reps.stim[rows[reps.rep[rows] == 0]], np.arange(n_stim)):
            raise ValueError(f"{s}: evaluation stimuli incomplete or out of order")
        for mode, k in budgets.items():
            keep = rows[reps.rep[rows] < k]
            out[mode][s] = average_by_group(values[torch.as_tensor(keep)], reps.stim[keep], n_stim)
    return out


# ---------------------------------------------------------------------------
# 7.10A semantic evaluation
# ---------------------------------------------------------------------------


def _text_prototypes(ctx: Context, names: Sequence[str], *, templates: Sequence[str]) -> np.ndarray:
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    cache = ctx.args.scratch / f"text_{digest([list(names), list(templates), ctx.args.clip_text_model_id])[:16]}.npy"
    if cache.is_file():
        return np.load(cache)
    kw = {"cache_dir": str(ctx.args.clip_cache_dir)}
    tok = CLIPTokenizer.from_pretrained(ctx.args.clip_text_model_id, **kw)
    model = CLIPTextModelWithProjection.from_pretrained(ctx.args.clip_text_model_id, **kw).to(ctx.device).eval()
    acc = np.zeros((len(names), 1024))
    for t in templates:
        e = _encode_clip_vith_texts(model, tok, [t.format(n) for n in names], ctx.device)
        acc += e / np.linalg.norm(e, axis=1, keepdims=True)
    np.save(cache, acc / len(templates))
    return acc / len(templates)


@dataclass
class SemanticSetup:
    annotations: list[dict[str, Any]]
    concept_text: np.ndarray
    category_text: dict[str, np.ndarray]
    contrast_text: dict[str, tuple[np.ndarray, np.ndarray]]

    def score(self, embeds: np.ndarray) -> dict[str, Any]:
        return score_semantics(embeds, self.annotations, self.concept_text, self.category_text, self.contrast_text)


def semantic_setup(ctx: Context, annotations: list[dict[str, Any]]) -> SemanticSetup:
    words = [clean_things_concept_name(a["concept_id"]) for a in annotations]
    uniq = sorted(set(words))
    text = _text_prototypes(ctx, uniq, templates=CLIP_TEXT_TEMPLATES)
    cats = sorted({a["supercategory"] for a in annotations} - {""})
    cat_text = _text_prototypes(ctx, cats, templates=CLIP_TEXT_TEMPLATES)
    prompts = [q for pair in CONTRAST_PROMPTS.values() for q in pair]
    con = _text_prototypes(ctx, prompts, templates=("a photo of {}", "{}"))
    return SemanticSetup(
        annotations, text[[uniq.index(w) for w in words]], dict(zip(cats, cat_text)),
        {f: (con[2 * i], con[2 * i + 1]) for i, f in enumerate(CONTRAST_PROMPTS)},
    )


def dev_select_annotations(ctx: Context) -> list[dict[str, Any]]:
    """All dev_select stimuli; cohort rows keep their image-level curation."""
    freeze = json.loads((ASSETS / "stage7_10/annotation_freeze.json").read_text())
    concept = {r["concept_id"]: r for r in read_annotation_csv(
        ASSETS / "stage7_10/things_concept_annotations.csv", freeze["things_concept_annotations.csv"]
    )}
    curated = {r["stimulus_id"]: r for r in ctx.cohort}
    return [
        curated.get(i) or {"stimulus_id": i, **concept[concept_id_from_folder(Path(ctx.image_paths[i]).parent.name)]}
        for i in ctx.split_ids["dev_select"]
    ]


def run_semantic(ctx: Context) -> None:
    ids = ctx.split_ids["dev_select"]
    reps = load_reps(ctx, "dev_select", drop=("tokens", "s0_dct"))
    fit_ids = ctx.split_ids["readout_train"]
    probe = fit_dino_to_clip_linear_probe(
        ctx.bank["l12_global"][ctx.bank_rows(fit_ids)].numpy(), np.asarray(ctx.clip_bank.select_ordered(fit_ids))
    )
    clip = by_subject(ctx, reps, reps.t["clip"], len(ids))
    glob = by_subject(ctx, reps, reps.t["global"], len(ids))
    gt_clip = np.asarray(ctx.clip_bank.select_ordered(ids), dtype=np.float64)
    gt_dino = apply_dino_to_clip_probe(ctx.bank["l12_global"][ctx.bank_rows(ids)].numpy(), probe)
    paths = {"T0_gt_image_clip": gt_clip[None], "T1_gt_dino_ridge_clip": gt_dino[None]}
    for mode in ("first", "avg"):
        paths[f"T2_eeg_clip_{mode}"] = np.stack([v.numpy() for v in clip[mode].values()])
        paths[f"T3_eeg_dino_ridge_clip_{mode}"] = np.stack(
            [apply_dino_to_clip_probe(v.numpy(), probe) for v in glob[mode].values()]
        )
    full = dev_select_annotations(ctx)
    pos = [ids.index(r["stimulus_id"]) for r in ctx.cohort]
    report: dict[str, Any] = {"schema": "stage7_10_semantic_v1", "dino_to_clip_alpha": probe["best_alpha"],
                              "subjects": ctx.subjects, "contrast_prompts": CONTRAST_PROMPTS}
    for name, setup, take in (
        ("cohort_128", semantic_setup(ctx, ctx.cohort), pos), ("dev_select_all", semantic_setup(ctx, full), slice(None)),
    ):
        report[name] = {k: setup.score(v[:, take]) for k, v in paths.items()}
        for k, r in report[name].items():
            sc = r.get("supercategory", {})
            _log(f"[{name}] {k}: concept={r['exact_concept']['pairwise']:.4f} "
                 f"supercat={sc.get('pairwise_raw', {}).get('value')} animal={r['animal_auc'].get('auc')}")
    write_json(ctx.args.out_dir / "semantic_audit.json", _json_safe(report))


# ---------------------------------------------------------------------------
# 7.10B spatial probes
# ---------------------------------------------------------------------------

Predictor = Callable[[Reps, slice], torch.Tensor]


def direct_predictor(probe: RidgeProbe, rep: str) -> Predictor:
    return lambda r, sl: probe(r.x(rep)(sl))


def conditional_predictor(f: RidgeProbe, h: RidgeProbe, rep: str) -> Predictor:
    return lambda r, sl: f(r.x("S2")(sl)) + h(r.x(rep)(sl))


def predictor_from_record(rec: Mapping[str, Any], dev: torch.device) -> Predictor:
    probes = [RidgeProbe(**{k: v.to(dev) if torch.is_tensor(v) else v for k, v in p.items()}) for p in rec["probes"]]
    return direct_predictor(probes[0], rec["rep"]) if len(probes) == 1 else conditional_predictor(*probes, rec["rep"])


def s0_predictor(r: Reps, sl: slice) -> torch.Tensor:
    return r.t["s0_dct"][sl].float().flatten(1)


def evaluate(ctx: Context, reps: Reps, predict: Predictor, gt: torch.Tensor, mu: torch.Tensor) -> dict[str, Any]:
    pred = predict_chunked(lambda sl: predict(reps, sl), len(reps)).view(-1, 15, DIM)
    out: dict[str, Any] = {}
    perm = np.random.default_rng(1).permutation(len(gt))
    shuffled = torch.as_tensor(perm[np.argsort(perm) - 1])  # derangement: one cycle through all stimuli
    for mode, preds in by_subject(ctx, reps, pred, len(gt)).items():
        res = {s: spatial_metrics(p, gt, mu, device=ctx.device) for s, p in preds.items()}
        first = next(iter(res.values()))[0]
        out[mode] = {
            "macro": {k: np.mean([r[0][k] for r in res.values()], axis=0).tolist() for k in first},
            "per_subject": {s: r[0] for s, r in res.items()},
            "per_stim": {k: {s: r[1][k] for s, r in res.items()} for k in ("cosine", "r2", "two_way", "position_acc")},
        }
        ctrl = [spatial_metrics(p[shuffled], gt, mu, device=ctx.device)[0] for p in preds.values()]
        out[mode]["stimulus_shuffled"] = {
            k: float(np.mean([c[k] for c in ctrl])) for k in ("cosine", "r2", "two_way", "position_acc")
        }
    return out


def compare(cand: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    return {m: {k: paired_stimulus_bootstrap_ci(cand[m]["per_stim"][k], base[m]["per_stim"][k])
                for k in cand[m]["per_stim"]} for m in ("first", "avg")}


def _public(res: Mapping[str, Any]) -> dict[str, Any]:
    return {m: {k: v for k, v in r.items() if k != "per_stim"} for m, r in res.items()}


def _probe_state(p: RidgeProbe) -> dict[str, Any]:
    return {k: v.cpu() if torch.is_tensor(v) else v for k, v in vars(p).items()}


def run_probes(ctx: Context) -> None:
    dev, args = ctx.device, ctx.args
    fit, val = load_reps(ctx, "readout_train"), load_reps(ctx, "alpha_select", drop=("s0_dct",))
    sel = load_reps(ctx, "dev_select", drop=("clip",))
    y = {k: ctx.dct_targets(ctx.split_ids[k]).flatten(1) for k in ("readout_train", "alpha_select", "dev_select")}
    y_fit, y_val = y["readout_train"].to(dev), y["alpha_select"].to(dev)
    gt = y["dev_select"].view(-1, 15, DIM)
    w_fit, w_val = stimulus_weights(fit.stim), stimulus_weights(val.stim)
    fy = lambda sl: y_fit[torch.as_tensor(fit.stim[sl], device=dev)]  # noqa: E731
    vy = lambda sl: y_val[torch.as_tensor(val.stim[sl], device=dev)]  # noqa: E731
    mu = y["readout_train"].mean(0)
    _log(f"probe rows: fit={len(fit)} alpha_select={len(val)} dev_select={len(sel)}")

    results: dict[str, Any] = {"S0": evaluate(ctx, sel, s0_predictor, gt, mu)}
    m0 = results["S0"]["first"]["macro"]
    _log(f"S0: cos={m0['cosine']:.4f} r2={m0['r2']:.5f} 2way={m0['two_way']:.4f} pos={m0['position_acc']:.4f} "
         f"erank={m0['effective_rank']:.2f} avg_cos={results['S0']['avg']['macro']['cosine']:.4f}")
    fits: dict[str, Any] = {}
    records: dict[str, dict[str, Any]] = {}
    probe_dir = args.scratch / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)

    def register(name: str, rep: str, probes: Sequence[RidgeProbe], info: Mapping[str, Any]) -> None:
        rec = {"name": name, "rep": rep, "probes": [_probe_state(p) for p in probes]}
        results[name] = evaluate(ctx, sel, predictor_from_record(rec, dev), gt, mu)
        fits[name] = dict(info)
        torch.save(rec, probe_dir / f"{name}.pt")
        records[name] = {"rep": rep}
        m = results[name]["first"]["macro"]
        _log(f"{name}: cos={m['cosine']:.4f} r2={m['r2']:.5f} 2way={m['two_way']:.4f} pos={m['position_acc']:.4f} "
             f"erank={m['effective_rank']:.2f} avg_cos={results[name]['avg']['macro']['cosine']:.4f} "
             f"alpha={info['relative_alpha']:.3g} edge={info['at_grid_edge']}")

    # Stage-one global -> spatial map, then its out-of-fold training residuals.
    sys2 = build_ridge_system(fit.x("S2"), {"y": fy}, w_fit, device=dev)
    f_probe, f_info = select_ridge(sys2, "y", val.x("S2"), vy, w_val)
    fold_of_stim = np.random.default_rng(HOLDOUT_HALVES_SEED + 1).permutation(len(y_fit)) % 5
    fold = fold_of_stim[fit.stim]
    fold_probes = []
    for k in range(5):
        rows = np.flatnonzero(fold != k)
        s = build_ridge_system(
            lambda sl: fit.t["global"][torch.as_tensor(rows[sl])],
            {"y": lambda sl: y_fit[torch.as_tensor(fit.stim[rows[sl]], device=dev)]},
            stimulus_weights(np.unique(fit.stim[rows], return_inverse=True)[1]), device=dev,
        )
        fold_probes.append(solve_ridge(s, "y", f_info["relative_alpha"]))

    def oof_residual(sl: slice) -> torch.Tensor:
        out = fy(sl).clone()
        for k, p in enumerate(fold_probes):
            m = np.flatnonzero(fold[sl] == k)
            if len(m):
                out[torch.as_tensor(m, device=dev)] -= p(fit.t["global"][sl][torch.as_tensor(m)])
        return out

    for rep in DIRECT:
        t0 = time.time()
        targets = {"y": fy} | ({"resid": oof_residual} if rep in CONDITIONAL else {})
        system = sys2 if rep == "S2" else build_ridge_system(fit.x(rep), targets, w_fit, device=dev)
        probe, info = (f_probe, f_info) if rep == "S2" else select_ridge(system, "y", val.x(rep), vy, w_val)
        register(f"{rep}_ridge", rep, [probe], info)
        basis = pca_basis(system, 256)
        probe, info = select_ridge(system, "y", val.x(rep), vy, w_val, basis=basis)
        register(f"{rep}_pca256", rep, [probe], info)
        if rep in CONDITIONAL:
            h, info = select_ridge(
                system, "resid", val.x(rep), vy, w_val, offset_fn=lambda sl: f_probe(val.t["global"][sl])
            )
            register(f"{rep}_cond", rep, [f_probe, h], info)
        del system, basis, probe
        torch.cuda.empty_cache()
        _log(f"{rep} done in {time.time() - t0:.0f}s")

    # Sensitivity: fit only on encoder-unseen stimuli (4/5 of alpha_select, ridge strength on the rest).
    inner = np.random.default_rng(HOLDOUT_HALVES_SEED + 2).permutation(len(y_val)) % 5
    a, b = np.flatnonzero(inner[val.stim] != 0), np.flatnonzero(inner[val.stim] == 0)
    sub = lambda fn, r: (lambda sl: fn(torch.as_tensor(r[sl])))  # noqa: E731
    vy_rows = lambda r: y_val[torch.as_tensor(val.stim[r.numpy()], device=dev)]  # noqa: E731
    sens = {}
    for rep in ("S1", "S2", "S3", "S5"):
        s = build_ridge_system(sub(val.x(rep), a), {"y": sub(vy_rows, a)}, w_val[a], device=dev)
        p, info = select_ridge(s, "y", sub(val.x(rep), b), sub(vy_rows, b), w_val[b])
        r = evaluate(ctx, sel, direct_predictor(p, rep), gt, mu)
        sens[rep] = info | {"first": r["first"]["macro"], "avg": r["avg"]["macro"], "n_fit_stimuli": int((inner != 0).sum())}
        _log(f"[encoder-unseen fit] {rep}: cos={r['first']['macro']['cosine']:.4f} r2={r['first']['macro']['r2']:.5f}")

    rank = sorted((n for n in results if n != "S0"), key=lambda n: -results[n]["first"]["macro"]["cosine"])
    best = rank[0]
    second = next(n for n in rank if records[n]["rep"] != records[best]["rep"])
    pairs = [(n, "S0") for n in rank] + [(n, best) for n in rank if n != best]
    pairs += [("S2_ridge", "S1_ridge"), ("S3_ridge", "S1_ridge"), ("S4_ridge", "S1_ridge"), ("S5_ridge", "S1_ridge"),
              ("S5_ridge", "S3_ridge"), ("S0", "S1_ridge")]
    comp = {f"{x}__minus__{z}": compare(results[x], results[z]) for x, z in dict.fromkeys(pairs)}
    holm = holm_bonferroni_adjust({n: comp[f"{n}__minus__S0"]["first"]["cosine"]["p_two_sided_boot"] for n in rank})
    zero, _ = spatial_metrics(torch.zeros_like(gt) + mu.view(1, 15, DIM), gt, mu, device=dev)
    oracle, _ = spatial_metrics(gt, gt, mu, device=dev)
    reps_manifest = json.loads((args.scratch / "reps/manifest.json").read_text())
    common = {
        "preregistration": PREREGISTRATION, "zero_sealed_access": True, "smoke": args.smoke,
        "representations": reps_manifest, "modes_uv": NON_DC_MODES_15,
        "split_digests": {k: digest(v) for k, v in ctx.split_ids.items()},
        "ranking_first_trial_cosine": rank, "reconstruction_candidates": [best, second],
    }
    write_json(args.out_dir / "spatial_probe_results.json", _json_safe(common | {
        "schema": "stage7_10_spatial_probes_v1",
        "results": {n: _public(r) for n, r in results.items() if not n.endswith("_cond")},
        "fits": {n: v for n, v in fits.items() if not n.endswith("_cond")},
        "controls": {"zero_residual_train_mean": zero, "ground_truth_residual": oracle},
        "paired": {k: v for k, v in comp.items() if "_cond" not in k},
        "holm_first_cosine_vs_S0": holm, "encoder_unseen_fit_sensitivity": sens,
    }))
    cond = [n for n in results if n.endswith("_cond")]
    write_json(args.out_dir / "spatial_conditional_results.json", _json_safe(common | {
        "schema": "stage7_10_spatial_conditional_v1",
        "global_input": "predicted DINO L12 global at training and inference; no GT global",
        "results": {n: _public(results[n]) for n in cond}, "fits": {n: fits[n] for n in cond},
        "stage_one": {"probe": "S2_ridge", **f_info},
        "improvement_over_S2": {n: compare(results[n], results["S2_ridge"]) for n in cond},
        "paired": {k: v for k, v in comp.items() if "_cond" in k},
    }))
    np.savez_compressed(args.out_dir / "probe_per_stimulus.npz", **{
        f"{n}|{m}|{k}": np.stack(list(v.values())) for n, r in results.items() for m in r for k, v in r[m]["per_stim"].items()
    })
    for n in (best, second):
        rec = torch.load(probe_dir / f"{n}.pt", weights_only=True)
        torch.save(rec, args.out_dir / f"probe_{n}.pt")
    plot_probes(results, args.out_dir)


def plot_probes(results: Mapping[str, Any], out: Path) -> None:
    names = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    for ax, (key, title) in zip(axes, (("cosine", "Spatial cosine"), ("r2", "Out-of-sample R²"), ("two_way", "Spatial-only pairwise ID"))):
        for off, mode, col in ((-0.2, "first", "#4c78a8"), (0.2, "avg", "#f58518")):
            v = [results[n][mode]["macro"][key] for n in names]
            ax.bar(np.arange(len(names)) + off, v, 0.4, label={"first": "single trial", "avg": "trial average"}[mode], color=col)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_title(title)
        ax.axhline(results["S0"]["first"]["macro"][key], color="k", lw=0.8, ls="--")
    axes[2].set_ylim(0.45)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "probe_comparison.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), dpi=150)
    for n in ("S0", "S1_ridge", "S2_ridge", "S3_ridge", "S4_ridge", "S5_ridge"):
        for ax, key in zip(axes, ("mode_pearson", "mode_r2")):
            ax.plot(results[n]["first"]["macro"][key], marker="o", ms=3, label=n)
    for ax, t in zip(axes, ("Per-mode Pearson r (single trial)", "Per-mode out-of-sample R² (single trial)")):
        ax.set_xticks(range(15), [f"{u},{v}" for u, v in NON_DC_MODES_15], fontsize=8)
        ax.set_xlabel("DCT mode (u,v)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(t)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "spatial_mode_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7.10C reconstruction
# ---------------------------------------------------------------------------


def _rms_scale(pred: torch.Tensor, gt: torch.Tensor, stim: np.ndarray) -> dict[str, Any]:
    w, _ = inverse_subject_image_weights([str(i) for i in stim])
    c = calibrate_direct_l12_global_scale(pred_l12_global=pred.flatten(1), gt_l12_global=gt.flatten(1), sample_weights=w)
    return {k: c[k] for k in ("global_scale_uncapped", "pred_rms", "target_rms", "centered_cosine", "n_observations")}


def locked_calibration(ctx: Context) -> tuple[dict[str, Any], dict[str, Reps], dict[str, np.ndarray]]:
    """C0 scales from encoder-unseen stimuli: first trial, equal weight per stimulus."""
    hold = {k: load_reps(ctx, k, drop=("tokens",) if k == "alpha_select" else ()) for k in ("alpha_select", "scale_calib")}
    first = {k: np.flatnonzero(r.rep == 0) for k, r in hold.items()}
    obs_ids = np.concatenate([np.array(ctx.split_ids[k])[hold[k].stim[first[k]]] for k in hold])
    rows = ctx.bank_rows(obs_ids.tolist())
    g_cal = _rms_scale(
        torch.cat([hold[k].t["global"][torch.as_tensor(first[k])] for k in hold]), ctx.bank["l12_global"][rows], obs_ids
    )
    # C0 keeps the locked convention: RMS before the zero-mean projection, on the whole mapper_holdout.
    w, _ = inverse_subject_image_weights(obs_ids.tolist())
    raw_ms = torch.cat([hold[k].t["s0_raw_ms"][torch.as_tensor(first[k])] for k in hold])
    gt_ms = ctx.dct_targets(obs_ids.tolist()).pow(2).sum((1, 2)) / (16 * DIM)
    s_locked = float((((w * gt_ms).sum()) / ((w * raw_ms).sum())).sqrt())
    applied = ctx.args.g_frac * g_cal["global_scale_uncapped"]
    return {"global": g_cal | {"applied": applied}, "S0_locked_spatial_scale": s_locked}, hold, first


def load_clip_image_encoder(ctx: Context) -> tuple[Any, Any]:
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter", subfolder="models/image_encoder", cache_dir=str(ctx.args.clip_cache_dir)
    ).to(ctx.device).eval()
    return model, CLIPImageProcessor(
        size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224},
        image_mean=[0.48145466, 0.4578275, 0.40821073], image_std=[0.26862954, 0.26130258, 0.27577711],
    )


class ReconScorer:
    """Frozen DiT + RAE decoding and scoring of one stimulus cohort; one `score` call per condition."""

    def __init__(self, ctx: Context, subjects: Sequence[str], seeds: Sequence[int]) -> None:
        from mindseye.generation.recovery_rae import RecoveryRAE
        from mindseye.stage7_05_dit import load_rae_base_dit_and_stats, verify_base_rae_dit_compatibility

        args, dev = ctx.args, ctx.device
        self.ctx, self.subjects, self.seeds = ctx, list(subjects), [int(v) for v in seeds]
        self.ids = [r["stimulus_id"] for r in ctx.cohort]
        self.concepts = [r["concept_id"] for r in ctx.cohort]
        self.pos_mean = ctx.bank["l12_train_position_mean"].float()
        sel_ids = ctx.split_ids["dev_select"]
        self.gal_idx = [sel_ids.index(i) for i in self.ids]
        self.gt_gal = ctx.bank["l12_global"][ctx.bank_rows(sel_ids)]
        self.rae = RecoveryRAE("base", device=str(dev)).load()
        dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=dev, dit_subpath=args.dit_subpath)
        freeze_module(dit)
        freeze_module(self.rae.model)
        dit.eval()
        compat = verify_base_rae_dit_compatibility(
            self.rae, stat, s71.load_gt_rgb_256(ctx.image_paths, self.ids[:8]), device=dev
        )
        self.decoder = s71.BaseDecoder(self.rae, dit, stat, bool(compat["rae_already_dit_normalized"]), dev)
        self.cn = ConvNeXtEvaluator(device=dev)
        tr = list(ctx.canon["train_fit_ids"])
        self.mu_rgb, _ = compute_or_load_train_mean_rgb(
            tr, ctx.image_paths, args.s72_dir / "calibration",
            split_digest=digest({"train": tr, "select": list(ctx.canon["dev_select_ids"]), "calib": list(ctx.canon["dev_calib_ids"])}),
        )
        self.gt_rgb = s71.load_gt_rgb_256(ctx.image_paths, self.ids)
        self.gt_cn = self.cn.encode_rgb_tensors(self.gt_rgb)
        st_tgt = load_file(str(W / "stage7_6b_repair/dev_representations/dev_targets_and_stats.safetensors"))
        self.mu_dino = st_tgt["train_fit_mean_dino_l12"].float()
        self.clip_model, self.clip_proc = load_clip_image_encoder(ctx)
        self.setup = semantic_setup(ctx, ctx.cohort)
        self.grid_pos = np.linspace(0, len(self.ids) - 1, min(12, len(self.ids))).astype(int).tolist()
        self.grids: dict[str, list[torch.Tensor]] = {"GT": [self.gt_rgb[p] for p in self.grid_pos]}
        self.per_stim: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        self.macro: dict[str, Any] = {}
        self.clip: dict[str, np.ndarray] = {}  # [subjects x seeds, N, 1024] per condition
        self.first_run: dict[str, torch.Tensor] = {}  # images of the first subject and seed, uint8

    def score(self, cname: str, latents: Mapping[str, torch.Tensor], info: Mapping[str, Any]) -> None:
        t0 = time.time()
        dev = self.ctx.device
        acc: dict[str, dict[str, np.ndarray]] = {}
        extra: dict[str, list[float]] = {"diversity": [], "seed_consistency": []}
        clips: list[np.ndarray] = []
        for s in self.subjects:
            runs: dict[str, list[np.ndarray]] = {}
            embs = []
            for sv in self.seeds:
                rgb = self.decoder.decode(latents[s], strength=self.ctx.args.strength, seed=sv)
                if s == self.subjects[0] and sv == self.seeds[0]:
                    self.grids[cname] = [rgb[p].clone() for p in self.grid_pos]
                    self.first_run[cname] = (rgb.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
                summ, img, pred_cn = score_decoded_images_stage71(
                    rgb, self.gt_rgb, self.mu_rgb, self.gt_cn, self.ids, self.cn
                )
                d = _gallery_retrieval_and_hubness(
                    _encode_rgb_to_dino_l12_global(self.rae, rgb, self.pos_mean, device=dev), self.gt_gal, self.gal_idx,
                    center_mean=self.mu_dino,
                )
                c = _encode_clip_vith_images(self.clip_model, self.clip_proc, rgb, dev)
                clips.append(c)
                for k, v in {
                    "convnext_2way": img["convnext_2way"], "dino_2way": d["gallery_2way_arr"],
                    "dino_top1": (d["rank_arr"] <= 1).astype(float), "dino_top10": (d["rank_arr"] <= 10).astype(float),
                    "dino_centered_cosine": d["target_cos_arr"], "pixel_r": img["pixel_residual_pearson_r"],
                    "ssim": img["ssim"], "clip_concept_2way": exact_concept_wins(c, self.setup.concept_text, self.concepts),
                }.items():
                    runs.setdefault(k, []).append(v)
                extra["diversity"].append(float(summ["convnext_pairwise_cos_diversity"]))
                embs.append(pred_cn)
            if len(embs) > 1:
                extra["seed_consistency"].append(_across_seed_consistency(embs)[0])
            for k, v in runs.items():
                acc.setdefault(k, {})[s] = np.mean(v, axis=0)
        self.clip[cname] = np.stack(clips)
        self.per_stim[cname] = acc
        self.macro[cname] = dict(info) | {
            **{k: float(np.mean([a.mean() for a in v.values()])) for k, v in acc.items()},
            **{k: float(np.mean(v)) if v else None for k, v in extra.items()},
            "per_subject": {s: {k: float(v[s].mean()) for k, v in acc.items()} for s in self.subjects},
        }
        m = self.macro[cname]
        _log(f"{cname} {dict(info)} cn={m['convnext_2way']:.4f} dino={m['dino_2way']:.4f} "
             f"clip={m['clip_concept_2way']:.4f} pix={m['pixel_r']:.4f} ssim={m['ssim']:.4f} {time.time() - t0:.0f}s")

    def paired(self, a: str, b: str) -> dict[str, Any]:
        return {k: paired_stimulus_bootstrap_ci(self.per_stim[a][k], self.per_stim[b][k]) for k in self.per_stim[a]}

    def save_per_stimulus(self, path: Path) -> None:
        np.savez_compressed(path, **{
            f"{c}|{k}": np.stack([v[s] for s in self.subjects]) for c, a in self.per_stim.items() for k, v in a.items()
        })

    def render(self, path: Path, cols: Sequence[str]) -> None:
        labels = [self.ctx.cohort[p]["concept_name"][:16] for p in self.grid_pos]
        rows = [[self.grids[c][r] for c in cols] for r in range(len(self.grid_pos))]
        _render_contact_grid(rows, labels, cols, path, tile=160)


def run_recon(ctx: Context) -> None:
    args, dev = ctx.args, ctx.device
    names = json.loads((args.out_dir / "spatial_probe_results.json").read_text())["reconstruction_candidates"]
    subjects = ctx.subjects[:1] if args.smoke else list(STAGE7_7_PHASE_B_SUBJECTS)
    seeds = list(STAGE7_1_SEEDS)[: 1 if args.smoke else None]
    eval_ids = [r["stimulus_id"] for r in ctx.cohort]
    sel_ids = ctx.split_ids["dev_select"]
    gal_idx = [sel_ids.index(i) for i in eval_ids]
    pos_mean = ctx.bank["l12_train_position_mean"].float()

    calib, hold, first = locked_calibration(ctx)
    g_scale, s_locked = calib["global"]["applied"], calib["S0_locked_spatial_scale"]

    sc, rows_b = hold["scale_calib"], first["scale_calib"]
    gt_b = ctx.dct_targets(np.array(ctx.split_ids["scale_calib"])[sc.stim[rows_b]].tolist())
    sel = load_reps(ctx, "dev_select", drop=("clip",))
    spatial: dict[str, dict[str, torch.Tensor]] = {}
    scales = {"S0": args.s_frac * s_locked, "GT": 1.0, "zero": 0.0}
    n = len(sel_ids)
    for name in names:
        predict = predictor_from_record(torch.load(args.scratch / f"probes/{name}.pt", weights_only=True), dev)
        p_b = predict_chunked(lambda sl: predict(sc, sl), len(sc))[torch.as_tensor(rows_b)]
        calib[name] = _rms_scale(p_b, gt_b, sc.stim[rows_b])
        scales[name] = args.s_frac * calib[name]["global_scale_uncapped"]
        p_sel = predict_chunked(lambda sl: predict(sel, sl), len(sel)).view(-1, 15, DIM)
        spatial[name] = {s: dct15_to_spatial(v[gal_idx]) for s, v in by_subject(ctx, sel, p_sel, n)["first"].items()}
        del predict, p_sel
        torch.cuda.empty_cache()
    spatial["S0"] = {s: dct15_to_spatial(v[gal_idx]) for s, v in by_subject(ctx, sel, sel.t["s0_dct"], n)["first"].items()}
    gt_s = dct15_to_spatial(ctx.dct_targets(eval_ids))
    glob = {s: v[gal_idx] for s, v in by_subject(ctx, sel, sel.t["global"], n)["first"].items()}
    gt_gal = ctx.bank["l12_global"][ctx.bank_rows(sel_ids)]
    gt_g = gt_gal[gal_idx]
    del hold, sel, sc
    gc.collect()
    _log(f"calibration: {json.dumps(calib)}")

    conditions = {  # name: (global source, spatial source)
        "C0": ("pred", "S0"), "C1": ("pred", "zero"), "C2": ("pred", names[0]), "C3": ("pred", names[1]),
        "C4": ("pred", "GT"), "C5": ("GT", "S0"), "C6": ("GT", names[0]),
    }

    scorer = ReconScorer(ctx, subjects, seeds)
    for cname, (gsrc, ssrc) in conditions.items():
        latents = {
            s: reconstruct_native_base_latent(
                gt_g if gsrc == "GT" else glob[s], gt_s if ssrc in ("GT", "zero") else spatial[ssrc][s], pos_mean,
                global_scale=1.0 if gsrc == "GT" else g_scale, spatial_scale=scales[ssrc],
            ) for s in subjects
        }
        scorer.score(cname, latents, {"global": gsrc, "spatial": ssrc, "spatial_scale": scales[ssrc]})
    macro, paired = scorer.macro, scorer.paired

    cand = {f"{c}_vs_C0": paired(c, "C0") for c in ("C2", "C3")}
    holm = holm_bonferroni_adjust({
        f"{c}|{k}": cand[c][k]["p_two_sided_boot"] for c in cand for k in ("convnext_2way", "dino_2way")
    })
    base = {
        "zero_sealed_access": True, "smoke": args.smoke, "subjects": subjects, "seeds": seeds, "candidates": names,
        "cohort_digest": digest(eval_ids), "calibration": calib,
        "decoder": {"g_frac": args.g_frac, "s_frac": args.s_frac, "strength": args.strength},
    }
    write_json(args.out_dir / "reconstruction_comparison.json", _json_safe(base | {
        "schema": "stage7_10_reconstruction_v1", "conditions": {c: macro[c] for c in ("C0", "C1", "C2", "C3")},
        "paired": cand | {f"{a}_vs_C1": paired(a, "C1") for a in ("C0", "C2", "C3")}, "holm_primary": holm,
        "parent_reference": PREREGISTRATION["parent"],
    }))
    write_json(args.out_dir / "partial_oracle_results.json", _json_safe(base | {
        "schema": "stage7_10_partial_oracle_v1", "diagnostic_only": True,
        "conditions": {c: macro[c] for c in ("C0", "C4", "C5", "C6")},
        "paired": {f"{a}_vs_{b}": paired(a, b) for a, b in (("C4", "C0"), ("C4", "C1"), ("C5", "C0"), ("C6", "C5"), ("C6", "C2"), ("C5", "C4"))},
    }))
    scorer.save_per_stimulus(args.out_dir / "recon_per_stimulus.npz")
    sem_path = args.out_dir / "semantic_audit.json"
    sem = json.loads(sem_path.read_text())
    sem["cohort_128"]["T4_eeg_dino_recon_clip_first"] = scorer.setup.score(scorer.clip["C0"])
    sem["T4_subjects_seeds"] = {"subjects": subjects, "seeds": seeds, "condition": "C0"}
    write_json(sem_path, _json_safe(sem))
    scorer.render(args.out_dir / "reconstruction_grid.jpg", ("GT", "C0", "C1", "C2", "C3"))
    scorer.render(args.out_dir / "partial_oracle_grid.jpg", ("GT", "C0", "C4", "C5", "C6"))


def run_confirm(ctx: Context) -> None:
    """dev_calib confirmation of one already-selected probe against the parent spatial head."""
    args = ctx.args
    reps = load_reps(ctx, "dev_calib")
    gt = ctx.dct_targets(ctx.split_ids["dev_calib"])
    mu = ctx.dct_targets(ctx.split_ids["readout_train"]).flatten(1).mean(0)
    base = evaluate(ctx, reps, s0_predictor, gt, mu)
    rec = torch.load(args.scratch / f"probes/{args.confirm_probe}.pt", weights_only=True)
    cand = evaluate(ctx, reps, predictor_from_record(rec, ctx.device), gt, mu)
    write_json(args.out_dir / "dev_calib_confirmation.json", _json_safe({
        "schema": "stage7_10_dev_calib_v1", "probe": args.confirm_probe, "S0": _public(base), "candidate": _public(cand),
        "paired": compare(cand, base),
    }))
    _log(f"dev_calib: S0 cos={base['first']['macro']['cosine']:.4f} {args.confirm_probe}={cand['first']['macro']['cosine']:.4f}")


def run_phases(ctx: Context, phases: Mapping[str, Callable[[Context], None]]) -> None:
    _log(f"splits: { {k: len(v) for k, v in ctx.split_ids.items()} } cohort={len(ctx.cohort)}")
    for name in ctx.args.phases:
        t0 = time.time()
        phases[name](ctx)
        gc.collect()
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()
        _log(f"phase {name} finished in {time.time() - t0:.0f}s")


PHASES = {"extract": extract, "semantic": run_semantic, "probes": run_probes, "recon": run_recon, "confirm": run_confirm}


def main() -> None:
    args = parse_args(PHASES, W / "stage7_10", Path("/tmp/stage7_10"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    run_phases(load_context(args), PHASES)


if __name__ == "__main__":
    main()
