"""Stage 8.7 — the resolved configuration of the runner, and proof that it says the same as the defaults that came with the plan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from mindseye.cache import sha256_file

GROUPS = {"queries": "extra_queries", "adapter": "adapter", "attention": "projection", "projection": "projection", "ridge": "ridge", "lora": "lora", "raw_confidence": "raw_and_confidence", "u": "residual", "d": "residual", "edges": "edges"}


def disagreements(given: Mapping[str, Any], used: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Every value that both files hold and that differs, as `name: (given, used)`."""
    p, t, n, s, d, m, o, e = (given[k] for k in ("parent", "things", "nod", "stream", "direct", "model", "optim", "evaluation"))
    P, T, N, S, B, M, R, H = (used[k] for k in ("parents", "things", "nod", "stream", "B", "model", "train", "H"))
    ends = [sum(d["nod_blocks"][: k + 1]) for k in range(len(d["nod_blocks"]))]
    pairs = {
        "base commit": (given["base_commit"], used["base_commit"]), "E86": ((p["file"], p["sha256"]), (P["E86"]["file"], P["E86"]["sha256"])), "8.6 split": (p["split_sha256"], P["split_digest_8_6"]),
        "seeds": (given["seeds"]["train"], used["seeds"]), "primary seed": (given["seeds"]["primary"], used["deploy_seed"]), "render seeds": (given["seeds"]["render"], H["render_seeds"]),
        "THINGS participants": (t["subjects"], T["subjects"]), "THINGS roles": (t["fit_roles"], T["roles"]), "timings": (dict(zip(map(str, t["direct_train_ms"]), t["train_probabilities"])), T["train_ages_ms"]),
        "center": (t["center_ms"], T["stream_age_ms"]), "off-center": (t["offcenter_ms"], T["off_center_ms"]), "stress": (t["stress_ms"], T["stress_ms"]), "near": ((t["near_ms"], t["secondary_near_ms"]), (T["stream_tolerance_ms"], T["secondary_tolerance_ms"])),
        "THINGS guard": (t["response_guard_ms"], S["things_response_ms"]), "NOD participants": (n["subject_stages"][-1], N["subjects"]),
        "NOD fit runs": (n["fit_runs"], [r for r in N["development_runs"] if r not in N["inner_runs"] + N["calibration_runs"]]),
        **{f"NOD {k}": (n[k], N[k]) for k in ("inner_runs", "calibration_runs", "outer_runs", "closed_runs")}, "NOD excluded": ([[a, r] for a, v in n["exclude"].items() for r in v], N["excluded"]),
        "NOD guard": (n["response_guard_ms"], S["nod_excluded_response_ms"]), "NOD active": (n["active_inclusive_ms"], N["active_ms"]), "NOD late": (n["late_start_ms"], N["late_ms"][0]),
        "NOD pair": ((n["primary_endpoints_ms"], n["tolerance_ms"]), (N["pair_ms"], N["pair_tolerance_ms"])),
        "stream": ([s[k] for k in ("eeg_hz", "channels", "channel_samples", "fresh_samples", "robust_scale_s")] + [1000 * s["history_min_s"]], [S[k] for k in ("hz", "channels", "window", "stride", "scaler_s", "history_ms")]),
        "phases": ((s["inner_phases_ms"], s["all_phases_ms"], s["all_phases_ms"]), (S["inner_phases_ms"], S["train_phases_ms"], S["replay_phases_ms"])), "lanes": ((s["lanes_per_dataset"], s["tbptt_ticks"]), (R["lanes"], R["ticks"])),
        "B": ((d["batch_ids"], d["query_comparison"], d["b2_blocks"], d["b1_equal_budget_old_pool_epochs"], d["b1_extra_epochs"]), (B["batch"], B["B2"]["queries"], B["B2"]["blocks"], B["B1"]["epochs"], B["B1"]["extra_epochs"])),
        "C blocks": (ends, [v[1] for v in used["C"]["epochs"].values()]),
        "simple policies": ([given["simple"][k] for k in ("means_ticks", "ema_history", "fir_taps", "fir_updates", "fir_lr")], [used["D"][k] for k in ("windows", "ema", "taps", "tap_updates", "tap_lr")]),
        "raw": ((m["raw"]["patches"], m["raw"]["width"]), (M["raw"]["blocks"], M["raw"]["width"])), "reliability": ((m["reliability"]["layers"], m["reliability"]["adaptive_history_cap"]), (M["gate_mlp"], M["history_max"])),
        "U": ([m["u"][k] for k in ("width", "blocks", "heads", "steps", "cap_fraction")], [M["U"][k] for k in ("width", "blocks", "heads", "steps", "cap")]),
        "D": ([m["d"][k] for k in ("width", "blocks", "heads", "steps", "cap_fraction", "cap_fraction")], [M["D"][k] for k in ("width", "blocks", "heads", "steps", "cap_global", "cap_spatial")]),
        "flow": ([m["flow"][k] for k in ("dropout", "edge_dropout", "all_history_dropout", "self_logit", "descending_logit")], [M[k] for k in ("dropout", "edge_dropout", "history_dropout", "self_logit", "descending_logit")]),
        "renderer": ([m["renderer"][k] for k in ("steps", "strength", "persistence_max_choices", "global_gain", "spatial_gain")], [M["I"]["steps"], M["I"]["strength"], M["I"]["rho"], *M["gains"]]),
        "optimizer": ([o[k] for k in ("weight_decay", "warmup_fraction", "group_norm_clip", "lora_norm_clip")], [R[k] for k in ("weight_decay", "warmup", "clip", "clip_lora")]),
        "epochs": ({k.replace("_", "-"): v for k, v in o["max_epochs"].items() if k != "E2_image_parity"}, R["epochs"]),
        **{f"rates {a}": (dict(zip(o["lr_columns"], o["peak_lr"][a])), {k: used["peak_lr"][g].get(b, 0) for k, g in GROUPS.items()}) for a, b in (("B2", "B2"), ("B1_C", "B1C"), ("E_F", "EF"), ("G", "G"))},
        "evaluation": ([e["bootstrap_draws"], e["temporal_gain_pp"], e["diffusion_gain_pp"], e["image_feedback_gain_pp"], e["image_gate"]["offcenter_gain_pp"], e["live"]["p95_below_ms"], e["blind"]["max_identities"], e["baseline_early_nod_id"]],
                       [H["bootstrap"], *(round(100 * H[k], 9) for k in ("temporal_gain", "diffusion_gain", "feedback_gain", "image_gain")), H["latency_p95_ms"], H["blind_identities"], used["C"]["early_id_goal"]])}
    plain = lambda v: json.loads(json.dumps(v))  # noqa: E731
    return {k: (a, b) for k, (a, b) in pairs.items() if plain(a) != plain(b)}


def load(path: Path, plan: Path) -> dict[str, Any]:
    """The resolved values next to `path`, together with the given defaults under `given`. Any disagreement stops the run."""
    given, used = json.loads(path.read_text()), json.loads(path.with_name(f"{path.stem}_resolved.json").read_text())
    if used["plan_sha256"] != sha256_file(plan) or used["defaults_sha256"] != sha256_file(path):
        raise ValueError("the resolved configuration belongs to another plan or to other defaults")
    if bad := disagreements(given, used):
        raise ValueError(f"the resolved configuration differs from the defaults of the plan: {bad}")
    return used | {"given": given}


__all__ = ["disagreements", "load"]
