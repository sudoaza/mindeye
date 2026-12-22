"""Stage 7.10A — THINGS semantic annotations from official metadata plus documented manual curation.

Sources (pinned by SHA-256): THINGS `_concepts-metadata_things.tsv`, THINGSplus
`category53_wide-format.tsv` and `_property-ratings.tsv` (OSF jum2f), and the NEMAR nm000232
`stimuli.tsv` for stimulus -> concept. Labels never come from CLIP or any other model.

Rules:
  - `""` means missing or ambiguous and is never a negative label.
  - A category flag is negative only when THINGSplus lists the concept in some other category
    (an explicit membership judgement) or when the image was inspected during curation.
  - `natural` / `manufactured` come from the 1-7 ratings: >= 5 positive, <= 3 negative, else blank.
  - `animate` = animal or human body; negative for plants and concepts rated as not living.
  - Cohort images that also show a person or hand have blank `animate` and `human_body`.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from mindseye.cache import sha256_file

SOURCE_SHA256: dict[str, str] = {
    "concepts-metadata_things.tsv": "3f05b6b748d1e1b685e15130d2487bff63f86e1f4da94a2a5d9e7dec073a48eb",
    "cat53_wide.tsv": "66d40b4aac45f3d7a986d242e6679bb83a44acb5a5b857f4147fc9e75c807900",
    "prop.tsv": "06c1209c0681f66b262bdf72105ab83556ca1f38c2b2eb9ce73b55a1136a4a30",
    "stimuli.tsv": "9669cd5ec4cb544e82e74c5fbd80b88e60197c30c663768dfc684aa112a55715",
}

FLAGS: tuple[str, ...] = (
    "animate", "animal", "human_body", "natural", "manufactured", "food", "vehicle", "tool", "plant",
)
CONCEPT_FIELDS: tuple[str, ...] = ("concept_id", "concept_name", "supercategory", *FLAGS, "annotation_source")
STIMULUS_FIELDS: tuple[str, ...] = ("stimulus_id", *CONCEPT_FIELDS)

# Official category -> mutually exclusive supercategory (names stay in THINGS vocabulary).
CATEGORY_GROUPS: dict[str, tuple[str, ...]] = {
    "animal": ("animal", "bird", "mammal", "insect", "farm animal", "sea animal"),
    "body part": ("body part",),
    "food": ("food", "breakfast food", "candy", "condiment", "dessert", "drink", "fruit", "vegetable", "seafood"),
    "plant": ("plant",),
    "clothing": (
        "clothing", "clothing accessory", "footwear", "headwear", "jewelry", "outerwear",
        "protective clothing", "women's clothing",
    ),
    "vehicle": ("vehicle", "watercraft"),
    "tool": ("tool", "garden tool", "hardware", "kitchen tool"),
    "construction equipment": ("construction equipment",),
    "container": ("container",),
    "electronic device": ("electronic device", "home appliance", "kitchen appliance"),
    "furniture": ("furniture",),
    "home decor": ("home decor",),
    "medical equipment": ("medical equipment",),
    "musical instrument": ("musical instrument",),
    "sports equipment": ("sports equipment",),
    "toy or game": ("toy", "game"),
    "office supply": ("office supply", "school supply"),
    "arts and crafts supply": ("arts and crafts supply",),
    "part of car": ("part of car",),
    "personal hygiene item": ("personal hygiene item",),
    "weapon": ("weapon",),
    "scientific equipment": ("scientific equipment",),
}
_GROUP_OF = {cat: g for g, cats in CATEGORY_GROUPS.items() for cat in cats}
_FLAG_CATEGORY = {
    "animal": "animal", "human_body": "body part", "food": "food", "vehicle": "vehicle", "tool": "tool",
    "plant": "plant",
}

# Curated from the 128 cohort images before any prediction was scored.
_LIVE_ANIMAL = {"supercategory": "animal", "food": ""}
COHORT_CURATION: dict[str, dict[str, Any]] = {
    "goat": _LIVE_ANIMAL, "pig": _LIVE_ANIMAL, "crayfish": _LIVE_ANIMAL,
    "coral": {"animate": ""}, "barnacle": {"animate": ""},
    "keyboard": {"supercategory": "electronic device"},  # image is a computer keyboard
    "leek": {"supercategory": "food"}, "vegetable": {"animate": 0, "plant": ""},
    "apple_tree": {"food": ""},
    "dresser": {"supercategory": "furniture"}, "icepick": {"supercategory": "tool"},
    "jackhammer": {"supercategory": "tool"}, "tweezers": {"supercategory": "tool"},
    "pen": {"supercategory": "office supply"}, "water_heater": {"supercategory": "electronic device"},
    "coffee": {"food": ""}, "mold2": {"animate": "", "plant": ""}, "firewood": {"plant": ""},
    "ski_lift": {"vehicle": ""}, "cement_mixer": {"vehicle": "", "tool": ""}, "pulley": {"tool": ""},
    "cutting_board": {"tool": ""}, "swizzle_stick": {"tool": ""}, "handcuff": {"tool": ""},
    "viewfinder": {"tool": ""}, "thermometer": {"tool": ""}, "wooden_leg": {"human_body": "", "animate": ""},
}
# Object images that also show a person, face or hand.
COHORT_PERSON_VISIBLE: frozenset[str] = frozenset({
    "blindfold", "handcuff", "headband", "swizzle_stick", "belt_buckle", "diving_board", "icepick",
    "jackhammer", "sandcastle", "braid", "corkboard", "deodorant", "gel", "hearing_aid", "contact_lens",
    "ski_lift", "watch", "whiteboard",
})


def _read_tsv(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(1 << 28)
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_official_tables(meta_dir: Path) -> dict[str, list[dict[str, str]]]:
    """Read the pinned official tables, refusing any file whose hash differs."""
    out = {}
    for name, expected in SOURCE_SHA256.items():
        path = Path(meta_dir) / name
        got = sha256_file(path)
        if got != expected:
            raise ValueError(f"{path}: sha256 {got} != pinned {expected}")
        out[name] = _read_tsv(path)
    return out


def concept_id_from_folder(folder: str) -> str:
    """`00076_baseball_glove` -> `baseball_glove` (the canonical THINGS uniqueID)."""
    return re.sub(r"^\d+_", "", str(folder))


def _rating_flag(value: float) -> int | str:
    return 1 if value >= 5.0 else 0 if value <= 3.0 else ""


def _single_group(categories: Sequence[str]) -> str:
    groups = {_GROUP_OF[c] for c in categories if c in _GROUP_OF}
    return groups.pop() if len(groups) == 1 else ""


def annotate_concept(
    concept_id: str,
    meta_row: Mapping[str, str],
    category_row: Mapping[str, str],
    rating_row: Mapping[str, str],
    *,
    inspected: bool = False,
) -> dict[str, Any]:
    """Annotate one concept; `inspected=True` applies the cohort image curation."""
    manual27 = [c.strip() for c in meta_row["Top-down Category (manual selection)"].split(",") if c.strip()]
    members53 = [c for c, v in category_row.items() if v == "1"]
    explicit = bool(manual27 or members53)
    out: dict[str, Any] = {
        "concept_id": concept_id,
        "concept_name": meta_row["Word"],
        "supercategory": _single_group(manual27) or ("" if manual27 else _single_group(members53)),
    }
    for flag, category in _FLAG_CATEGORY.items():
        out[flag] = 1 if category in members53 or category in manual27 else 0 if explicit or inspected else ""
    out["natural"] = _rating_flag(float(rating_row["property_natural_mean"]))
    out["manufactured"] = _rating_flag(float(rating_row["property_manmade_mean"]))
    not_living = float(rating_row["property_lives_mean"]) <= 3.0
    out["animate"] = 1 if 1 in (out["animal"], out["human_body"]) else 0 if out["plant"] == 1 or not_living else ""

    source = ["THINGS+THINGSplus"]
    if inspected:
        edits = dict(COHORT_CURATION.get(concept_id, {}))
        if concept_id in COHORT_PERSON_VISIBLE:
            edits |= {"animate": "", "human_body": ""}
            source.append("person_visible")
        out.update(edits)
        source.append("image_inspected")
        if edits:
            source.append("curated:" + "+".join(sorted(edits)))
    out["annotation_source"] = ";".join(source)
    return out


def build_annotations(
    tables: Mapping[str, Sequence[Mapping[str, str]]], cohort_ids: Sequence[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return `(cohort stimulus rows, all training-concept rows)`."""
    meta = {r["uniqueID"]: r for r in tables["concepts-metadata_things.tsv"]}
    cats = {r["uniqueID"]: r for r in tables["cat53_wide.tsv"]}
    ratings = {r["uniqueID"]: r for r in tables["prop.tsv"]}
    concept_of = {}
    for r in tables["stimuli.tsv"]:
        if r["stimulus_id"].startswith("stim-train"):
            folder = re.search(r'concept "([^"]+)"', r["description"])[1]
            concept_of[r["stimulus_id"]] = concept_id_from_folder(folder)
    unknown = set(concept_of.values()) - (meta.keys() & cats.keys())
    if unknown:
        raise ValueError(f"Concepts without official metadata: {sorted(unknown)[:10]}")

    nan_rating = {f"property_{k}_mean": "nan" for k in ("natural", "manmade", "lives")}

    def make(cid: str, inspected: bool) -> dict[str, Any]:
        return annotate_concept(cid, meta[cid], cats[cid], ratings.get(cid, nan_rating), inspected=inspected)

    cohort = [{"stimulus_id": i, **make(concept_of[i], True)} for i in cohort_ids]
    concepts = [make(c, False) for c in sorted(set(concept_of.values()))]
    return cohort, concepts


def write_annotation_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return sha256_file(path)


def read_annotation_csv(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    """Read frozen annotations; flags become `1`, `0` or `None` (missing/ambiguous)."""
    got = sha256_file(Path(path))
    if got != expected_sha256:
        raise ValueError(f"{path}: annotations changed after freeze ({got} != {expected_sha256})")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for f in FLAGS:
            r[f] = int(r[f]) if r[f] != "" else None
    return rows
