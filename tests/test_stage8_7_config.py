"""Stage 8.7: the runner uses the values that came with the plan."""

import copy
import json
from pathlib import Path

from mindseye.stage8_7_config import disagreements, load

ROOT = Path(__file__).resolve().parents[1]


def test_the_resolved_values_are_those_of_the_plan():
    cfg = load(ROOT / "configs/stage8_7.json", ROOT / "docs/STAGE8_7_PLAN.md")
    assert cfg["given"]["safety"]["allow_sealed"] is False


def test_a_changed_value_is_found():
    given, used = (json.loads((ROOT / f"configs/{n}.json").read_text()) for n in ("stage8_7", "stage8_7_resolved"))
    for change, name in ((lambda c: c["peak_lr"]["lora"].update(G=1.0), "rates G"), (lambda c: c["nod"]["inner_runs"].append(7), "NOD inner_runs"), (lambda c: c["train"]["epochs"].update(E1=5), "epochs")):
        other = copy.deepcopy(used)
        change(other)
        assert name in disagreements(given, other)
