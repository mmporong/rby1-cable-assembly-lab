from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from rby1_cable_assembly.layouts import generate_manifest, load_config, validate_config, write_manifest


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "task.json"


def test_all_height_combinations_are_partitioned_without_overlap():
    config = load_config(CONFIG)
    manifest = generate_manifest(config)
    splits = manifest["splits"]
    assert {key: len(value) for key, value in splits.items()} == config["split_counts"]
    cases = [case for group in splits.values() for case in group]
    assert len(cases) == len({case["case_id"] for case in cases}) == 9
    observed = {
        (case["layout"]["table_top_world_m"],
         case["layout"]["assembly_frame_origin_world_m"][2])
        for case in cases
    }
    assert len(observed) == 9
    assert {height[0] for height in observed} == set(config["sources"]["table_top_heights_m"])
    assert {height[1] for height in observed} == set(config["assembly"]["heights_m"])
    assert all(case["layout"]["plug_support_top_world_m"][2]
               == case["layout"]["adapter_support_top_world_m"][2]
               == case["layout"]["table_top_world_m"] for case in cases)


def test_seed_is_reproducible_and_does_not_modify_caller_configuration():
    config = load_config(CONFIG)
    before = deepcopy(config)
    first = generate_manifest(config)
    assert first == generate_manifest(config)
    changed = generate_manifest(config, seed=config["seed"] + 1)
    assert changed["splits"] != first["splits"]
    assert config == before
    assert first["physics_admitted"] is False
    assert first["ppo_trained"] is False
    assert all(case["status"] == "proposal_requires_ik_collision_and_physics_admission"
               for split in first["splits"].values() for case in split)


@pytest.mark.parametrize("mutation", [
    lambda c: c["sources"].update(table_top_heights_m=[0.7, 0.7]),
    lambda c: c["sources"].update(table_top_heights_m=[0.7, math.nan, 0.8]),
    lambda c: c["sources"].update(table_top_heights_m=[0.7, True, 0.8]),
    lambda c: c["sources"].update(adapter_xy_m=c["sources"]["plug_xy_m"]),
    lambda c: c["split_counts"].update(eval=5),
    lambda c: c.update(base_mode="mobile"),
    lambda c: c.update(cable_tail="fixed"),
    lambda c: c.update(seed=True),
    lambda c: c["cable_model"].update(total_length_m=0.01),
    lambda c: c["controller_contract"].update(whole_body_policy_learning=True),
    lambda c: c.update(mobile_base=True),
    lambda c: c["sources"].update(dynamic_support_motion=True),
    lambda c: c["assembly"].update(admitted=True),
    lambda c: c.update(schema_version=2.0),
    lambda c: c["controller_contract"].update(whole_body_policy_learning=0),
    lambda c: c["controller_contract"].update(ppo_action_dimension=6.0),
])
def test_unsupported_or_invalid_proposals_fail_closed(mutation):
    config = load_config(CONFIG)
    mutation(config)
    with pytest.raises(ValueError):
        validate_config(config)


def test_manifest_writer_preserves_existing_evidence(tmp_path):
    manifest = generate_manifest(load_config(CONFIG))
    target = tmp_path / "layouts.json"
    write_manifest(target, manifest)
    original = target.read_bytes()
    assert json.loads(original)["case_count"] == 9
    with pytest.raises(FileExistsError):
        write_manifest(target, manifest)
    assert target.read_bytes() == original


def test_cli_generates_proposals_without_isaac_or_ppo(tmp_path):
    output = tmp_path / "layouts.json"
    command = [sys.executable, "-m", "rby1_cable_assembly", "--config", str(CONFIG), "--output", str(output)]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == {"output": str(output), "cases": 9,
                                       "physics_admitted": False, "ppo_trained": False}
    data = json.loads(output.read_text())
    assert data["artifact_type"] == "layout_proposals_not_rollout_results"
    duplicate = subprocess.run(command, capture_output=True, text=True)
    assert duplicate.returncode != 0
    assert json.loads(output.read_text()) == data
