
import json

import pytest
from pydantic_ai import DeferredToolRequests
from pydantic_ai.messages import ToolCallPart

from dlens.agents._data_simulation import (
    format_approval_plan,
    format_dataset_plan,
    format_plan,
)
from dlens.schemas._dataset_plan import DatasetPlan
from dlens.schemas._simulation import SimConfig


def _approval_box(tool_name, args):
    """Build the approval box for a pending tool call."""
    requests = DeferredToolRequests(
        approvals=[ToolCallPart(tool_name, args)]
    )
    return format_approval_plan(requests, backend_name="mock")


def _dataset_box(
    kind="cdm",
    num_images=2,
    output_root=None,
    seed=None,
    plan_axion_mass=None,
    **class_values,
):
    """Build a dataset approval box with optional class-specific values."""
    spec = {
        "substructure_type": kind,
        "num_images": num_images,
        **class_values,
    }

    plan = DatasetPlan.model_validate(
        {
            "classes": [spec],
            "seed": seed,
            "axion_mass": plan_axion_mass,
        }
    )

    return format_dataset_plan(
        plan,
        backend_name="mock",
        output_root=output_root,
    )


def _class_line(box):
    """Return the class line from a dataset approval box."""
    return next(
        line.strip()
        for line in box.splitlines()
        if line.strip().startswith("- ")
    )


def test_approval_box_accepts_json_text_arguments():
    args = {
        "config": {
            "substructure_type": "cdm",
            "num_images": 4,
        }
    }

    dict_box = _approval_box("run_simulation", args)
    json_box = _approval_box("run_simulation", json.dumps(args))

    assert json_box == dict_box
    assert "CDM subhalos" in json_box


def test_exact_chunk_multiple_has_no_empty_extra_chunk():
    box = _dataset_box(
        num_images=200,
    )

    assert _class_line(box) == (
        "- cdm -> cdm: 200 images (2 chunks (2 x 100))"
    )


def test_dataset_box_shows_output_root():
    box = _dataset_box(output_root="data/train")

    assert "Output root:    data/train" in box


def test_dataset_box_omits_output_root_when_not_given():
    box = _dataset_box()

    assert "Output root:" not in box


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (7, "Seed:           7"),
        (None, "Seed:           unseeded"),
    ],
)
def test_dataset_box_shows_seed_or_unseeded(seed, expected):
    box = _dataset_box(seed=seed)

    assert expected in box


@pytest.mark.parametrize(
    ("kind", "plan_axion_mass", "class_values", "expected"),
    [
        pytest.param(
            "vortex",
            1e-23,
            {},
            "- vortex -> axion: 2 images (1 chunk (1 x 2)) "
            "[axion_mass=1e-23 eV, vortex_mass=3.00e+10]",
            id="vortex-uses-plan-axion-mass",
        ),
        pytest.param(
            "no_sub",
            1e-23,
            {},
            "- no_sub -> no_sub: 2 images (1 chunk (1 x 2))",
            id="non-vortex-does-not-show-vortex-masses",
        ),
        pytest.param(
            "vortex",
            None,
            {"axion_mass": 1e-23, "vortex_mass": 1e10},
            "- vortex -> axion: 2 images (1 chunk (1 x 2)) "
            "[axion_mass=1e-23 eV, vortex_mass=1.00e+10]",
            id="class-vortex-mass-override",
        ),
        pytest.param(
            "cdm",
            None,
            {"halo_mass": 5e12},
            "- cdm -> cdm: 2 images (1 chunk (1 x 2)) "
            "[halo_mass=5.00e+12]",
            id="class-halo-mass-override",
        ),
        pytest.param(
            "cdm",
            None,
            {"z_halo": 0.4},
            "- cdm -> cdm: 2 images (1 chunk (1 x 2)) "
            "[z=(0.4->1.0)]",
            id="class-halo-redshift-and-plan-source-fallback",
        ),
        pytest.param(
            "cdm",
            None,
            {"z_source": 2.0},
            "- cdm -> cdm: 2 images (1 chunk (1 x 2)) "
            "[z=(0.5->2.0)]",
            id="class-source-redshift-and-plan-halo-fallback",
        ),
    ],
)
def test_dataset_class_line_shows_correct_physics_values(
    kind,
    plan_axion_mass,
    class_values,
    expected,
):
    box = _dataset_box(
        kind=kind,
        plan_axion_mass=plan_axion_mass,
        **class_values,
    )

    assert _class_line(box) == expected


def test_single_cdm_plan_does_not_show_vortex_axion_note():
    cfg = SimConfig(
        substructure_type="cdm",
        axion_mass=1e-26,
    )

    box = format_plan(cfg)

    assert "Note:" not in box
