"""Per-image axion masses drawn from ``axion_mass_range`` (#1109)."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from dlens.agents._data_simulation import format_dataset_plan, format_plan
from dlens.schemas import (
    ChunkRecord,
    DatasetClassSpec,
    DatasetPlan,
    SimConfig,
    SimOutput,
    SubstructureType,
)
from dlens.tools._dataset_plan import (
    CHUNK_AXION_MASS_SEED_RULE,
    execute_dataset_plan,
    resume_dataset_plan,
)
from dlens.tools._sandbox import ExecResult
from dlens.tools._sim_backends import (
    AXION_MASS_SEED_RULE,
    DeepLensBackend,
    DeepLensDockerBackend,
    axion_masses_for,
    draw_axion_masses,
)
from dlens.tools._sim_runner import execute_simulation

VORTEX = SubstructureType.VORTEX
NO_SUB = SubstructureType.NO_SUBSTRUCTURE
CDM = SubstructureType.CDM
RECIPE = (1e-24, 1e-22)

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "sandbox" / "render_deeplense.py"
_SPEC = importlib.util.spec_from_file_location("render_deeplense_1109", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
render_deeplense = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(render_deeplense)


class _FakeDeepLens:
    """Stand-in for ``deeplense.lens.DeepLens`` that uses the global RNG like the real one.

    As in DeepLenseSim, ``make_vortex`` draws one random angle whatever the axion
    mass is, so the image shows whether the render's random numbers moved.
    """

    masses: list = []

    def __init__(self, **kwargs):
        self.masses.append(kwargs.get("axion_mass"))
        self.angle = 0.0

    def make_single_halo(self, halo_mass):
        pass

    def make_no_sub(self):
        pass

    def make_old_cdm(self):
        pass

    def make_vortex(self, vortex_mass):
        self.angle = np.random.random()

    def make_source_light(self):
        pass

    def simple_sim(self):
        self.image_real = np.full((150, 150), self.angle + np.random.random())


@pytest.fixture
def fake_deeplense(monkeypatch):
    """Install the fake as ``deeplense.lens``; returns the masses it was built with."""
    monkeypatch.setattr(_FakeDeepLens, "masses", [])
    lens = types.ModuleType("deeplense.lens")
    lens.DeepLens = _FakeDeepLens
    monkeypatch.setitem(sys.modules, "deeplense", types.ModuleType("deeplense"))
    monkeypatch.setitem(sys.modules, "deeplense.lens", lens)
    return _FakeDeepLens.masses


def _vortex(**overrides) -> SimConfig:
    fields = {"substructure_type": VORTEX, "num_images": 4, "axion_mass_range": RECIPE}
    fields.update(overrides)
    return SimConfig(**fields)


# --- Schema -------------------------------------------------------------------


def test_default_output_has_no_new_fields():
    cfg = SimConfig(substructure_type=VORTEX, axion_mass=1e-23)
    plan = DatasetPlan(
        classes=[DatasetClassSpec(substructure_type=VORTEX, num_images=3)], axion_mass=1e-23
    )
    out = SimOutput(
        run_id="r", config=cfg, num_generated=1, image_shape=(2, 2),
        pixel_value_range=(0.0, 1.0), timestamp="t", output_dir="d", filenames=["a.npy"],
    )
    chunk = ChunkRecord(
        chunk_index=0, substructure_type=VORTEX, class_name="axion",
        start_index=0, requested_count=1,
    )
    for dumped in (cfg.model_dump(), plan.model_dump(), out.model_dump(), chunk.model_dump()):
        text = json.dumps(dumped, default=str)
        assert "axion_mass_range" not in text
        assert "axion_masses" not in text


@pytest.mark.parametrize(
    "bad",
    [
        (True, 1e-22),
        (1e-24, False),
        (1e-22, 1e-24),
        (1e-23, 1e-23),
        (0, 1e-22),
        (-1e-24, 1e-22),
        (1e-24, math.inf),
        (math.nan, 1e-22),
        (1e-24,),
        (1e-24, 1e-23, 1e-22),
    ],
)
def test_invalid_range_is_refused(bad):
    with pytest.raises(ValidationError, match="axion_mass_range"):
        _vortex(axion_mass_range=bad)


@pytest.mark.parametrize("sub", [NO_SUB, CDM, VORTEX])
def test_range_with_fixed_mass_is_refused_for_every_class(sub):
    with pytest.raises(ValidationError, match="not both"):
        SimConfig(substructure_type=sub, axion_mass=1e-23, axion_mass_range=RECIPE)


def test_vortex_still_needs_a_mass_or_a_range():
    with pytest.raises(ValidationError, match="axion_mass is required"):
        SimConfig(substructure_type=VORTEX)


def test_plan_and_class_refuse_both():
    with pytest.raises(ValidationError, match="not both"):
        DatasetPlan(
            classes=[DatasetClassSpec(substructure_type=NO_SUB, num_images=1)],
            axion_mass=1e-23,
            axion_mass_range=RECIPE,
        )
    with pytest.raises(ValidationError, match="not both"):
        DatasetClassSpec(
            substructure_type=VORTEX, num_images=1, axion_mass=1e-23, axion_mass_range=RECIPE
        )


def test_class_setting_replaces_the_plans_in_both_directions():
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=VORTEX, num_images=1, axion_mass=1e-23),
            DatasetClassSpec(
                substructure_type=VORTEX, num_images=1, class_name="axion_wide",
                axion_mass_range=(1e-24, 1e-23),
            ),
            DatasetClassSpec(substructure_type=VORTEX, num_images=1, class_name="axion_plan"),
        ],
        axion_mass_range=RECIPE,
    )
    fixed, ranged, default = (plan.to_sim_config(spec, num_images=1) for spec in plan.classes)
    assert (fixed.axion_mass, fixed.axion_mass_range) == (1e-23, None)
    assert (ranged.axion_mass, ranged.axion_mass_range) == (None, (1e-24, 1e-23))
    assert (default.axion_mass, default.axion_mass_range) == (None, RECIPE)

    plan = DatasetPlan(
        classes=[DatasetClassSpec(substructure_type=VORTEX, num_images=1, axion_mass_range=RECIPE)],
        axion_mass=1e-23,
    )
    cfg = plan.to_sim_config(plan.classes[0], num_images=1)
    assert (cfg.axion_mass, cfg.axion_mass_range) == (None, RECIPE)


def test_plan_range_is_allowed_on_non_vortex_classes():
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=NO_SUB, num_images=1),
            DatasetClassSpec(substructure_type=CDM, num_images=1),
        ],
        axion_mass_range=RECIPE,
    )
    assert all(axion_masses_for(plan.to_sim_config(s, num_images=1), 0) is None for s in plan.classes)


@pytest.mark.parametrize("model", [SimConfig, DatasetPlan, DatasetClassSpec])
def test_tool_schema_is_a_plain_two_number_array(model):
    schema = json.dumps(model.model_json_schema())
    field = model.model_json_schema()["properties"]["axion_mass_range"]
    array = next(s for s in field["anyOf"] if s.get("type") == "array")
    assert array["minItems"] == array["maxItems"] == 2
    assert array["items"]["type"] == "number"
    assert "prefixItems" not in schema
    assert "leave axion_mass empty" in field["description"]


# --- Drawing the masses -------------------------------------------------------


def test_masses_depend_only_on_seed_and_index():
    ten = draw_axion_masses(RECIPE, 10, seed=7)
    assert draw_axion_masses(RECIPE, 3, seed=7) == ten[:3]
    assert draw_axion_masses(RECIPE, 10, seed=7) == ten
    assert draw_axion_masses(RECIPE, 10, seed=8) != ten
    assert len(set(ten)) == 10
    assert all(RECIPE[0] <= m <= RECIPE[1] for m in ten)


def test_masses_are_log_uniform():
    masses = np.log10(draw_axion_masses(RECIPE, 4000, seed=1))
    counts, _ = np.histogram(masses, bins=[-24, -23.5, -23, -22.5, -22])
    assert counts.min() > 900  # about 1000 in each quarter of the log range


@pytest.mark.parametrize("seed", [None, 3])
def test_drawing_masses_leaves_the_global_rng_alone(seed):
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    draw_axion_masses(RECIPE, 5, seed=seed)
    assert np.random.random() == expected


def test_the_recorded_rule_reproduces_a_mass():
    # seed.json and the manifest must describe the draw the code actually makes.
    rule = AXION_MASS_SEED_RULE.removeprefix("axion_mass = ")
    names = {"numpy": np, "log10": math.log10, "seed": 7, "index": 1, "lo": RECIPE[0], "hi": RECIPE[1]}
    assert eval(rule, names) == draw_axion_masses(RECIPE, 2, seed=7)[1]


def test_masses_only_for_a_vortex_with_a_range():
    assert axion_masses_for(SimConfig(substructure_type=VORTEX, axion_mass=1e-23), 0) is None
    assert axion_masses_for(SimConfig(substructure_type=CDM, axion_mass_range=RECIPE), 0) is None
    assert axion_masses_for(_vortex(), 5) == draw_axion_masses(RECIPE, 4, seed=5)


# --- Rendering ----------------------------------------------------------------


def test_each_image_uses_its_own_mass(fake_deeplense):
    masses = draw_axion_masses(RECIPE, 4, seed=7)
    DeepLensBackend().generate(_vortex(), seed=7, axion_masses=masses)
    assert fake_deeplense == masses


def test_range_image_equals_fixed_mass_image_with_the_same_seed(fake_deeplense):
    masses = draw_axion_masses(RECIPE, 4, seed=7)
    ranged = DeepLensBackend().generate(_vortex(), seed=7, axion_masses=masses)
    for i, mass in enumerate(masses):
        fixed = DeepLensBackend().generate(
            SimConfig(substructure_type=VORTEX, num_images=i + 1, axion_mass=mass), seed=7
        )
        np.testing.assert_array_equal(ranged[i], fixed[i])
        assert fake_deeplense[-1] == mass


@pytest.mark.parametrize(
    ("cfg", "masses", "match"),
    [
        (_vortex(), None, "pass axion_masses"),
        (_vortex(), [1e-23] * 3, "3 values for 4 images"),
        (_vortex(), [1e-23, 1e-23, -1.0, 1e-23], "finite and > 0"),
        (_vortex(), [1e-23, True, 1e-23, 1e-23], "finite and > 0"),
        (SimConfig(substructure_type=VORTEX, num_images=1, axion_mass=1e-23), [1e-23], "fixed"),
    ],
)
def test_backend_refuses_bad_masses(fake_deeplense, cfg, masses, match):
    with pytest.raises(ValueError, match=match):
        DeepLensBackend().generate(cfg, seed=1, axion_masses=masses)
    assert fake_deeplense == []  # refused before anything is rendered


def _payload(cfg: SimConfig, **extra) -> dict:
    return {**cfg.model_dump(mode="json"), **extra}


def test_container_renderer_matches_the_host_backend(fake_deeplense):
    masses = draw_axion_masses(RECIPE, 4, seed=9)
    host = DeepLensBackend().generate(_vortex(), seed=9, axion_masses=masses)
    fake_deeplense.clear()
    stack = render_deeplense.render_stack(_payload(_vortex(), seed=9, axion_masses=masses))
    assert fake_deeplense == masses
    np.testing.assert_array_equal(stack, np.stack(host))


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({}, "axion_masses is missing"),
        ({"axion_masses": [1e-23] * 3}, "list of 4 values"),
        ({"axion_masses": [1e-23, 1e-23, math.inf, 1e-23]}, "finite and > 0"),
        ({"axion_masses": [1e-23, 1e-23, False, 1e-23]}, "finite and > 0"),
        ({"axion_masses": [1e-23] * 4, "axion_mass": 1e-23}, "fixed"),
    ],
)
def test_container_renderer_refuses_bad_masses(fake_deeplense, extra, match):
    with pytest.raises(ValueError, match=match):
        render_deeplense.render_stack(_payload(_vortex(), seed=1, **extra))


class _RecordingSandbox:
    def __init__(self, num_images: int):
        self.num_images = num_images
        self.payloads: list[dict] = []

    def run_script(self, *_args, input_json: str, **_kwargs) -> ExecResult:
        self.payloads.append(json.loads(input_json))
        buf = io.BytesIO()
        np.save(buf, np.zeros((self.num_images, 150, 150)), allow_pickle=False)
        return ExecResult(ok=True, output=buf.getvalue())


def test_docker_payload_sends_the_masses_and_no_fixed_mass(tmp_path):
    sandbox = _RecordingSandbox(4)
    out = execute_simulation(
        _vortex(), backend=DeepLensDockerBackend(sandbox=sandbox),
        output_root=tmp_path, seed=9, make_preview=False,
    )
    payload = sandbox.payloads[0]
    assert payload["axion_mass"] is None  # an older renderer stops instead of using one mass
    assert payload["axion_masses"] == draw_axion_masses(RECIPE, 4, seed=9)
    assert list(out.axion_masses.values()) == payload["axion_masses"]


def test_docker_payload_unchanged_for_a_fixed_mass(tmp_path):
    sandbox = _RecordingSandbox(2)
    cfg = SimConfig(substructure_type=VORTEX, num_images=2, axion_mass=1e-23)
    execute_simulation(
        cfg, backend=DeepLensDockerBackend(sandbox=sandbox),
        output_root=tmp_path, seed=9, make_preview=False,
    )
    assert sandbox.payloads[0] == {**cfg.model_dump(mode="json"), "seed": 9}


# --- Single runs --------------------------------------------------------------


@pytest.mark.parametrize("seed", [None, 4])
def test_run_records_the_masses_it_rendered(fake_deeplense, tmp_path, seed):
    out = execute_simulation(
        _vortex(), backend=DeepLensBackend(), output_root=tmp_path, seed=seed, make_preview=False
    )
    run_dir = Path(out.output_dir)
    meta = json.loads((run_dir / "metadata.json").read_text())
    assert list(meta["axion_masses"]) == out.filenames
    assert list(meta["axion_masses"].values()) == fake_deeplense
    assert meta["config"]["axion_mass_range"] == list(RECIPE)
    if seed is None:
        assert not (run_dir / "seed.json").exists()
    else:
        assert fake_deeplense == draw_axion_masses(RECIPE, 4, seed=seed)
        seed_info = json.loads((run_dir / "seed.json").read_text())
        assert seed_info["axion_mass_seed"] == AXION_MASS_SEED_RULE


def test_fixed_mass_run_writes_the_same_files_as_before(fake_deeplense, tmp_path):
    cfg = SimConfig(substructure_type=VORTEX, num_images=2, axion_mass=1e-23)
    out = execute_simulation(
        cfg, backend=DeepLensBackend(), output_root=tmp_path, seed=4, make_preview=False
    )
    run_dir = Path(out.output_dir)
    meta = json.loads((run_dir / "metadata.json").read_text())
    assert "axion_masses" not in meta
    assert "axion_mass_range" not in meta["config"]
    assert set(json.loads((run_dir / "seed.json").read_text())) == {"seed", "image_seed"}
    assert fake_deeplense == [1e-23, 1e-23]


class _BackendWithoutMasses:
    """A custom backend written against the signature before #1109."""

    name = "custom"

    def generate(self, config, *, seed=None):
        return [np.zeros((150, 150)) for _ in range(config.num_images)]


def test_custom_backend_without_the_keyword(tmp_path):
    fixed = SimConfig(substructure_type=VORTEX, num_images=2, axion_mass=1e-23)
    execute_simulation(fixed, backend=_BackendWithoutMasses(), output_root=tmp_path, make_preview=False)
    with pytest.raises(TypeError, match="axion_masses"):
        execute_simulation(
            _vortex(), backend=_BackendWithoutMasses(), output_root=tmp_path, make_preview=False
        )


# --- Dataset plans ------------------------------------------------------------


def _ranged_plan(seed: int | None = 11) -> DatasetPlan:
    return DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=NO_SUB, num_images=3),
            DatasetClassSpec(substructure_type=VORTEX, num_images=5),
        ],
        axion_mass_range=RECIPE,
        max_chunk_size=2,
        seed=seed,
    )


def test_plan_records_masses_for_vortex_chunks_only(fake_deeplense, tmp_path):
    manifest = execute_dataset_plan(_ranged_plan(), backend=DeepLensBackend(), output_root=tmp_path)
    assert manifest.axion_mass_seed_rule == CHUNK_AXION_MASS_SEED_RULE
    recorded: list[float] = []
    for chunk in manifest.chunks:
        if chunk.substructure_type == NO_SUB:
            assert chunk.axion_masses is None
        else:
            assert list(chunk.axion_masses) == chunk.filenames
            assert list(chunk.axion_masses.values()) == draw_axion_masses(
                RECIPE, chunk.requested_count, seed=chunk.seed
            )
            recorded += chunk.axion_masses.values()
    assert len(recorded) == 5
    assert [m for m in fake_deeplense if m is not None] == recorded

    on_disk = json.loads((Path(manifest.output_dir) / "manifest.json").read_text())
    assert on_disk["plan"]["axion_mass_range"] == list(RECIPE)


def test_fixed_mass_plan_manifest_has_no_new_keys(fake_deeplense, tmp_path):
    plan = DatasetPlan(
        classes=[DatasetClassSpec(substructure_type=VORTEX, num_images=2)], axion_mass=1e-23, seed=1
    )
    manifest = execute_dataset_plan(plan, backend=DeepLensBackend(), output_root=tmp_path)
    text = (Path(manifest.output_dir) / "manifest.json").read_text()
    for key in ("axion_mass_range", "axion_masses", "axion_mass_seed_rule"):
        assert key not in text


def test_resume_rerenders_a_chunk_without_its_masses(fake_deeplense, tmp_path):
    manifest = execute_dataset_plan(_ranged_plan(), backend=DeepLensBackend(), output_root=tmp_path)
    path = Path(manifest.output_dir) / "manifest.json"
    data = json.loads(path.read_text())
    vortex_chunk = next(c for c in data["chunks"] if c["substructure_type"] == "vortex")
    expected = vortex_chunk.pop("axion_masses")
    path.write_text(json.dumps(data))

    fake_deeplense.clear()
    resumed = resume_dataset_plan(path, backend=DeepLensBackend())
    chunk = resumed.chunks[vortex_chunk["chunk_index"]]
    assert chunk.axion_masses == expected  # seeded, so the same masses again
    assert fake_deeplense == list(expected.values())  # only that chunk was rendered


# --- Approval boxes -----------------------------------------------------------


def test_simulation_box_shows_the_range():
    box = format_plan(_vortex())
    assert "axion_mass=log-uniform [1e-24, 1e-22] eV per image" in box
    assert "None" not in box
    assert "Note:" not in box


def test_simulation_box_notes_both_ends_and_z_halo():
    box = format_plan(_vortex(axion_mass_range=(1e-25, 1e-21), z_halo=0.4))
    assert "axion_mass_range starts at 1e-25 eV, below the DeepLenseSim range" in box
    assert "axion_mass_range ends at 1e-21 eV, above the DeepLenseSim range" in box
    assert "z_halo=0.4" in box


def test_simulation_box_z_halo_note_in_range_mode():
    box = format_plan(_vortex(z_halo=0.4))
    assert box.count("Note:") == 1
    assert "z_halo=0.4" in box


def test_dataset_box_shows_the_range_and_notes():
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=NO_SUB, num_images=2),
            DatasetClassSpec(substructure_type=VORTEX, num_images=2, z_halo=0.4),
        ],
        axion_mass_range=(1e-25, 1e-22),
    )
    box = format_dataset_plan(plan)
    assert "axion_mass=log-uniform [1e-25, 1e-22] eV per image, vortex_mass=3.00e+10" in box
    assert "axion_mass_range starts at 1e-25 eV" in box
    assert "ends at" not in box
    assert "z_halo=0.4" in box
    no_sub_line = next(line for line in box.splitlines() if "- no_sub" in line)
    assert "axion_mass" not in no_sub_line
