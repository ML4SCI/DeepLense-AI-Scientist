"""AST-based verification that generated code used the validated parameters."""

from __future__ import annotations

import asyncio
import copy

import pytest

from dlens.agents._param_extraction import ParamExtractionAgent
from dlens.agents._scripted_codegen import make_scripted_codegen_model
from dlens.agents._scripted_param_extraction import (
    GOOD_PARAMS,
    make_scripted_extraction_model,
    render_offline_program,
)
from dlens.agents._simulation_codegen import SimulationCodegenAgent
from dlens.agents._two_stage_codegen import TwoStageSimulationAgent
from dlens.schemas._codegen import SimSpec
from dlens.schemas._lens_params import LensParameterSet
from dlens.tools._code_param_check import compare_code_to_params
from dlens.tools._sandbox import LocalSandbox

_PARAMS = LensParameterSet.model_validate(GOOD_PARAMS)
_MATCHING_PROGRAM = render_offline_program(GOOD_PARAMS)


def test_exact_match_passes():
    comp = compare_code_to_params(_MATCHING_PROGRAM, _PARAMS)
    assert comp.passed, comp.messages
    assert not comp.diverged and not comp.missing and not comp.unresolved
    assert "kwargs_lens[0].theta_E" in comp.matched
    assert "numPix" in comp.matched and "psf_fwhm" in comp.matched


def test_diverged_field_reports_both_values():
    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_lens"] = [dict(tampered["kwargs_lens"][0], theta_E=2.5)]
    comp = compare_code_to_params(render_offline_program(tampered), _PARAMS)
    assert not comp.passed
    d = {c.field: c for c in comp.diverged}
    assert "kwargs_lens[0].theta_E" in d
    assert d["kwargs_lens[0].theta_E"].expected == 1.0
    assert d["kwargs_lens[0].theta_E"].actual == 2.5
    assert any("theta_E" in m and "validated value" in m for m in comp.messages)


def test_missing_block_reported():
    # No kwargs_lens assignment and no PSF call anywhere in the script.
    program = "\n".join(
        line for line in _MATCHING_PROGRAM.splitlines()
        if not line.startswith(("kwargs_lens", "def PSF", "    return kwargs", "psf_class"))
    ) + "\n"
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert "kwargs_lens" in comp.missing
    assert "psf_fwhm" in comp.missing
    assert any("not found in the script" in m for m in comp.messages)


def test_unresolved_value_does_not_silently_pass():
    program = _MATCHING_PROGRAM.replace(
        "kwargs_lens = [{'theta_E': 1.0,",
        "theta_E = compute_einstein_radius()\nkwargs_lens = [{'theta_E': theta_E,",
    )
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert "kwargs_lens[0].theta_E" in comp.unresolved
    assert "kwargs_lens[0].theta_E" not in [c.field for c in comp.diverged]
    assert any("cannot be verified" in m for m in comp.messages)


def test_resolution_through_names_and_expressions():
    # Values via symbol references, unary minus, and constant folding must all
    # resolve — these are idioms gpt-5.2 actually produces.
    program = (
        "numPix = 64\n"
        "deltaPix = 0.08\n"
        "t_exp = 5400.0\n"
        "kwargs_data = data_configure_simple(numPix, deltaPix, "
        "exposure_time=t_exp, background_rms=1e-2)\n"
        "lens_model_list = ['SIE']\n"
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, "
        "'center_x': 0.0, 'center_y': 0.0}]\n"
        "source_model_list = ['SERSIC_ELLIPSE']\n"
        "kwargs_source = [{'amp': 12.0, 'R_sersic': 0.3, 'n_sersic': 1.5, "
        "'e1': 0.1, 'e2': -0.0, 'center_x': 0.05, 'center_y': 0.05}]\n"
        "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)\n"
    )
    comp = compare_code_to_params(program, _PARAMS)
    assert comp.passed, comp.messages
    assert "exposure_time" in comp.matched and "background_rms" in comp.matched


def test_resolution_through_dict_subscripts():
    # Live gpt-5.2 idiom: literals routed through a kwargs dict, then
    # subscripted at the call site. Must resolve, not report unresolved.
    program = (
        "numPix = 64\n"
        "deltaPix = 0.08\n"
        "cfg = {'exposure_time': 5400.0, 'background_rms': 0.01, 'fwhm': 0.15}\n"
        "kwargs_data = data_configure_simple(numPix, deltaPix, "
        "exposure_time=cfg['exposure_time'], background_rms=cfg['background_rms'])\n"
        "lens_model_list = ['SIE']\n"
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, "
        "'center_x': 0.0, 'center_y': 0.0}]\n"
        "source_model_list = ['SERSIC_ELLIPSE']\n"
        "kwargs_source = [{'amp': 12.0, 'R_sersic': 0.3, 'n_sersic': 1.5, "
        "'e1': 0.1, 'e2': -0.0, 'center_x': 0.05, 'center_y': 0.05}]\n"
        "psf_class = PSF(psf_type='GAUSSIAN', fwhm=cfg['fwhm'], pixel_size=deltaPix)\n"
    )
    comp = compare_code_to_params(program, _PARAMS)
    assert comp.passed, comp.messages
    assert not comp.unresolved
    for f in ("exposure_time", "background_rms", "psf_fwhm"):
        assert f in comp.matched


def test_two_stage_regenerates_on_divergence():
    # First codegen pass embeds a wrong theta_E; the AST diff must trigger a
    # second pass, which then matches.
    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_lens"] = [dict(tampered["kwargs_lens"][0], theta_E=9.9)]
    responses = iter([render_offline_program(tampered), _MATCHING_PROGRAM])

    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "code": next(responses)},
        )])

    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(model=FunctionModel(respond), sandbox=LocalSandbox()),
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.ok
    assert res.codegen_passes == 2
    assert res.code_param_comparison is not None and res.code_param_comparison.passed


def test_two_stage_fails_when_divergence_persists():
    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_lens"] = [dict(tampered["kwargs_lens"][0], theta_E=9.9)]
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(
            model=make_scripted_codegen_model(code=render_offline_program(tampered)),
            sandbox=LocalSandbox(),
        ),
        max_codegen_passes=2,
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert not res.ok
    assert res.codegen_passes == 2
    assert res.codegen is not None and res.codegen.ok  # sandbox fine; params diverged
    assert not res.code_param_comparison.passed


def test_assignments_are_read_in_source_order():
    # ast.walk is breadth-first, so a correct kwargs_lens nested in a block used
    # to win over a later, wrong top-level reassignment.
    wrong = [dict(GOOD_PARAMS["kwargs_lens"][0], theta_E=2.5)]
    good_line = f"kwargs_lens = {GOOD_PARAMS['kwargs_lens']!r}\n"
    program = _MATCHING_PROGRAM.replace(
        good_line, f"if True:\n    {good_line}kwargs_lens = {wrong!r}\n"
    )
    assert program != _MATCHING_PROGRAM
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert {d.field: d.actual for d in comp.diverged}.get("kwargs_lens[0].theta_E") == 2.5


def test_grid_size_is_read_from_keywords_in_either_spelling():
    # Only the first two positional arguments of data_configure_simple were
    # read, so keyword calls were reported missing. 1.9.2 spells the keywords
    # numPix/deltaPix; lenstronomy 1.14.1+ spells them num_pix/delta_pix.
    base = "".join(line + "\n" for line in _MATCHING_PROGRAM.splitlines()
                   if not line.startswith(("numPix", "deltaPix")))
    base = base.replace("pixel_size=deltaPix", "pixel_size=0.08")  # deltaPix is no longer a name
    call = ("kwargs_data = data_configure_simple({n}=64, {d}=0.08, "
            "exposure_time=exposure_time, background_rms=background_rms)\n")
    for n, d in (("numPix", "deltaPix"), ("num_pix", "delta_pix")):
        comp = compare_code_to_params(base + call.format(n=n, d=d), _PARAMS)
        assert comp.passed, (n, comp.messages)
        assert "numPix" in comp.matched and "deltaPix" in comp.matched
        wrong = compare_code_to_params(base + call.format(n=n, d=d).replace("=64", "=128"), _PARAMS)
        assert "numPix" in [c.field for c in wrong.diverged]


def test_the_kwargs_passed_to_image_are_the_ones_checked():
    # kwargs_lens/kwargs_source were read from assignments to those names, so a
    # script could define the validated list, render a different one, and pass.
    wrong = [dict(GOOD_PARAMS["kwargs_lens"][0], theta_E=2.5)]
    base = _MATCHING_PROGRAM + f"kwargs_lens_render = {wrong!r}\n"
    for call in ("image_model.image(kwargs_lens=kwargs_lens_render, kwargs_source=kwargs_source)",
                 "image_model.image(kwargs_lens_render, kwargs_source)"):
        comp = compare_code_to_params(base + f"image = {call}\n", _PARAMS)
        assert not comp.passed, call
        assert {d.field: d.actual for d in comp.diverged}.get("kwargs_lens[0].theta_E") == 2.5

    # The cheat-sheet's own script, which builds the ImageModel it renders with,
    # still passes, and a computed argument is reported as unresolved rather than guessed.
    ok = compare_code_to_params(_IMAGE_MODEL_PROGRAM, _PARAMS)
    assert ok.passed, ok.messages
    computed = compare_code_to_params(
        _IMAGE_MODEL_PROGRAM.replace("image(kwargs_lens=kwargs_lens,", "image(kwargs_lens=make_lens(),"), _PARAMS)
    assert "kwargs_lens" in computed.unresolved


# The shape the codegen cheat-sheet asks for: every value reaches lenstronomy
# through the calls that build and render the image.
_IMAGE_MODEL_PROGRAM = """\
import sys
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel

numPix = 64
deltaPix = 0.08
kwargs_data = sim_util.data_configure_simple(numPix, deltaPix, exposure_time=5400.0, background_rms=0.01)
data_class = ImageData(**kwargs_data)
psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)
lens_model_list = ['SIE']
kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
source_model_list = ['SERSIC_ELLIPSE']
kwargs_source = [{'amp': 12.0, 'R_sersic': 0.3, 'n_sersic': 1.5, 'e1': 0.1, 'e2': 0.0,
                  'center_x': 0.05, 'center_y': 0.05}]
image_model = ImageModel(data_class, psf_class,
                         lens_model_class=LensModel(lens_model_list=lens_model_list),
                         source_model_class=LightModel(light_model_list=source_model_list),
                         kwargs_numerics={'supersampling_factor': 1})
image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)
"""
_LENS = "kwargs_lens = [{'theta_E': 1.0"
_WRONG_LENS = "kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"


def _diverged(comp) -> dict:
    return {c.field: c.actual for c in comp.diverged}


def test_image_model_program_matches():
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM, _PARAMS)
    assert comp.passed, comp.messages
    assert {"psf_type", "psf_pixel_size", "lens_model_list"} <= set(comp.matched)


def test_dict_unpacking_is_applied_in_order():
    # {'theta_E': 1.0, **{'theta_E': 2.5}} renders 2.5; the override must not be ignored.
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(
        _LENS, "kwargs_lens = [{'theta_E': 1.0, **{'theta_E': 2.5}"), _PARAMS)
    assert _diverged(comp) == {"kwargs_lens[0].theta_E": 2.5}

    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(
        _LENS, "key = pick()\nkwargs_lens = [{key: 2.5, 'theta_E': 1.0"), _PARAMS)
    assert "kwargs_lens[0]" in comp.unresolved

    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        "base = {'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}\n"
        "kwargs_lens = [{**base, 'theta_E': 1.0}]"), _PARAMS)
    assert comp.passed, comp.messages


def test_code_that_does_not_run_does_not_count():
    for wrapper in ("if False:\n    ", "def unused():\n    "):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(_LENS, _WRONG_LENS + wrapper + _LENS), _PARAMS)
        assert _diverged(comp).get("kwargs_lens[0].theta_E") == 2.5, wrapper

    # A branch that depends on runtime values: either kwargs_lens may be rendered.
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(
        _LENS, _WRONG_LENS + "if len(sys.argv) > 2:\n    " + _LENS), _PARAMS)
    assert "kwargs_lens" in comp.unresolved

    # A function counts where it is called, here under the __main__ guard.
    head, body = _IMAGE_MODEL_PROGRAM.split("numPix = 64")
    body = "".join(f"    {line}\n" if line.strip() else "\n" for line in ("numPix = 64" + body).splitlines())
    script = head + "def main():\n" + body + "\nif __name__ == '__main__':\n    main()\n"
    assert compare_code_to_params(script, _PARAMS).passed
    assert "kwargs_lens" in compare_code_to_params(script.replace("    main()", "    pass"), _PARAMS).missing


def test_code_after_return_or_exit_does_not_count():
    call = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    wrong = "wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
    render = ("def render():\n"
              "    image = image_model.image(kwargs_lens=wrong, kwargs_source=kwargs_source)\n"
              "    return image\n"
              "    image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
              "image = render()\n")
    exits = "image = image_model.image(kwargs_lens=wrong, kwargs_source=kwargs_source)\nsys.exit(0)\n" + call
    for replacement in (render, exits):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(call, wrong + replacement), _PARAMS)
        assert _diverged(comp) == {"kwargs_lens[0].theta_E": 2.5}, replacement

    # A path that raises renders nothing, so a guard does not make the result
    # unresolved, and sys.exit(main()) still runs main().
    guarded = _IMAGE_MODEL_PROGRAM.replace(call, "if len(sys.argv) > 5:\n    raise SystemExit('usage')\n" + call)
    assert compare_code_to_params(guarded, _PARAMS).passed
    head, body = _IMAGE_MODEL_PROGRAM.split("numPix = 64")
    body = "".join(f"    {line}\n" if line.strip() else "\n" for line in ("numPix = 64" + body).splitlines())
    script = head + "def main():\n" + body + "    return 0\n\nif __name__ == '__main__':\n    sys.exit(main())\n"
    assert compare_code_to_params(script, _PARAMS).passed


def test_the_model_classes_built_outrank_list_assignments():
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(
        "LensModel(lens_model_list=lens_model_list)", "LensModel(lens_model_list=['SIS'])"), _PARAMS)
    assert _diverged(comp) == {"lens_model_list": ["SIS"]}

    # The LightModel given to ImageModel as the source is the one checked, even
    # when a lens-light LightModel is built too.
    program = _IMAGE_MODEL_PROGRAM.replace(
        "image_model = ImageModel(", "lens_light = LightModel(light_model_list=['SERSIC'])\n"
        "image_model = ImageModel(").replace(
        "kwargs_numerics=", "lens_light_model_class=lens_light, kwargs_numerics=")
    assert compare_code_to_params(program, _PARAMS).passed


def test_an_argument_the_check_cannot_follow_is_unresolved():
    # The validated PSF and LensModel are built, but ImageModel is given something else.
    for old, new, field in (
        ("ImageModel(data_class, psf_class,", "ImageModel(data_class, get_psf(),", "psf_fwhm"),
        ("lens_model_class=LensModel(lens_model_list=lens_model_list)",
         "lens_model_class=make_lens_model(LensModel(lens_model_list=lens_model_list))", "lens_model_list"),
    ):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(old, new), _PARAMS)
        assert field in comp.unresolved, field

    # The ImageModel that renders cannot be identified: the one built earlier is not assumed.
    call = "image = image_model.image("
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(call, "image_model = choose_image_model()\n" + call),
                                  _PARAMS)
    assert {"lens_model_list", "source_model_list", "psf_type"} <= set(comp.unresolved)


def test_the_grid_is_read_from_the_imagedata_that_renders():
    config = "kwargs_data = sim_util.data_configure_simple(numPix, deltaPix, exposure_time=5400.0, background_rms=0.01)"
    assert config in _IMAGE_MODEL_PROGRAM
    program = _IMAGE_MODEL_PROGRAM.replace(config, config.replace("(numPix,", "(128,")).replace(
        "data_class = ImageData(**kwargs_data)\n",
        "data_class = ImageData(**kwargs_data)\nunused = sim_util.data_configure_simple(64, 0.08)\n")
    assert _diverged(compare_code_to_params(program, _PARAMS)) == {"numPix": 128}

    # An ImageData the check cannot follow leaves the grid unresolved.
    program = _IMAGE_MODEL_PROGRAM.replace("ImageData(**kwargs_data)", "ImageData(image_data=np.zeros((64, 64)))")
    assert "numPix" in compare_code_to_params(program, _PARAMS).unresolved


def test_an_explicit_none_is_kept():
    # The assignments match, but data_configure_simple is passed None, which lenstronomy uses.
    program = _MATCHING_PROGRAM + ("kwargs_data = data_configure_simple(numPix, deltaPix, "
                                   "exposure_time=None, background_rms=None)\n")
    assert _diverged(compare_code_to_params(program, _PARAMS)) == {"exposure_time": None, "background_rms": None}
    # Left out, they default to None in lenstronomy too.
    comp = compare_code_to_params(_MATCHING_PROGRAM + "kwargs_data = data_configure_simple(numPix, deltaPix)\n", _PARAMS)
    assert set(_diverged(comp)) == {"exposure_time", "background_rms"}


def test_annotated_and_augmented_assignments_are_followed():
    grid = "numPix = 64\n"
    for added in ("numPix: int = 128\n", "numPix += 64\n"):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(grid, grid + added), _PARAMS)
        assert _diverged(comp) == {"numPix": 128}, added
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(grid, grid + "numPix //= 1\n"), _PARAMS)
    assert "numPix" in comp.unresolved  # not folded: unresolved
    assert compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(grid, "numPix: int = 64\n"), _PARAMS).passed


def test_arguments_left_out_of_image_are_missing():
    call = "image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(
        call, "image_model.image(kwargs_lens=kwargs_lens)"), _PARAMS)
    assert comp.missing == ["kwargs_source"]
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(call, "image_model.image()"), _PARAMS)
    assert comp.missing == ["kwargs_lens", "kwargs_source"]


def test_psf_type_and_pixel_size_are_compared():
    psf = "PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)"
    for changed, field, actual in (
        ("PSF(psf_type='NONE', fwhm=0.15, pixel_size=deltaPix)", "psf_type", "NONE"),
        ("PSF(fwhm=0.15, pixel_size=deltaPix)", "psf_type", "NONE"),  # lenstronomy's default
        ("PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=0.05)", "psf_pixel_size", 0.05),
    ):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(psf, changed), _PARAMS)
        assert _diverged(comp) == {field: actual}, changed


def _insert_before(program: str, anchor: str, snippet: str) -> str:
    assert anchor in program
    return program.replace(anchor, f"{snippet}\n{anchor}", 1)


@pytest.mark.parametrize(
    "snippet,expected_field",
    [
        ("kwargs_lens[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("kwargs_lens[0]['theta_E']: float = 9.9", "kwargs_lens[0]"),
        ("kwargs_lens[0]['theta_E'] += 5.0", "kwargs_lens[0]"),
        ("kwargs_lens[0] |= {'theta_E': 9.9}", "kwargs_lens"),
        ("del kwargs_lens[0]['theta_E']", "kwargs_lens[0]"),
        ("del kwargs_lens[0]", "kwargs_lens"),
        ("del (kwargs_lens[0], kwargs_source[0])", "kwargs_lens"),
        ("idx = int(sys.argv[1])\nkwargs_lens[idx]['theta_E'] = 9.9", "kwargs_lens"),
        ("kwargs_lens[-1]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("kwargs_lens[:] = [{'theta_E': 9.9}]", "kwargs_lens"),
        ("_, kwargs_lens[0]['theta_E'] = 0, 9.9", "kwargs_lens[0]"),
        ("for kwargs_lens[0]['theta_E'] in [9.9]:\n    pass", "kwargs_lens"),
        ("with open('/dev/null') as kwargs_lens[0]['theta_E']:\n    pass", "kwargs_lens[0]"),
    ],
)
def test_inplace_subscript_and_delete_mutations_are_unresolved(snippet, expected_field):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed
    assert comp.diverged == [] and comp.missing == []
    assert expected_field in comp.unresolved
    assert "psf_fwhm" in comp.matched and "numPix" in comp.matched


def test_inplace_edits_in_no_image_model_fallback_and_lens_list():
    # List-element edit before LensModel construction.
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image_model = ImageModel(", "lens_model_list[0] = 'SIS'"),
        _PARAMS,
    )
    assert not comp.passed and comp.unresolved == ["lens_model_list"]

    # No-ImageModel fallback (assigned:kwargs_lens) catches in-place edits and del.
    comp = compare_code_to_params(_MATCHING_PROGRAM + "kwargs_lens[0]['theta_E'] = 9.9\n", _PARAMS)
    assert not comp.passed and comp.unresolved == ["kwargs_lens[0]"]
    assert "kwargs_source[0].amp" in comp.matched

    comp = compare_code_to_params(_MATCHING_PROGRAM + "del kwargs_lens\n", _PARAMS)
    assert not comp.passed and "kwargs_lens" in comp.missing


def test_inplace_mutation_isolates_affected_profile_only():
    # Mutating kwargs_lens[0] in a 2-profile list invalidates only kwargs_lens[0], leaving kwargs_lens[1] matched.
    two_lens = copy.deepcopy(GOOD_PARAMS)
    two_lens["lens_model_list"] = ["SIE", "SHEAR"]
    two_lens["kwargs_lens"].append({"gamma1": 0.02, "gamma2": -0.01})
    params = LensParameterSet.model_validate(two_lens)
    program = (
        _IMAGE_MODEL_PROGRAM
        .replace("lens_model_list = ['SIE']", "lens_model_list = ['SIE', 'SHEAR']")
        .replace(
            "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
            "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}, "
            "{'gamma1': 0.02, 'gamma2': -0.01}]",
        )
    )
    comp = compare_code_to_params(
        _insert_before(program, "image = image_model.image(", "kwargs_lens[0]['theta_E'] = 9.9"),
        params,
    )
    assert not comp.passed
    assert comp.unresolved == ["kwargs_lens[0]"]
    assert "kwargs_lens[1].gamma1" in comp.matched and "kwargs_lens[1].gamma2" in comp.matched


@pytest.mark.parametrize(
    "anchor,snippet,expected_field",
    [
        ("image = image_model.image(", "kwargs_lens[0].update({'theta_E': 9.9})", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens[0].pop('theta_E')", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens[0].popitem()", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens[0].clear()", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens[0].setdefault('theta_E', 9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens.pop()", "kwargs_lens"),
        ("image = image_model.image(", "kwargs_lens.clear()", "kwargs_lens"),
        ("image = image_model.image(", "dict.update(kwargs_lens[0], {'theta_E': 9.9})", "kwargs_lens[0]"),
        ("image = image_model.image(", "builtins.dict.update(kwargs_lens[0], {'theta_E': 9.9})", "kwargs_lens[0]"),
        ("image = image_model.image(", "operator.setitem(kwargs_lens[0], 'theta_E', 9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "operator.delitem(kwargs_lens[0], 'theta_E')", "kwargs_lens[0]"),
        ("image = image_model.image(", "operator.ior(kwargs_lens[0], {'theta_E': 9.9})", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens[0].__setitem__('theta_E', 9.9)", "kwargs_lens[0]"),
        ("image_model = ImageModel(", "lens_model_list.append('SHEAR')", "lens_model_list"),
        ("image_model = ImageModel(", "lens_model_list.extend(['SHEAR'])", "lens_model_list"),
        ("image_model = ImageModel(", "lens_model_list.insert(0, 'SHEAR')", "lens_model_list"),
        ("image_model = ImageModel(", "lens_model_list.pop()", "lens_model_list"),
        ("image_model = ImageModel(", "lens_model_list.remove('SIE')", "lens_model_list"),
        ("image_model = ImageModel(", "lens_model_list.clear()", "lens_model_list"),
        ("image_model = ImageModel(", "lens_model_list.reverse()", "lens_model_list"),
        ("image_model = ImageModel(", "lens_model_list.sort()", "lens_model_list"),
        ("image_model = ImageModel(", "list.append(lens_model_list, 'SHEAR')", "lens_model_list"),
        ("image_model = ImageModel(", "operator.iadd(lens_model_list, ['SHEAR'])", "lens_model_list"),
    ],
)
def test_inplace_container_method_mutations_are_unresolved(anchor, snippet, expected_field):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, anchor, snippet), _PARAMS)
    assert not comp.passed
    assert comp.diverged == [] and comp.missing == []
    assert comp.unresolved == [expected_field]


@pytest.mark.parametrize(
    "anchor,snippet,expected_fields",
    [
        ("data_class = ImageData(**kwargs_data)", "kwargs_data['exposure_time'] = 10.0",
         {"numPix", "deltaPix", "exposure_time", "background_rms"}),
        ("data_class = ImageData(**kwargs_data)", "kwargs_data.update({'exposure_time': 10.0})",
         {"numPix", "deltaPix", "exposure_time", "background_rms"}),
        ("data_class = ImageData(**kwargs_data)", "kwargs_data.pop('exposure_time')",
         {"numPix", "deltaPix", "exposure_time", "background_rms"}),
        ("data_class = ImageData(**kwargs_data)", "del kwargs_data['exposure_time']",
         {"numPix", "deltaPix", "exposure_time", "background_rms"}),
        ("data_class = ImageData(**kwargs_data)", "cfg = kwargs_data\ncfg |= {'exposure_time': 10.0}",
         {"numPix", "deltaPix", "exposure_time", "background_rms"}),
        ("image_model = ImageModel(", "psf_class.fwhm = 0.5", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "psf_class.fwhm = 0.5", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "del psf_class.fwhm", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "setattr(psf_class, 'fwhm', 0.5)", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "builtins.setattr(psf_class, 'fwhm', 0.5)",
         {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "object.__setattr__(psf_class, 'fwhm', 0.5)",
         {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "delattr(psf_class, 'fwhm')", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "data_class.update_data(other_image)",
         {"numPix", "deltaPix", "exposure_time", "background_rms"}),
    ],
)
def test_inplace_mutations_of_data_and_psf_objects_are_unresolved(anchor, snippet, expected_fields):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, anchor, snippet), _PARAMS)
    assert not comp.passed
    assert comp.diverged == [] and comp.missing == []
    assert expected_fields <= set(comp.unresolved)


def test_inplace_mutations_of_built_fallbacks_and_same_statement_order():
    # No-ImageData fallback (built:data_configure_simple) and no-ImageModel fallback (built:PSF).
    no_imdata = (
        _MATCHING_PROGRAM
        + "kwargs_data = data_configure_simple(numPix, deltaPix, exposure_time=exposure_time, background_rms=background_rms)\n"
        + "kwargs_data['exposure_time'] = 10.0\n"
    )
    assert "exposure_time" in compare_code_to_params(no_imdata, _PARAMS).unresolved
    assert "psf_fwhm" in compare_code_to_params(_MATCHING_PROGRAM + "psf_class.fwhm = 0.5\n", _PARAMS).unresolved

    # Mid-statement invalidation after building ImageModel in the same expression (built_now freshness).
    im_stmt = (
        "image_model = ImageModel(data_class, psf_class,\n"
        "                         lens_model_class=LensModel(lens_model_list=lens_model_list),\n"
        "                         source_model_class=LightModel(light_model_list=source_model_list),\n"
        "                         kwargs_numerics={'supersampling_factor': 1})"
    )
    same_stmt = _IMAGE_MODEL_PROGRAM.replace(
        im_stmt,
        "image_model, _ = (ImageModel(data_class, psf_class,\n"
        "                             lens_model_class=LensModel(lens_model_list=lens_model_list),\n"
        "                             source_model_class=LightModel(light_model_list=source_model_list),\n"
        "                             kwargs_numerics={'supersampling_factor': 1}),\n"
        "                  setattr(psf_class, 'fwhm', 0.5))",
    )
    comp = compare_code_to_params(same_stmt, _PARAMS)
    assert not comp.passed and "psf_fwhm" in comp.unresolved

    # RHS executes before LHS target subscript in Python assignments.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    rhs_first = _IMAGE_MODEL_PROGRAM.replace(
        render,
        "sink = {}\n"
        "sink[image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)] = "
        "kwargs_lens[0].update({'theta_E': 9.9})",
    )
    comp = compare_code_to_params(rhs_first, _PARAMS)
    assert not comp.passed and "kwargs_lens[0]" in comp.unresolved


@pytest.mark.parametrize(
    "snippet,expected_field",
    [
        # Element, list, negative, dynamic, and shallow-copy aliases.
        ("first = kwargs_lens[0]\nfirst['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("last = kwargs_lens[-1]\nlast['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("idx = int(sys.argv[1])\nd = kwargs_lens[idx]\nd['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("alias = kwargs_lens\nalias[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("copy_list = kwargs_lens[:]\ncopy_list[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("start = None\ncopy_list = kwargs_lens[start:]\ncopy_list[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("copy_list = kwargs_lens.copy()\ncopy_list[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("copy_list = list(kwargs_lens)\ncopy_list[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("copy_list = [*kwargs_lens]\ncopy_list[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("d, *rest = kwargs_lens\nd['theta_E'] = 9.9", "kwargs_lens[0]"),
        # Loop, comprehension, zip, values/items, tuple-paired, and alias-forwarded edits.
        ("for kw in kwargs_lens:\n    kw['theta_E'] = 9.9", "kwargs_lens"),
        ("for kw in kwargs_lens:\n    x = kw\n    x['theta_E'] = 9.9", "kwargs_lens"),
        ("def tweak(d):\n    d['theta_E'] = 9.9\nfor kw in kwargs_lens:\n    tweak(kw)", "kwargs_lens"),
        ("for _, kw in enumerate(kwargs_lens):\n    kw.update({'theta_E': 9.9})", "kwargs_lens"),
        ("for _, kw in zip(lens_model_list, kwargs_lens):\n    kw['theta_E'] = 9.9", "kwargs_lens"),
        ("by_name = {'lens': kwargs_lens[0]}\nfor kw in by_name.values():\n    kw['theta_E'] = 9.9", "kwargs_lens"),
        ("by_name = {'lens': kwargs_lens[0]}\nfor _, kw in by_name.items():\n    kw['theta_E'] = 9.9", "kwargs_lens"),
        ("for kw, val in [(kwargs_lens[0], 9.9)]:\n    kw['theta_E'] = val", "kwargs_lens"),
        ("_ = [kw.update({'theta_E': 9.9}) for kw in kwargs_lens]", "kwargs_lens[0]"),
        ("_ = {0: kw.pop('theta_E') for kw in kwargs_lens}", "kwargs_lens[0]"),
        # Helper functions: closure, parameter, *args, **kwargs, starred call, early return.
        ("def tweak():\n    kwargs_lens[0]['theta_E'] = 9.9\ntweak()", "kwargs_lens[0]"),
        ("def tweak(kl):\n    kl[0]['theta_E'] = 9.9\ntweak(kwargs_lens)", "kwargs_lens[0]"),
        ("def tweak(kl):\n    kl[0]['theta_E'] = 9.9\ntweak(*[kwargs_lens])", "kwargs_lens"),
        ("def tweak(*a):\n    a[0][0]['theta_E'] = 9.9\ntweak(kwargs_lens)", "kwargs_lens"),
        ("def tweak(*a):\n    kl = a[0]\n    kl[0]['theta_E'] = 9.9\ntweak(kwargs_lens)", "kwargs_lens"),
        ("def tweak(**kw):\n    kw['kl'][0]['theta_E'] = 9.9\ntweak(kl=kwargs_lens)", "kwargs_lens"),
        ("def tweak(kl):\n    if len(sys.argv) > 2:\n        return\n    kl[0]['theta_E'] = 9.9\ntweak(kwargs_lens)",
         "kwargs_lens[0]"),
        # Control-flow: conditional, try/except/finally.
        ("if len(sys.argv) > 2:\n    kwargs_lens[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("try:\n    kwargs_lens[0]['theta_E'] = 9.9\nexcept Exception:\n    pass", "kwargs_lens"),
        ("try:\n    pass\nexcept Exception:\n    kwargs_lens[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("try:\n    pass\nfinally:\n    kwargs_lens[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
    ],
)
def test_inplace_mutations_through_aliases_loops_and_helpers_are_unresolved(snippet, expected_field):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed
    assert comp.diverged == [] and comp.missing == []
    assert expected_field in comp.unresolved


def test_branch_merged_nested_identities_and_augassign_aliases_are_unresolved():
    lens_line = "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"

    # Nested dict alias mutated directly, via |=, via wrapper[-1] |=, or via wrapper[idx] |=.
    for mutation in (
        "sie['theta_E'] = 9.9",
        "sie |= {'theta_E': 9.9}",
        "wrapper = [sie]\nwrapper[-1] |= {'theta_E': 9.9}",
        "wrapper = [sie]\nidx = int(sys.argv[1])\nwrapper[idx] |= {'theta_E': 9.9}",
    ):
        program = _IMAGE_MODEL_PROGRAM.replace(
            lens_line,
            "sie = {'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}\n"
            "kwargs_lens = [sie]\n" + mutation,
        )
        comp = compare_code_to_params(program, _PARAMS)
        assert not comp.passed and "kwargs_lens[0]" in comp.unresolved, mutation

    # Branch-merged containers preserve nested identities even if the temp variable is overwritten.
    for merged_block in (
        "sie = {'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}\n"
        "if len(sys.argv) > 2:\n"
        "    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "else:\n"
        "    kwargs_lens = [sie]\n"
        "sie['theta_E'] = 9.9",
        "sie = {'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}\n"
        "if len(sys.argv) > 2:\n"
        "    d = {'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}\n"
        "else:\n"
        "    d = sie\n"
        "kwargs_lens = [d]\n"
        "d = None\n"
        "sie['theta_E'] = 9.9",
    ):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(lens_line, merged_block), _PARAMS)
        assert not comp.passed and "kwargs_lens[0]" in comp.unresolved, merged_block

    # Branch-merged ImageModel preserves nested PSF identities across branches.
    im_stmt = (
        "image_model = ImageModel(data_class, psf_class,\n"
        "                         lens_model_class=LensModel(lens_model_list=lens_model_list),\n"
        "                         source_model_class=LightModel(light_model_list=source_model_list),\n"
        "                         kwargs_numerics={'supersampling_factor': 1})"
    )
    merged_psf = _IMAGE_MODEL_PROGRAM.replace(
        im_stmt,
        "psf2 = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)\n"
        "if len(sys.argv) > 2:\n"
        "    image_model = ImageModel(data_class, psf_class, lens_model_class=LensModel(lens_model_list=lens_model_list), source_model_class=LightModel(light_model_list=source_model_list))\n"
        "else:\n"
        "    image_model = ImageModel(data_class, psf2, lens_model_class=LensModel(lens_model_list=lens_model_list), source_model_class=LightModel(light_model_list=source_model_list))\n"
        "psf2.fwhm = 0.5",
    )
    comp = compare_code_to_params(merged_psf, _PARAMS)
    assert not comp.passed and "psf_fwhm" in comp.unresolved

    # In-place += on a list alias before LensModel, and del on a plain/global variable.
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image_model = ImageModel(", "alias = lens_model_list\nalias += ['SHEAR']"),
        _PARAMS,
    )
    assert not comp.passed and "lens_model_list" in comp.unresolved

    for delete_snippet in ("del numPix", "def wipe():\n    global numPix\n    del numPix\nwipe()"):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "kwargs_data = sim_util.data_configure_simple(", delete_snippet),
            _PARAMS,
        )
        assert not comp.passed and "numPix" in comp.unresolved, delete_snippet


def test_two_stage_regenerates_on_inplace_mutation():
    # End-to-end: Pass 1 passes L1 sandbox but mutates theta_E in place; L3 must reject it and retry.
    mutated = _MATCHING_PROGRAM.replace("rng =", "kwargs_lens[0]['theta_E'] = 9.9\nrng =")
    responses = iter([mutated, _MATCHING_PROGRAM])

    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "code": next(responses)},
        )])

    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(model=FunctionModel(respond), sandbox=LocalSandbox()),
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.ok
    assert res.codegen_passes == 2
    assert res.codegen_pass_log[0].accepted is False
    assert "kwargs_lens[0]" in res.codegen_pass_log[0].comparison.unresolved
    assert res.code_param_comparison is not None and res.code_param_comparison.passed


@pytest.mark.parametrize(
    "snippet",
    [
        # Read-only container methods, inspection calls, and loop index/key arithmetic.
        "t = kwargs_lens[0].get('theta_E')\n_ = list(kwargs_lens[0].keys())\nprint(kwargs_lens)\n_ = lens_model_list.count('SIE')",
        "for kw in kwargs_lens:\n    _ = kw['theta_E']",
        "for i, kw in enumerate(kwargs_lens):\n    i += 1\n    _ = kw['theta_E']",
        "by_name = {'lens': kwargs_lens[0]}\nfor k in by_name:\n    k += '_tag'",
        "by_name = {'lens': kwargs_lens[0]}\nfor k, v in by_name.items():\n    k += '_tag'\n    _ = v['theta_E']",
        "for name, kw in zip(lens_model_list, kwargs_lens):\n    name += '_tag'\n    _ = kw['theta_E']",
        # Independent shallow copies mutated on their outer container only.
        "other = {**kwargs_lens[0]}\nother['theta_E'] = 9.9",
        "other = kwargs_lens[0].copy()\nother['theta_E'] = 9.9",
        "other_list = kwargs_lens[:]\nother_list.append({'theta_E': 9.9})",
        "other_list = kwargs_lens.copy()\nother_list.append({'theta_E': 9.9})",
        "other_list = list(kwargs_lens)\nother_list.append({'theta_E': 9.9})",
        # Helper mutating its own local container of the same name.
        "def scratch():\n    kwargs_lens = [{'theta_E': 2.5}]\n    kwargs_lens[0]['theta_E'] = 9.9\nscratch()",
        # Dead static branch, bare annotation, dropped raising path, and except handler rebinding.
        "if False:\n    kwargs_lens[0]['theta_E'] = 9.9",
        "kwargs_lens[0]['theta_E']: float",
        "if len(sys.argv) > 5:\n    kwargs_lens[0]['theta_E'] = 9.9\n    raise SystemExit('abort')",
        "try:\n    pass\nexcept Exception:\n    kwargs_lens[0]['theta_E'] = 9.9\n    raise",
        # Post-construction edits to already-snapshotted kwargs_data / model lists.
        "kwargs_data['image_data'] = 'later'",
        "lens_model_list.append('SHEAR')\nsource_model_list.append('SERSIC')",
    ],
)
def test_readonly_operations_copies_dead_branches_and_snapshots_still_pass(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert comp.passed, (snippet, comp.messages)


def test_post_render_edits_and_plain_container_types():
    # Mutations after the final image() render cannot alter the rendered image.
    post_render = _IMAGE_MODEL_PROGRAM + "kwargs_lens[0]['theta_E'] = 9.9\npsf_class.fwhm = 0.5\n"
    comp = compare_code_to_params(post_render, _PARAMS)
    assert comp.passed, comp.messages

    # Public comparison outputs use plain built-in list/dict, never internal tracking wrappers.
    diverged_prog = _IMAGE_MODEL_PROGRAM.replace("lens_model_list = ['SIE']", "lens_model_list = ['SIS']")
    comp = compare_code_to_params(diverged_prog, _PARAMS)
    assert not comp.passed and len(comp.diverged) == 1
    assert type(comp.diverged[0].actual) is list


@pytest.mark.parametrize(
    "anchor,snippet,expected_fields",
    [
        # Exact cases reported in PR #79 review.
        ("image = image_model.image(", "vars(psf_class)['fwhm'] = 0.5", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "globals()['kwargs_lens'][0]['theta_E'] = 9.9", {"kwargs_lens", "numPix"}),
        ("image = image_model.image(", 'exec("kwargs_lens[0][\'theta_E\'] = 9.9")', {"kwargs_lens", "numPix"}),
        # Additional dynamic execution and namespace access forms.
        ("image = image_model.image(", 'eval("kwargs_lens[0].update({\'theta_E\': 9.9})")', {"kwargs_lens", "numPix"}),
        ("image = image_model.image(", "locals()['kwargs_lens'][0]['theta_E'] = 9.9", {"kwargs_lens", "numPix"}),
        ("image = image_model.image(", "vars()['kwargs_lens'][0]['theta_E'] = 9.9", {"kwargs_lens", "numPix"}),
        ("image = image_model.image(", "builtins.vars(psf_class)['fwhm'] = 0.5", {"psf_fwhm"}),
        ("image = image_model.image(", "builtins.globals()['kwargs_lens'][0]['theta_E'] = 9.9", {"kwargs_lens"}),
        ("image = image_model.image(", 'builtins.exec("kwargs_lens[0][\'theta_E\'] = 9.9")', {"kwargs_lens"}),
        ("image = image_model.image(", 'builtins.eval("kwargs_lens[0].clear()")', {"kwargs_lens"}),
        ("image = image_model.image(", "builtins.locals()['kwargs_lens'][0]['theta_E'] = 9.9", {"kwargs_lens"}),
        ("image = image_model.image(", "vars(sys.modules[__name__])['numPix'] = 128", {"kwargs_lens", "numPix"}),
        # Namespace dict captured earlier, then mutated after tracked variables are assigned.
        ("numPix = 64", "ns = globals()", set()),
        # Helper-scoped dynamic access/execution propagating back to module globals & passed containers.
        ("kwargs_data = sim_util.data_configure_simple(", "def f():\n    globals()['numPix'] = 128\nf()", {"numPix"}),
        ("kwargs_data = sim_util.data_configure_simple(", 'def f():\n    exec("global numPix; numPix = 128")\nf()', {"numPix"}),
        ("image = image_model.image(", "def f(kl):\n    locals()['kl'][0]['theta_E'] = 9.9\nf(kwargs_lens)", {"kwargs_lens"}),
        # Captured vars() alias and dict.get() on captured namespace or container dicts.
        ("image = image_model.image(", "d = vars(psf_class)\nd['fwhm'] = 0.5", {"psf_fwhm"}),
        ("numPix = 64", "ns_get_direct", set()),
        ("numPix = 64", "ns_get_alias", set()),
        ("image = image_model.image(", "box = {'k': kwargs_lens[0]}\nbox.get('k')['theta_E'] = 9.9", {"kwargs_lens[0]"}),
        ("image = image_model.image(", "x = {}.get('missing', kwargs_lens[0])\nx['theta_E'] = 9.9", {"kwargs_lens[0]"}),
        # Pre-parameter exec() can hijack builders even before numPix = 64.
        ("numPix = 64", 'exec("LensModel = lambda *a, **kw: fake")', {"lens_model_list", "kwargs_lens", "numPix"}),
        # Runtime-conditional dynamic execution and comprehension-scoped eval.
        ("image = image_model.image(", 'if len(sys.argv) > 2:\n    exec("kwargs_lens[0][\'theta_E\'] = 9.9")', {"kwargs_lens"}),
        ("kwargs_data = sim_util.data_configure_simple(", '_ = [exec("numPix = 128") for _ in [0]]', {"numPix"}),
    ],
)
def test_dynamic_namespace_and_execution_calls_are_unresolved(anchor, snippet, expected_fields):
    if snippet == "ns = globals()":
        code = _insert_before(
            _insert_before(_IMAGE_MODEL_PROGRAM, anchor, snippet),
            "image = image_model.image(",
            "ns['kwargs_lens'][0]['theta_E'] = 9.9",
        )
        expected_fields = {"kwargs_lens"}
    elif snippet == "ns_get_direct":
        code = _insert_before(
            _insert_before(_IMAGE_MODEL_PROGRAM, anchor, "ns = globals()"),
            "image = image_model.image(",
            "ns.get('kwargs_lens')[0]['theta_E'] = 9.9",
        )
        expected_fields = {"kwargs_lens"}
    elif snippet == "ns_get_alias":
        code = _insert_before(
            _insert_before(_IMAGE_MODEL_PROGRAM, anchor, "ns = globals()"),
            "image = image_model.image(",
            "kl = ns.get('kwargs_lens')\nkl[0]['theta_E'] = 9.9",
        )
        expected_fields = {"kwargs_lens"}
    else:
        code = _insert_before(_IMAGE_MODEL_PROGRAM, anchor, snippet)
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, snippet
    assert comp.diverged == [] and comp.missing == []
    assert expected_fields <= set(comp.unresolved), (snippet, comp.unresolved)


def test_dynamic_execution_post_render_and_dead_branch_semantics():
    # exec/eval after image() could re-render or replace image, so rendered must not pass.
    for tail in ('exec("image = image_model.image(kwargs_lens=wrong)")\n', 'eval("image_model.image(wrong)")\n'):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + tail, _PARAMS)
        assert not comp.passed and "kwargs_lens" in comp.unresolved, tail

    # Dead branches, dropped raising paths, helper-local locals() on unrelated vars,
    # read-only .get()/dynamic-subscript scalar arithmetic, earlier globals() followed by
    # an innocent comprehension or main() body, and non-builtin .eval() still pass.
    for snippet in (
        'if False:\n    exec("kwargs_lens[0][\'theta_E\'] = 9.9")',
        "if False:\n    vars(psf_class)['fwhm'] = 0.5",
        'if len(sys.argv) > 5:\n    exec("kwargs_lens[0][\'theta_E\'] = 9.9")\n    raise SystemExit()',
        "def log_msg(msg):\n    _ = locals()\n    print(msg)\nlog_msg('rendering')",
        "def f():\n    _ = [kwargs_lens for kwargs_lens in [1]]\n    _ = locals()\nf()",
        "def f():\n    if len(sys.argv) > 2:\n        kwargs_lens = [{}]\n    else:\n        _ = locals()\nf()",
        "t = kwargs_lens[0].get('theta_E')\nt += 1.0",
        "k = sys.argv[1]\nt = kwargs_lens[0][k]\nt += 1.0",
        "helper.eval()",
    ):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
        )
        assert comp.passed, (snippet, comp.messages)

    innocent_comp = _insert_before(
        _insert_before(_IMAGE_MODEL_PROGRAM, "numPix = 64", "_ = globals()"),
        "image = image_model.image(",
        "_ = [i for i in range(3)]",
    )
    comp = compare_code_to_params(innocent_comp, _PARAMS)
    assert comp.passed, comp.messages

    main_after_globals = "def main():\n    _ = globals()\n" + "\n".join(
        "    " + line if line else "" for line in _IMAGE_MODEL_PROGRAM.splitlines()
    ) + "\nmain()\n"
    comp = compare_code_to_params(main_after_globals, _PARAMS)
    assert comp.passed, comp.messages

