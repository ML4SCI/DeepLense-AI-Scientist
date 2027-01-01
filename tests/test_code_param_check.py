"""AST-based verification that generated code used the validated parameters."""

from __future__ import annotations

import ast
import asyncio
import copy
import sys
import warnings

import pytest

from dlens.agents._param_extraction import ParamExtractionAgent
from dlens.agents._scripted_codegen import make_scripted_codegen_model
from dlens.agents._scripted_param_extraction import (
    GOOD_PARAMS,
    OfflineSandbox,
    make_scripted_extraction_model,
    render_offline_program,
)
from dlens.agents._simulation_codegen import SimulationCodegenAgent
from dlens.agents._two_stage_codegen import TwoStageSimulationAgent
from dlens.schemas._codegen import SimSpec
from dlens.schemas._lens_params import LensParameterSet
from dlens.tools._code_param_check import (
    _BUILDER_SIGNATURES,
    _NO_DEFAULT,
    _numbers_match,
    compare_code_to_params,
)
from dlens.tools._sandbox import LocalSandbox

_PARAMS = LensParameterSet.model_validate(GOOD_PARAMS)
_MATCHING_PROGRAM = render_offline_program(GOOD_PARAMS)


def test_exact_match_passes():
    comp = compare_code_to_params(_MATCHING_PROGRAM, _PARAMS)
    assert comp.passed, comp.messages
    assert not comp.diverged and not comp.missing and not comp.unresolved
    assert "kwargs_lens[0].theta_E" in comp.matched
    assert "numPix" in comp.matched and "psf_fwhm" in comp.matched


def test_offline_program_defines_no_functions_or_classes_and_matches_all_fields():
    tree = ast.parse(_MATCHING_PROGRAM)
    defs = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    assert not defs
    comp = compare_code_to_params(_MATCHING_PROGRAM, _PARAMS)
    assert comp.passed, comp.messages
    assert len(comp.matched) == 21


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
        if not line.startswith(("kwargs_lens", "psf_class"))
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
        codegen=SimulationCodegenAgent(model=FunctionModel(respond), sandbox=OfflineSandbox()),
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.ok
    assert res.codegen_passes == 2
    assert res.code_param_comparison is not None and res.code_param_comparison.passed


def _two_stage_prompt_text(messages):
    chunks = []
    for message in messages:
        for part in getattr(message, "parts", []):
            content = getattr(part, "content", None)
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, (list, tuple)):
                for item in content:
                    text = getattr(item, "content", item)
                    chunks.append(text if isinstance(text, str) else str(text))
            elif content is not None:
                chunks.append(str(content))
    return "\n".join(chunks)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("short message", "short message"),
        ("a" * 300, "a" * 300),
        ("a" * 301, "a" * 300 + "... [truncated 1 characters]"),
    ],
    ids=["short-unchanged", "exactly-300-unchanged", "301-capped-with-overflow-count"],
)
def test_limit_note_message(message, expected):
    from dlens.agents._two_stage_codegen import _limit_note_message

    assert _limit_note_message(message) == expected


def test_two_stage_notes_cap_long_literal_from_comparison_message():
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    long_type = "X" * 20000
    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_psf"] = dict(tampered["kwargs_psf"], psf_type=long_type)
    responses = iter([render_offline_program(tampered), _MATCHING_PROGRAM])
    prompts = []

    def respond(messages, info):
        prompts.append(_two_stage_prompt_text(messages))
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "code": next(responses)},
        )])

    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(model=FunctionModel(respond), sandbox=OfflineSandbox()),
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.ok
    assert res.codegen_passes == 2
    assert len(prompts) == 2
    retry = prompts[1]
    message = res.codegen_pass_log[0].comparison.messages[0]
    assert len(message) > 20000
    assert "psf_type" in message
    assert message not in retry
    assert long_type not in retry
    assert "X" * 400 not in retry
    assert message[:300] in retry
    assert f"... [truncated {len(message) - 300} characters]" in retry
    assert "The previous script did not verifiably use the validated parameters:" in retry


def test_two_stage_final_sandbox_failure_has_no_stale_comparison():
    # Pass 1 produces an image but uses a different Einstein radius.
    # Pass 2 fails in the sandbox, so L3 must not be reported for that script.
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_lens"][0]["theta_E"] = 9.9
    first_code = render_offline_program(tampered)
    final_code = "raise RuntimeError('intentional sandbox failure')"
    responses = iter([first_code, final_code])

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "code": next(responses)},
        )])

    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(
            model=FunctionModel(respond), sandbox=OfflineSandbox(), max_retries=1,
        ),
        max_codegen_passes=2,
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.param_validation.passed
    assert not res.ok
    assert res.codegen_passes == 2
    assert res.codegen is not None and not res.codegen.ok
    assert res.codegen.code == final_code

    first, final = res.codegen_pass_log
    assert first.code == first_code
    assert first.sandbox_passed is True
    assert first.comparison is not None and not first.comparison.passed
    assert any(d.field == "kwargs_lens[0].theta_E" and d.actual == 9.9
               for d in first.comparison.diverged)
    assert final.code == final_code
    assert final.sandbox_passed is False
    assert final.comparison is None
    assert res.code_param_comparison is None, (
        "Final script failed L1, but returned an earlier script's L3 comparison"
    )


def test_two_stage_fails_when_divergence_persists():
    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_lens"] = [dict(tampered["kwargs_lens"][0], theta_E=9.9)]
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(
            model=make_scripted_codegen_model(code=render_offline_program(tampered)),
            sandbox=OfflineSandbox(),
        ),
        max_codegen_passes=2,
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert not res.ok
    assert res.codegen_passes == 2
    assert res.codegen is not None and res.codegen.ok  # sandbox fine; params diverged
    assert not res.code_param_comparison.passed


@pytest.mark.parametrize("max_codegen_passes", [0, -1, True])
def test_two_stage_rejects_non_positive_max_codegen_passes(max_codegen_passes):
    with pytest.raises(ValueError, match="max_codegen_passes"):
        TwoStageSimulationAgent(
            extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
            codegen=SimulationCodegenAgent(
                model=make_scripted_codegen_model(code="pass"),
                sandbox=LocalSandbox(),
            ),
            max_codegen_passes=max_codegen_passes,
        )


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



@pytest.mark.parametrize("ending", ["raise SystemExit(0)", "raise RuntimeError('done')"])
def test_a_helper_that_renders_and_then_raises_keeps_its_render(ending):
    """#381: a helper that changes a parameter, renders and then raises never returns,
    but its render still happened, so it is checked like the same lines at module level."""
    call = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    helper = ("def finish():\n"
              "    kwargs_lens[0]['theta_E'] = 9.9\n"
              "    image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
              f"    {ending}\n"
              "finish()")
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(call, call + "\n" + helper, 1), _PARAMS)
    assert not comp.passed
    assert comp.unresolved == ["kwargs_lens[0]"]

_SUPPRESS = "import contextlib\nwith contextlib.suppress(Exception):\n    raise ValueError\n"
_RENDER = "image = image_model.image("


@pytest.mark.parametrize(
    "snippet",
    [
        # The two forms from the issue: the block swallows the error and the next line runs.
        _SUPPRESS + "kwargs_lens[0]['theta_E'] = 9.9",
        _SUPPRESS + "kwargs_lens = [{'theta_E': 9.9, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        # An inner block, and a helper that raises, end up in the same place.
        (
            "import contextlib\nwith contextlib.suppress(Exception):\n    with open('/dev/null'):\n"
            "        raise ValueError\nkwargs_lens[0]['theta_E'] = 9.9"
        ),
        (
            "import contextlib\ndef boom():\n    raise ValueError\nwith contextlib.suppress(Exception):\n"
            "    boom()\nkwargs_lens[0]['theta_E'] = 9.9"
        ),
        # Only some paths through the body raise.
        (
            "import contextlib\nwith contextlib.suppress(Exception):\n    if len(sys.argv) > 1:\n"
            "        raise ValueError\nkwargs_lens[0]['theta_E'] = 9.9"
        ),
        # A change made before the raise survives it.
        (
            "import contextlib\nwith contextlib.suppress(Exception):\n    kwargs_lens[0]['theta_E'] = 9.9\n"
            "    raise ValueError"
        ),
    ],
)
def test_raise_inside_with_does_not_end_the_path(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER, snippet), _PARAMS)
    assert not comp.passed


def test_a_with_block_that_raises_does_not_doubt_a_script_it_leaves_unchanged():
    # Nothing after the block changes a tracked value, so there is nothing to flag.
    for snippet in (_SUPPRESS, "with open('/dev/null'):\n    pass\n"):
        comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER, snippet), _PARAMS)
        assert comp.passed, snippet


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


_GAUSSIAN_PSF_LINE = "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)"


_CROSS_KERNEL = "np.array([[0, 0.1, 0], [0.1, 0.6, 0.1], [0, 0.1, 0]])"
_FLAT_KERNEL = "np.array([[0.1, 0.1, 0.1], [0.1, 0.2, 0.1], [0.1, 0.1, 0.1]])"


def _pixel_psf_program(psf_call: str) -> str:
    return "import numpy as np\n" + _IMAGE_MODEL_PROGRAM.replace(
        _GAUSSIAN_PSF_LINE, f"psf_class = {psf_call}"
    )


def _pixel_params() -> LensParameterSet:
    params = copy.deepcopy(GOOD_PARAMS)
    params["kwargs_psf"] = {"psf_type": "PIXEL", "pixel_size": 0.08}
    return LensParameterSet.model_validate(params)


@pytest.mark.parametrize(
    "psf_call",
    [
        f"PSF(psf_type='PIXEL', kernel_point_source={_CROSS_KERNEL}, pixel_size=deltaPix)",
        f"PSF(psf_type='PIXEL', kernel_point_source={_FLAT_KERNEL}, pixel_size=deltaPix)",
        "PSF(psf_type='PIXEL', kernel_point_source=np.load(sys.argv[1]), pixel_size=deltaPix)",
        f"PSF('PIXEL', 0.0, 5, deltaPix, {_CROSS_KERNEL})",
        "PSF(**{'psf_type': 'PIXEL', 'kernel_point_source': "
        f"{_CROSS_KERNEL}, 'pixel_size': deltaPix}})",
    ],
    ids=["cross-kernel", "flat-kernel", "kernel-from-disk", "positional-args", "dict-kwargs"],
)
def test_pixel_psf_kernel_is_unresolved_because_the_parameter_set_has_no_kernel(psf_call):
    comp = compare_code_to_params(_pixel_psf_program(psf_call), _pixel_params())
    assert not comp.passed
    assert comp.unresolved == ["psf_kernel"]
    assert "psf_type" in comp.matched  # the type itself still matches
    assert _diverged(comp) == {}
    assert any("psf_kernel" in m and "PIXEL" in m for m in comp.messages)


def test_pixel_psf_is_unresolved_even_when_the_parameter_set_names_another_type():
    program = _pixel_psf_program(
        f"PSF(psf_type='PIXEL', kernel_point_source={_CROSS_KERNEL}, pixel_size=deltaPix)"
    )
    comp = compare_code_to_params(program, _PARAMS)  # the parameter set says GAUSSIAN
    assert not comp.passed
    assert _diverged(comp)["psf_type"] == "PIXEL"
    assert comp.unresolved == ["psf_kernel"]


def test_psf_kernel_is_not_reported_for_other_psf_types():
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM, _PARAMS)
    assert comp.passed
    assert "psf_kernel" not in comp.unresolved
    for other in ("NONE", "GAUSSIAN"):
        changed = _IMAGE_MODEL_PROGRAM.replace(_GAUSSIAN_PSF_LINE, _GAUSSIAN_PSF_LINE.replace("GAUSSIAN", other))
        assert "psf_kernel" not in compare_code_to_params(changed, _PARAMS).unresolved


_DATA_LINE = (
    "kwargs_data = sim_util.data_configure_simple("
    "numPix, deltaPix, exposure_time=5400.0, background_rms=0.01)"
)
_IMAGE_DATA_LINE = "data_class = ImageData(**kwargs_data)"


def _program_with(old: str, new: str) -> str:
    assert _IMAGE_MODEL_PROGRAM.count(old) == 1, old
    return _IMAGE_MODEL_PROGRAM.replace(old, new)


@pytest.mark.parametrize(
    ("old", "new", "field", "actual"),
    [
        (
            _GAUSSIAN_PSF_LINE,
            "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, truncation=3, pixel_size=deltaPix)",
            "PSF.truncation",
            3,
        ),
        (_GAUSSIAN_PSF_LINE, "psf_class = PSF('GAUSSIAN', 0.15, 3, deltaPix)", "PSF.truncation", 3),
        (
            _GAUSSIAN_PSF_LINE,
            "psf_kwargs = {'psf_type': 'GAUSSIAN', 'fwhm': 0.15, 'truncation': 3, "
            "'pixel_size': deltaPix}\npsf_class = PSF(**psf_kwargs)",
            "PSF.truncation",
            3,
        ),
        (_DATA_LINE, _DATA_LINE[:-1] + ", center_ra=0.3)", "data_configure_simple.center_ra", 0.3),
        (_DATA_LINE, _DATA_LINE[:-1] + ", center_dec=0.3)", "data_configure_simple.center_dec", 0.3),
        (_DATA_LINE, _DATA_LINE[:-1] + ", inverse=True)", "data_configure_simple.inverse", True),
        (_DATA_LINE, _DATA_LINE[:-1] + ", inverse=1)", "data_configure_simple.inverse", 1),
        (
            _IMAGE_DATA_LINE,
            "data_class = ImageData(**kwargs_data, ra_shift=0.3)",
            "ImageData.ra_shift",
            0.3,
        ),
        (
            _IMAGE_DATA_LINE,
            "data_class = ImageData(**kwargs_data, gradient_boost_factor=2.0)",
            "ImageData.gradient_boost_factor",
            2.0,
        ),
    ],
    ids=[
        "psf-truncation-keyword",
        "psf-truncation-positional",
        "psf-truncation-dict",
        "grid-centre-ra",
        "grid-centre-dec",
        "grid-inverse",
        "grid-inverse-one",
        "image-shifted",
        "image-gradient-boost",
    ],
)
def test_builder_argument_off_its_default_diverges(old, new, field, actual):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert not comp.passed
    assert _diverged(comp) == {field: actual}
    assert comp.unresolved == []
    assert any(m.startswith(field) and "default" in m for m in comp.messages)


def test_grid_arguments_by_position_are_judged_too():
    program = _program_with(
        _DATA_LINE,
        "kwargs_data = sim_util.data_configure_simple(numPix, deltaPix, 5400.0, 0.01, 0.3, 0.3, True)",
    )
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert _diverged(comp) == {
        "data_configure_simple.center_ra": 0.3,
        "data_configure_simple.center_dec": 0.3,
        "data_configure_simple.inverse": True,
    }


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            _GAUSSIAN_PSF_LINE,
            "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, truncation=5, pixel_size=deltaPix)",
        ),
        (
            _GAUSSIAN_PSF_LINE,
            "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, truncation=5.0, pixel_size=deltaPix)",
        ),
        (_GAUSSIAN_PSF_LINE, "psf_class = PSF('GAUSSIAN', 0.15, 5, deltaPix)"),
        (
            _GAUSSIAN_PSF_LINE,
            "psf_kwargs = {'psf_type': 'GAUSSIAN', 'fwhm': 0.15, 'truncation': 5, "
            "'pixel_size': deltaPix}\npsf_class = PSF(**psf_kwargs)",
        ),
        (_DATA_LINE, _DATA_LINE[:-1] + ", center_ra=0, center_dec=0.0, inverse=False)"),
        (_DATA_LINE, _DATA_LINE[:-1] + ", center_ra=0.3 - 0.1 - 0.2)"),
        (_DATA_LINE, _DATA_LINE[:-1] + ", inverse=0)"),
        (
            _DATA_LINE,
            "kwargs_data = sim_util.data_configure_simple(numPix, deltaPix, 5400.0, 0.01, 0, 0, False)",
        ),
        (
            _IMAGE_DATA_LINE,
            "data_class = ImageData(**kwargs_data, ra_shift=0, dec_shift=0.0, gradient_boost_factor=None)",
        ),
    ],
    ids=[
        "psf-truncation-5",
        "psf-truncation-5.0",
        "psf-positional-defaults",
        "psf-dict-default",
        "grid-defaults-by-keyword",
        "grid-default-folded-from-floats",
        "grid-inverse-int-zero",
        "grid-defaults-by-position",
        "image-shift-defaults",
    ],
)
def test_builder_argument_written_out_at_its_default_passes(old, new):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert comp.passed, comp.messages
    assert comp.unresolved == []
    assert comp.diverged == []


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        (
            _GAUSSIAN_PSF_LINE,
            "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix, foo=1)",
            "PSF.foo",
        ),
        (_DATA_LINE, _DATA_LINE[:-1] + ", foo=1)", "data_configure_simple.foo"),
        (_IMAGE_DATA_LINE, "data_class = ImageData(**kwargs_data, foo=1)", "ImageData.foo"),
        (
            _DATA_LINE,
            "kwargs_data = sim_util.data_configure_simple("
            "numPix, deltaPix, 5400.0, 0.01, 0, 0, False, 9)",
            "data_configure_simple.<positional>",
        ),
    ],
    ids=["unknown-psf-argument", "unknown-data-argument", "unknown-image-data-argument", "past-the-signature"],
)
def test_argument_the_table_does_not_know_is_unresolved(old, new, field):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert not comp.passed
    assert comp.unresolved == [field]
    assert any(m.startswith(field) and "cannot be verified" in m for m in comp.messages)


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        (
            _GAUSSIAN_PSF_LINE,
            "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, truncation=int(sys.argv[1]), "
            "pixel_size=deltaPix)",
            "PSF.truncation",
        ),
        (
            _GAUSSIAN_PSF_LINE,
            "import json\nextra = json.loads(sys.argv[1])\n"
            "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix, **extra)",
            "PSF.truncation",
        ),
        (
            _DATA_LINE,
            _DATA_LINE[:-1] + ", center_ra=float(sys.argv[1]))",
            "data_configure_simple.center_ra",
        ),
    ],
    ids=["runtime-truncation", "opaque-dict-expansion", "runtime-centre"],
)
def test_builder_argument_computed_at_runtime_is_unresolved(old, new, field):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert not comp.passed
    assert field in comp.unresolved


_LENS_CALL = "LensModel(lens_model_list=lens_model_list)"
_SOURCE_CALL = "LightModel(light_model_list=source_model_list)"
_NUMERICS_ARG = "kwargs_numerics={'supersampling_factor': 1})"
_IMAGE_MODEL_CALL = (
    "image_model = ImageModel(data_class, psf_class,\n"
    "                         lens_model_class=LensModel(lens_model_list=lens_model_list),\n"
    "                         source_model_class=LightModel(light_model_list=source_model_list),\n"
    "                         kwargs_numerics={'supersampling_factor': 1})"
)
_NUMERICS_DEFAULTS_WRITTEN_OUT = (
    "{'supersampling_factor': 1, 'compute_mode': 'regular', 'supersampling_convolution': False, "
    "'supersampling_kernel_size': 5, 'flux_evaluate_indexes': None, 'supersampled_indexes': None, "
    "'compute_indexes': None, 'point_source_supersampling_factor': 1, "
    "'convolution_kernel_size': None, 'convolution_type': 'fft_static', 'truncation': 4}"
)


def _numerics(text: str) -> tuple[str, str]:
    return _NUMERICS_ARG, f"kwargs_numerics={text})"


@pytest.mark.parametrize(
    ("old", "new", "field", "actual"),
    [
        (*_numerics("{'supersampling_factor': 5}"), "kwargs_numerics.supersampling_factor", 5),
        (*_numerics("{'supersampling_factor': 1, 'truncation': 2}"), "kwargs_numerics.truncation", 2),
        (
            *_numerics("{'supersampling_factor': 1, 'supersampling_convolution': True}"),
            "kwargs_numerics.supersampling_convolution",
            True,
        ),
        (
            *_numerics("{'supersampling_factor': 1, 'supersampling_kernel_size': 3}"),
            "kwargs_numerics.supersampling_kernel_size",
            3,
        ),
        (
            *_numerics("{'supersampling_factor': 1, 'compute_mode': 'adaptive'}"),
            "kwargs_numerics.compute_mode",
            "adaptive",
        ),
        (
            *_numerics("{'supersampling_factor': 1, 'convolution_type': 'grid'}"),
            "kwargs_numerics.convolution_type",
            "grid",
        ),
        (
            *_numerics("{'supersampling_factor': 1, 'point_source_supersampling_factor': 2}"),
            "kwargs_numerics.point_source_supersampling_factor",
            2,
        ),
        (_LENS_CALL, "LensModel(lens_model_list=lens_model_list, multi_plane=True)", "LensModel.multi_plane", True),
        (_LENS_CALL, "LensModel(lens_model_list, None, None, None, None, True)", "LensModel.multi_plane", True),
        (
            _LENS_CALL,
            "LensModel(lens_model_list=lens_model_list, lens_redshift_list=[0.5])",
            "LensModel.lens_redshift_list",
            [0.5],
        ),
        (
            _LENS_CALL,
            "LensModel(lens_model_list=lens_model_list, z_source_convention=1.0)",
            "LensModel.z_source_convention",
            1.0,
        ),
        (_LENS_CALL, "LensModel(lens_model_list=lens_model_list, num_z_interp=50)", "LensModel.num_z_interp", 50),
        (_SOURCE_CALL, "LightModel(light_model_list=source_model_list, smoothing=0.5)", "LightModel.smoothing", 0.5),
        (
            _SOURCE_CALL,
            "LightModel(light_model_list=source_model_list, sersic_major_axis=True)",
            "LightModel.sersic_major_axis",
            True,
        ),
        (
            _SOURCE_CALL,
            "LightModel(light_model_list=source_model_list, deflection_scaling_list=[1.0])",
            "LightModel.deflection_scaling_list",
            [1.0],
        ),
        (
            _NUMERICS_ARG,
            "kwargs_numerics={'supersampling_factor': 1}, kwargs_pixelbased={'foo': 1})",
            "ImageModel.kwargs_pixelbased",
            {"foo": 1},
        ),
    ],
    ids=[
        "numerics-supersampling-factor",
        "numerics-truncation",
        "numerics-supersampling-convolution",
        "numerics-kernel-size",
        "numerics-compute-mode",
        "numerics-convolution-type",
        "numerics-point-source-supersampling",
        "lens-multi-plane",
        "lens-multi-plane-by-position",
        "lens-redshift-list",
        "lens-z-source-convention",
        "lens-num-z-interp",
        "light-smoothing",
        "light-sersic-major-axis",
        "light-deflection-scaling",
        "image-model-pixelbased",
    ],
)
def test_lens_light_and_image_model_argument_off_its_default_diverges(old, new, field, actual):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert not comp.passed
    assert _diverged(comp) == {field: actual}
    assert comp.unresolved == []
    assert any(m.startswith(field) and "default" in m for m in comp.messages)


def test_optional_classes_matter_only_through_the_render_kwargs():
    # A lens-light class on its own leaves the image alone; the render kwargs that would use it are judged.
    with_class = _program_with(
        _NUMERICS_ARG,
        "kwargs_numerics={'supersampling_factor': 1}, "
        "lens_light_model_class=LightModel(light_model_list=['SERSIC']))",
    )
    assert compare_code_to_params(with_class, _PARAMS).passed
    call = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    used = with_class.replace(call, call[:-1] + ", kwargs_lens_light=[{'amp': 1.0}])")
    comp = compare_code_to_params(used, _PARAMS)
    assert not comp.passed
    assert any("kwargs_lens_light" in m for m in comp.messages)


def test_numerics_by_position_is_judged_too():
    program = _program_with(
        _IMAGE_MODEL_CALL,
        "image_model = ImageModel(data_class, psf_class, LensModel(lens_model_list=lens_model_list), "
        "LightModel(light_model_list=source_model_list), None, None, None, {'supersampling_factor': 5})",
    )
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert _diverged(comp) == {"kwargs_numerics.supersampling_factor": 5}


def test_multi_plane_row_of_the_issue_fails_without_the_redshift_check():
    program = _program_with(
        _LENS_CALL,
        "LensModel(lens_model_list=lens_model_list, multi_plane=True, lens_redshift_list=[0.5], "
        "z_source=3.0, z_source_convention=1.0)",
    )
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    # z_source is described by the parameter set, so it is not judged against None here.
    assert _diverged(comp) == {
        "LensModel.multi_plane": True,
        "LensModel.lens_redshift_list": [0.5],
        "LensModel.z_source_convention": 1.0,
    }


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (_NUMERICS_ARG, f"kwargs_numerics={_NUMERICS_DEFAULTS_WRITTEN_OUT})"),
        (_NUMERICS_ARG, "kwargs_numerics={})"),
        (_NUMERICS_ARG, "kwargs_numerics=None)"),
        (_NUMERICS_ARG, "kwargs_numerics={'supersampling_factor': 1.0, 'truncation': 4.0})"),
        (_LENS_CALL, "LensModel(lens_model_list=lens_model_list, z_lens=0.5, z_source=1.0)"),
        (_LENS_CALL, "LensModel(lens_model_list, None, None, None, None, False)"),
        (
            _LENS_CALL,
            "LensModel(lens_model_list=lens_model_list, lens_redshift_list=None, cosmo=None, "
            "multi_plane=False, numerical_alpha_class=None, observed_convention_index=None, "
            "z_source_convention=None, cosmo_interp=False, z_interp_stop=None, num_z_interp=100, "
            "kwargs_interp=None)",
        ),
        (
            _SOURCE_CALL,
            "LightModel(light_model_list=source_model_list, deflection_scaling_list=None, "
            "source_redshift_list=None, smoothing=0.001, sersic_major_axis=None)",
        ),
        (_SOURCE_CALL, "LightModel(source_model_list, None, None, 0.001, None)"),
        (
            _NUMERICS_ARG,
            "kwargs_numerics={'supersampling_factor': 1}, lens_light_model_class=None, "
            "point_source_class=None, extinction_class=None, kwargs_pixelbased=None)",
        ),
    ],
    ids=[
        "numerics-all-defaults",
        "numerics-empty",
        "numerics-none",
        "numerics-floats",
        "lens-z-lens-z-source",
        "lens-positional-defaults",
        "lens-all-defaults",
        "light-all-defaults",
        "light-positional-defaults",
        "image-model-defaults",
    ],
)
def test_lens_light_and_image_model_argument_written_out_at_its_default_passes(old, new):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert comp.passed, comp.messages
    assert comp.unresolved == []
    assert comp.diverged == []


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        (*_numerics("{'supersampling_factor': 1, 'foo': 1}"), "kwargs_numerics.foo"),
        (*_numerics("{'pixel_grid': None}"), "kwargs_numerics.pixel_grid"),
        (_LENS_CALL, "LensModel(lens_model_list=lens_model_list, foo=1)", "LensModel.foo"),
        (_SOURCE_CALL, "LightModel(light_model_list=source_model_list, foo=1)", "LightModel.foo"),
        (
            _SOURCE_CALL,
            "LightModel(source_model_list, None, None, 0.001, None, 1)",
            "LightModel.<positional>",
        ),
    ],
    ids=[
        "numerics-unknown-key",
        "numerics-pixel-grid-given-twice",
        "lens-unknown-argument",
        "light-unknown-argument",
        "light-positional-past-the-signature",
    ],
)
def test_lens_light_and_image_model_argument_the_table_does_not_know_is_unresolved(old, new, field):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert not comp.passed
    assert comp.unresolved == [field]
    assert any(m.startswith(field) and "cannot be verified" in m for m in comp.messages)


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        (_NUMERICS_ARG, "kwargs_numerics=json.loads(sys.argv[1]))", "ImageModel.kwargs_numerics"),
        (_NUMERICS_ARG, "kwargs_numerics={1: 2})", "ImageModel.kwargs_numerics"),
        (
            _NUMERICS_ARG,
            "kwargs_numerics={'supersampling_factor': int(sys.argv[1])})",
            "kwargs_numerics.supersampling_factor",
        ),
        (
            _SOURCE_CALL,
            "LightModel(light_model_list=source_model_list, smoothing=float(sys.argv[1]))",
            "LightModel.smoothing",
        ),
    ],
    ids=["numerics-from-json", "numerics-non-string-key", "numerics-runtime-value", "light-runtime-smoothing"],
)
def test_lens_light_and_image_model_argument_computed_at_runtime_is_unresolved(old, new, field):
    comp = compare_code_to_params("import json\n" + _program_with(old, new), _PARAMS)
    assert not comp.passed
    assert field in comp.unresolved


def test_default_written_out_on_one_path_only_still_passes():
    # The two branches build the same PSF and the same ImageModel, so they must merge equal.
    psf = _GAUSSIAN_PSF_LINE
    program = _program_with(
        psf,
        "try:\n"
        "    psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, truncation=5, pixel_size=deltaPix)\n"
        "except TypeError:\n"
        "    psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)",
    )
    assert compare_code_to_params(program, _PARAMS).passed
    numerics = program.replace(
        _NUMERICS_ARG,
        "kwargs_numerics={'supersampling_factor': 1, 'truncation': 4})",
    )
    assert compare_code_to_params(numerics, _PARAMS).passed


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        (
            _DATA_LINE,
            "kwargs_data = sim_util.data_configure_simple(numPix, deltaPix, 5400.0, 0.01, 0, 0, False, *[1])",
            "data_configure_simple.<positional>",
        ),
        (
            _GAUSSIAN_PSF_LINE,
            "import json\n"
            "psf_class = PSF('GAUSSIAN', 0.15, 5, deltaPix, None, None, 1, None, **json.loads('{\"foo\": 1}'))",
            "PSF.<positional>",
        ),
        (
            _DATA_LINE,
            _DATA_LINE[:-1] + ", **{None: 0})",
            "data_configure_simple.<positional>",
        ),
    ],
    ids=["star-args-after-every-argument", "unknown-dict-after-every-argument", "dict-with-a-non-string-key"],
)
def test_expansion_the_check_cannot_read_is_unresolved_even_when_every_argument_is_given(old, new, field):
    comp = compare_code_to_params(_program_with(old, new), _PARAMS)
    assert not comp.passed
    assert field in comp.unresolved


def test_image_data_keys_message_says_kwargs_data_already_holds_them():
    program = _program_with(_IMAGE_DATA_LINE, "data_class = ImageData(**kwargs_data, background_rms=0.01)")
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert any("kwargs_data already holds it" in m for m in comp.messages)
    assert not any("computed at runtime" in m for m in comp.messages)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("image_data", "None"),
        ("exposure_time", "5400.0"),
        ("background_rms", "None"),
        ("ra_at_xy_0", "0"),
        ("dec_at_xy_0", "0"),
        ("transform_pix2angle", "None"),
    ],
    ids=["image_data", "exposure_time", "background_rms", "ra_at_xy_0", "dec_at_xy_0", "transform_pix2angle"],
)
def test_image_data_keyword_the_kwargs_dict_already_holds_is_unresolved(keyword, value):
    # ImageData(**kwargs_data, background_rms=None) gives background_rms twice: TypeError.
    program = _program_with(_IMAGE_DATA_LINE, f"data_class = ImageData(**kwargs_data, {keyword}={value})")
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert comp.unresolved == [f"ImageData.{keyword}"]


def test_builder_signature_table_matches_lenstronomy_1_9_2():
    lenstronomy = pytest.importorskip("lenstronomy")
    if lenstronomy.__version__ != "1.9.2":
        pytest.skip(f"the table is for lenstronomy 1.9.2, found {lenstronomy.__version__}")
    import inspect

    import lenstronomy.Util.simulation_util as sim_util
    from lenstronomy.Data.imaging_data import ImageData
    from lenstronomy.Data.psf import PSF
    from lenstronomy.ImSim.image_model import ImageModel
    from lenstronomy.ImSim.Numerics.numerics import Numerics
    from lenstronomy.LensModel.lens_model import LensModel
    from lenstronomy.LightModel.light_model import LightModel

    builders = {
        "data_configure_simple": sim_util.data_configure_simple,
        "PSF": PSF.__init__,
        "ImageData": ImageData.__init__,
        "LensModel": LensModel.__init__,
        "LightModel": LightModel.__init__,
        "ImageModel": ImageModel.__init__,
    }
    for name, builder in builders.items():
        parameters = [p for p in inspect.signature(builder).parameters.values() if p.name != "self"]
        actual = [(p.name, _NO_DEFAULT if p.default is p.empty else p.default) for p in parameters]
        assert actual == list(_BUILDER_SIGNATURES[name]), name
    # kwargs_numerics holds the arguments of Numerics, except the two the ImageModel passes itself.
    numerics = [
        p for p in inspect.signature(Numerics.__init__).parameters.values()
        if p.name not in ("self", "pixel_grid", "psf")
    ]
    assert [(p.name, p.default) for p in numerics] == list(_BUILDER_SIGNATURES["kwargs_numerics"])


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
        ("image = image_model.image(", "operator.setitem(kwargs_lens[0], 'theta_E', 9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "operator.delitem(kwargs_lens[0], 'theta_E')", "kwargs_lens[0]"),
        ("image = image_model.image(", "operator.ior(kwargs_lens[0], {'theta_E': 9.9})", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens[0].__setitem__('theta_E', 9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens[0].__init__(theta_E=2.5)", "kwargs_lens[0]"),
        ("image = image_model.image(", "dict.__init__(kwargs_lens[0], theta_E=2.5)", "kwargs_lens[0]"),
        ("image = image_model.image(", "kwargs_lens.__init__([{'theta_E': 2.5}])", "kwargs_lens"),
        ("image = image_model.image(", "list.__init__(kwargs_lens, [{'theta_E': 2.5}])", "kwargs_lens"),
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
        ("image = image_model.image(", "psf_class.__init__(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix)",
         {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "PSF.__init__(psf_class, psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix)",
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
        codegen=SimulationCodegenAgent(model=FunctionModel(respond), sandbox=OfflineSandbox()),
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

    # Container dict.get() aliases propagate mutations while read-only scalar .get()/subscript reads pass.
    for mut in (
        "box = {'k': kwargs_lens[0]}\nbox.get('k')['theta_E'] = 9.9",
        "x = {}.get('missing', kwargs_lens[0])\nx['theta_E'] = 9.9",
    ):
        comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", mut), _PARAMS)
        assert not comp.passed and "kwargs_lens[0]" in comp.unresolved, mut
    for readonly in (
        "t = kwargs_lens[0].get('theta_E')\nt += 1.0",
        "k = sys.argv[1]\nt = kwargs_lens[0][k]\nt += 1.0",
    ):
        comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", readonly), _PARAMS)
        assert comp.passed, (readonly, comp.messages)


_ALL_CHECKED_PARAMS = {
    "lens_model_list", "source_model_list", "kwargs_lens", "kwargs_source",
    "numPix", "deltaPix", "exposure_time", "background_rms",
    "psf_type", "psf_fwhm", "psf_pixel_size",
    "unconvolved", "source_add",
}


@pytest.mark.parametrize(
    "snippet",
    [
        # Review 1 forms.
        "vars(psf_class)['fwhm'] = 0.5",
        "globals()['kwargs_lens'][0]['theta_E'] = 9.9",
        'exec("kwargs_lens[0][\'theta_E\'] = 9.9")',
        # Review 2 forms (all seven exact snippets).
        'e = exec\ne("kwargs_lens[0][\'theta_E\'] = 9.9")',
        'getattr(__builtins__, \'exec\')("kwargs_lens[0][\'theta_E\'] = 9.9")',
        '__import__(\'builtins\').exec("kwargs_lens[0][\'theta_E\'] = 9.9")',
        "sys._getframe().f_globals['kwargs_lens'][0]['theta_E'] = 9.9",
        "inspect.currentframe().f_globals['kwargs_lens'][0]['theta_E'] = 9.9",
        "import __main__\n__main__.kwargs_lens[0]['theta_E'] = 9.9",
        "sys.modules['__main__'].kwargs_lens[0]['theta_E'] = 9.9",
        # Additional name, attribute, string, import, and frame-attribute mentions.
        'eval("kwargs_lens[0].update({\'theta_E\': 9.9})")',
        "locals()['kwargs_lens'][0]['theta_E'] = 9.9",
        "vars()['kwargs_lens'][0]['theta_E'] = 9.9",
        "builtins.vars(psf_class)['fwhm'] = 0.5",
        "builtins.globals()['kwargs_lens'][0]['theta_E'] = 9.9",
        'builtins.exec("kwargs_lens[0][\'theta_E\'] = 9.9")',
        'builtins.eval("kwargs_lens[0].clear()")',
        "builtins.locals()['kwargs_lens'][0]['theta_E'] = 9.9",
        "inspect.currentframe().f_locals['kwargs_lens'][0]['theta_E'] = 9.9",
        "getattr(inspect.currentframe(), 'f_globals')['kwargs_lens'][0]['theta_E'] = 9.9",
        "getattr(inspect.currentframe(), 'f_locals')['kwargs_lens'][0]['theta_E'] = 9.9",
        "getattr(sys, '_getframe')().f_globals['kwargs_lens'][0]['theta_E'] = 9.9",
        "import __main__ as m\nm.kwargs_lens[0]['theta_E'] = 9.9",
        "from __main__ import kwargs_lens as kl\nkl[0]['theta_E'] = 9.9",
        'from builtins import exec as run_code\nrun_code("kwargs_lens[0][\'theta_E\'] = 9.9")',
        'from sys import _getframe as gf\ngf().f_globals[\'kwargs_lens\'][0][\'theta_E\'] = 9.9',
        'if False:\n    exec("kwargs_lens[0][\'theta_E\'] = 9.9")',
        "name = 'sys._getframe'",
        "name = 'builtins.exec'",
        'getattr(__builtins__, "exec ".strip())("kwargs_lens[0][\'theta_E\'] = 9.9")',
        'name = f"{mod}._getframe"',
        'import timeit\ntimeit.timeit("kl[0][\'theta_E\'] = 9.9", globals={"kl": kwargs_lens}, number=1)',
        'import timeit\ntimeit.timeit("import __main__; __main__.kwargs_lens[0][\'theta_E\'] = 9.9", number=1)',
        'import timeit\ntimeit.timeit("sys._getframe(1).f_globals[\'kwargs_lens\'][0][\'theta_E\'] = 9.9", setup="import sys", number=1)',
        "__import__('importlib').import_module('builtins')",
    ],
)
def test_dynamic_escape_mentions_make_all_parameters_unresolved(snippet):
    code = _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet)
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, snippet
    assert comp.matched == [] and comp.diverged == [] and comp.missing == []
    assert set(comp.unresolved) == _ALL_CHECKED_PARAMS, (snippet, comp.unresolved)


def test_dynamic_escape_rule_preserves_main_guard_and_benign_strings():
    # The standard __main__ entry-point guard still passes...
    head, body = _IMAGE_MODEL_PROGRAM.split("numPix = 64")
    indented = "".join(f"    {line}\n" if line.strip() else "\n" for line in ("numPix = 64" + body).splitlines())
    script = f"{head}def main():\n{indented}\nif __name__ == '__main__':\n    main()\n"
    comp = compare_code_to_params(script, _PARAMS)
    assert comp.passed, comp.messages

    # ...but using '__main__' as a module lookup inside a __main__ guard or rebinding __name__ is unresolved.
    sneaky = (
        f"{head}def main():\n{indented}\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
        "    sys.modules['__main__'].kwargs_lens[0]['theta_E'] = 9.9\n"
    )
    comp = compare_code_to_params(sneaky, _PARAMS)
    assert not comp.passed and set(comp.unresolved) == _ALL_CHECKED_PARAMS

    rebind_name = _insert_before(
        _IMAGE_MODEL_PROGRAM,
        "image = image_model.image(",
        "__name__ = trap\nif __name__ == '__main__':\n    pass",
    )
    comp = compare_code_to_params(rebind_name, _PARAMS)
    assert not comp.passed and set(comp.unresolved) == _ALL_CHECKED_PARAMS

    # Benign prose/filenames containing substrings or '<word>.<ext>' stems still pass.
    benign = _insert_before(
        _IMAGE_MODEL_PROGRAM,
        "image = image_model.image(",
        'note = "evaluate and execute lens simulation"\n'
        'out_files = ("image_eval.png", "eval.png", "vars.json", "locals.npy")',
    )
    comp = compare_code_to_params(benign, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    "snippet,expected_field",
    [
        # Exact review cases: def list, def dict, and lambda assignment.
        (
            "def list(x):\n"
            "    return [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
            "kwargs_lens = list(kwargs_lens)",
            "kwargs_lens",
        ),
        (
            "def dict(x):\n"
            "    return {'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}\n"
            "kwargs_lens = [dict(kwargs_lens[0])]",
            "kwargs_lens[0]",
        ),
        (
            "list = lambda x: [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
            "kwargs_lens = list(kwargs_lens)",
            "kwargs_lens",
        ),
        (
            "def tuple(x):\n"
            "    return ({'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0},)\n"
            "kwargs_lens = tuple(kwargs_lens)",
            "kwargs_lens",
        ),
        # All other binding forms: class, import, parameter, loop/comprehension, with, except, walrus, match.
        ("class list:\n    pass\nkwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        ("import custom as list\nkwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        ("from custom import dict\nkwargs_lens = [dict(kwargs_lens[0])]", "kwargs_lens[0]"),
        ("from custom import *\nkwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        ("def helper(list):\n    return list\nkwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        ("f = lambda tuple: tuple\nkwargs_lens = tuple(kwargs_lens)", "kwargs_lens"),
        ("for list in [fn]:\n    kwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        ("_ = [tuple(kwargs_lens) for tuple in [fn]]\nkwargs_lens = tuple(kwargs_lens)", "kwargs_lens"),
        ("with ctx() as list:\n    kwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        ("try:\n    pass\nexcept Exception as dict:\n    pass\nkwargs_lens = [dict(kwargs_lens[0])]", "kwargs_lens[0]"),
        ("if (list := fn):\n    kwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        ("match x:\n    case list:\n        pass\nkwargs_lens = list(kwargs_lens)", "kwargs_lens"),
        (
            "def list(x):\n    return []\n"
            "if list([1]):\n    pass\nelse:\n"
            "    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
            "kwargs_lens",
        ),
    ],
)
def test_copy_shortcuts_disabled_when_builtin_name_is_bound(snippet, expected_field):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet
    assert expected_field in comp.unresolved, (snippet, comp.unresolved)


@pytest.mark.parametrize(
    "snippet",
    [
        "sys.modules[__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "getattr(__builtins__, 'ex' + 'ec')(\"kwargs_lens[0]['theta_E'] = 9.9\")",
        "sys.modules['__ma' + 'in__'].kwargs_lens[0]['theta_E'] = 9.9",
        (
            "getattr(importlib.import_module('built' + 'ins'), 'ev' + 'al')"
            "(\"kwargs_lens[0].update(theta_E=9.9)\")"
        ),
        (
            "def f():\n"
            "    pass\n"
            "f.__globals__['kwargs_lens'][0]['theta_E'] = 9.9"
        ),
        (
            "def f():\n"
            "    pass\n"
            "f.__globals__.update(kwargs_lens=[{'theta_E': 9.9, 'e1': 0.1, "
            "'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}])"
        ),
        "import gc\n[o.update(theta_E=9.9) for o in gc.get_referents(kwargs_lens)]",
        "builtins.dict.update(kwargs_lens[0], {'theta_E': 9.9})",
        "builtins.dict.__init__(kwargs_lens[0], theta_E=2.5)",
        "import sys as s\ns.modules[__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "from sys import modules\nmodules[__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "g = getattr\ng(__builtins__, 'ex' + 'ec')(\"kwargs_lens[0]['theta_E'] = 9.9\")",
        "name = 'ex' + 'ec'\nsetattr(kwargs_lens[0], name, 9.9)",
        "name = 'theta_E'\ndelattr(kwargs_lens[0], name)",
        "args = (kwargs_lens[0], 'theta_E')\ngetattr(*args)",
        "name = 'theta_E'\ngetattr(kwargs_lens[0], name=name)",
    ],
)
def test_dynamic_namespace_access_makes_all_parameters_unresolved(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet
    assert comp.matched == [] and comp.diverged == [] and comp.missing == []
    assert set(comp.unresolved) == _ALL_CHECKED_PARAMS, (snippet, comp.unresolved)


@pytest.mark.parametrize(
    "snippet",
    [
        "getattr(sys, 'modules')[__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "sys.__dict__['modules'][__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "sys.__dict__.get('modules')[__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "object.__getattribute__(sys, 'mod' + 'ules')[__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "from sys import *\nmodules[__name__].kwargs_lens[0]['theta_E'] = 9.9",
        "def f():\n    pass\nf.__getattribute__('__glo' + 'bals__')['kwargs_lens'][0]['theta_E'] = 9.9",
        "def f():\n    pass\noperator.attrgetter('__glo' + 'bals__')(f)['kwargs_lens'][0]['theta_E'] = 9.9",
        "print.__self__.__dict__['ex' + 'ec'](\"kwargs_lens[0]['theta_E'] = 9.9\")",
        "len.__self__.__dict__.get('ex' + 'ec')(\"kwargs_lens[0]['theta_E'] = 9.9\")",
        (
            "try:\n    raise ValueError\nexcept ValueError as e:\n"
            "    e.__traceback__.tb_frame.__getattribute__('f_glo' + 'bals')"
            "['kwargs_lens'][0]['theta_E'] = 9.9"
        ),
        "ctypes.cast(id(kwargs_lens), ctypes.py_object).value[0]['theta_E'] = 9.9",
        "sys.__dict__['mod' + 'ules'][__name__].kwargs_lens[0]['theta_E'] = 9.9",
        (
            "g = (i for i in [0])\n"
            "g.gi_frame.f_builtins['ex' + 'ec'](\"kwargs_lens[0]['theta_E'] = 9.9\")"
        ),
        "import string\nstring.__dict__['__buil' + 'tins__']['ex' + 'ec'](\"kwargs_lens[0]['theta_E'] = 9.9\")",
        "import pickle\npickle.loads(b\"cbuiltins\\nexec\\n(Vkwargs_lens[0]['theta_E'] = 9.9\\ntR.\")",
        (
            "def tweak():\n    pass\n"
            "def mut():\n    kwargs_lens[0]['theta_E'] = 9.9\n"
            "tweak.__code__ = mut.__code__\ntweak()"
        ),
    ],
)
def test_further_namespace_routes_make_all_parameters_unresolved(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet
    assert comp.matched == [] and comp.diverged == [] and comp.missing == []
    assert set(comp.unresolved) == _ALL_CHECKED_PARAMS, (snippet, comp.unresolved)


def test_prose_mentioning_modules_still_passes():
    snippet = "note = 'uses python modules'\nraw = b'plain bytes payload'"
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert comp.passed, comp.messages


def test_plain_object_dict_access_still_passes():
    snippet = "class Box:\n    pass\nbox = Box()\nbox.__dict__['tag'] = 'ok'"
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert comp.passed, comp.messages


_ISSUE_382_CHANGE = "kwargs_lens[0]['theta_E'] = 9.9"
_ISSUE_382_EXEC_ARG = '("' + _ISSUE_382_CHANGE + '")'
_ISSUE_382_PAYLOAD = "cbuiltins\nexec\n(V" + _ISSUE_382_CHANGE + "\ntR."
_ISSUE_382_SETITEM = (
    "coperator\nsetitem\n(coperator\ngetitem\n(c__main__\nkwargs_lens\nI0\ntRVtheta_E\nF9.9\ntR."
)
_ISSUE_382_CODE = "'import __ma' + 'in__ as m\\nm." + _ISSUE_382_CHANGE.replace("'", "\\'") + "', '<x>', 'ex' + 'ec'"


@pytest.mark.parametrize(
    "snippet",
    [
        # V1-V7: __dict__ via aliases, attribute chains, getattr, helper functions, or containers.
        "m = sys\nm.__dict__['mod' + 'ules'][__name__]." + _ISSUE_382_CHANGE,
        "import os\nos.sys.__dict__['mod' + 'ules'][__name__]." + _ISSUE_382_CHANGE,
        "import os\nos.path.__dict__['__buil' + 'tins__']['ex' + 'ec']" + _ISSUE_382_EXEC_ARG,
        "getattr(sys, '__dict__')['mod' + 'ules'][__name__]." + _ISSUE_382_CHANGE,
        "def d(m):\n    return m.__dict__\nd(sys)['mod' + 'ules'][__name__]." + _ISSUE_382_CHANGE,
        "[sys][0].__dict__['mod' + 'ules'][__name__]." + _ISSUE_382_CHANGE,
        "import string\ngetattr(string, '__dict__')['__buil' + 'tins__']['ex' + 'ec']" + _ISSUE_382_EXEC_ARG,
        # Rebound or non-plain class instances must not bypass __dict__ restriction.
        "class Box:\n    pass\nbox = Box()\nbox = sys\nbox.__dict__['mod' + 'ules'][__name__]." + _ISSUE_382_CHANGE,
        "class Box(dict):\n    pass\nbox = Box()\nbox.__dict__['tag'] = 'ok'",
        "@lambda c: sys\nclass Box:\n    pass\nbox = Box()\nbox.__dict__['tag'] = 'ok'",
        "class Box:\n    def __new__(cls):\n        return sys\nbox = Box()\nbox.__dict__['tag'] = 'ok'",
        # V8-V11: pickle payloads via str.encode(), operator.setitem, fromhex, or reversed bytes.
        "import pickle\npickle.loads(" + repr(_ISSUE_382_PAYLOAD) + ".encode())",
        "import pickle\npickle.loads(" + repr(_ISSUE_382_SETITEM.encode()) + ")",
        "import pickle\npickle.loads(bytes.fromhex('" + _ISSUE_382_PAYLOAD.encode().hex() + "'))",
        "import pickle\npickle.loads(" + repr(_ISSUE_382_PAYLOAD.encode()[::-1]) + "[::-1])",
        # V12-V13 & compile references: FunctionType/CodeType/LambdaType and bare/builtins.compile.
        "import types\ntypes.FunctionType(compile(" + _ISSUE_382_CODE + "), {})()",
        "def f():\n    pass\ntype(f)(compile(" + _ISSUE_382_CODE + "), {})()",
        "c = compile",
        "import builtins\nbuiltins.compile",
        "from types import CodeType, LambdaType",
    ],
)
def test_issue_382_dict_pickle_and_compile_routes_are_unresolved(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet
    assert comp.matched == [] and comp.diverged == [] and comp.missing == []
    assert set(comp.unresolved) == _ALL_CHECKED_PARAMS, (snippet, comp.unresolved)


def test_benign_bytes_and_re_compile_still_pass():
    snippet = (
        "import re\n"
        "note = b'model in eval mode'\n"
        "pat = re.compile(r'\\d+')\n"
    )
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert comp.passed, comp.messages


def test_constant_name_getattr_remains_resolvable():
    snippet = "getattr(kwargs_lens[0], 'get')('theta_E')"
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert comp.passed, comp.messages
    assert "kwargs_lens[0].theta_E" in comp.matched


def test_copy_shortcuts_and_init_non_regressions():
    # Copy shortcuts still work when list/dict/tuple are never bound (annotations, attrs, keywords don't bind).
    for snippet in (
        "kwargs_lens = list(kwargs_lens)",
        "kwargs_lens = [dict(kwargs_lens[0])]",
        "kwargs_lens = tuple(kwargs_lens)",
        "def helper(x: list[dict]) -> tuple:\n    return ()\nkwargs_lens = list(kwargs_lens)",
        "obj.list = 1\nfoo(dict=2)\nkwargs_lens = list(kwargs_lens)",
        "other = kwargs_lens[0].copy()\nother.__init__(theta_E=2.5)",
        "class Dummy:\n    def __init__(self):\n        super().__init__()",
    ):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
        )
        assert comp.passed, (snippet, comp.messages)


@pytest.mark.parametrize(
    "anchor,snippet,expected_fields",
    [
        # Exact review case: image_model.update_psf(...) before image().
        (
            "image = image_model.image(",
            "image_model.update_psf(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))",
            {"psf_type", "psf_fwhm", "psf_pixel_size"},
        ),
        (
            "image = image_model.image(",
            "ImageModel.update_psf(image_model, PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))",
            {"psf_type", "psf_fwhm", "psf_pixel_size"},
        ),
        ("image = image_model.image(", "image_model.update_data(other_data)", {"numPix", "deltaPix"}),
        ("image = image_model.image(", "image_model.reset_point_source_cache()", {"psf_fwhm", "numPix"}),
        (
            "image = image_model.image(",
            "for im in [image_model]:\n    im.update_psf(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))",
            {"psf_fwhm"},
        ),
        (
            "image = image_model.image(",
            "def swap(im):\n    im.update_psf(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))\nswap(image_model)",
            {"psf_fwhm"},
        ),
        (
            "image = image_model.image(",
            "box = {'m': image_model}\nbox.get('m').update_psf(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))",
            {"psf_fwhm"},
        ),
        (
            "image = image_model.image(",
            "data_class.update_coordinate_system(ra_at_xy_0=0, dec_at_xy_0=0, transform_pix2angle=m)",
            {"numPix", "deltaPix", "exposure_time", "background_rms"},
        ),
        ("image_model = ImageModel(", "psf_class.custom_method()", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
        ("image = image_model.image(", "psf_class.custom_method()", {"psf_type", "psf_fwhm", "psf_pixel_size"}),
    ],
)
def test_lenstronomy_object_methods_other_than_image_are_unresolved(anchor, snippet, expected_fields):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, anchor, snippet), _PARAMS)
    assert not comp.passed, snippet
    assert comp.diverged == [] and comp.missing == []
    assert expected_fields <= set(comp.unresolved), (snippet, comp.unresolved)


def test_lens_and_light_model_methods_and_lenstronomy_method_non_regressions():
    named_models = (
        _IMAGE_MODEL_PROGRAM
        .replace("lens_model_class=LensModel(lens_model_list=lens_model_list),", "lens_model_class=lm,")
        .replace("source_model_class=LightModel(light_model_list=source_model_list),", "source_model_class=sm,")
    )
    named_models = _insert_before(
        named_models,
        "image_model = ImageModel(",
        "lm = LensModel(lens_model_list=lens_model_list)\nsm = LightModel(light_model_list=source_model_list)",
    )
    for snippet, expected_field in (
        ("lm.set_static(kwargs_lens)", "lens_model_list"),
        ("sm.custom_method()", "source_model_list"),
    ):
        comp = compare_code_to_params(_insert_before(named_models, "image = image_model.image(", snippet), _PARAMS)
        assert not comp.passed and comp.unresolved == [expected_field], (snippet, comp.unresolved)

    # Post-render update_psf, unused ImageModel method, read-only kwargs_data.get, and image().astype still pass.
    post_render = (
        _IMAGE_MODEL_PROGRAM
        + "image_model.update_psf(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))\n"
    )
    assert compare_code_to_params(post_render, _PARAMS).passed

    unused_im = _insert_before(
        _IMAGE_MODEL_PROGRAM,
        "image = image_model.image(",
        "unused_im = ImageModel(data_class, psf_class, "
        "lens_model_class=LensModel(lens_model_list=lens_model_list), "
        "source_model_class=LightModel(light_model_list=source_model_list))\n"
        "unused_im.update_psf(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))\n"
        "_ = kwargs_data.get('exposure_time')",
    )
    assert compare_code_to_params(unused_im, _PARAMS).passed

    chained = _IMAGE_MODEL_PROGRAM.replace(
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source).astype(float)",
    )
    assert compare_code_to_params(chained, _PARAMS).passed


@pytest.mark.parametrize(
    "anchor,snippet",
    [
        # Exact review case: mutating transform_pix2angle inside kwargs_data after ImageData(**kwargs_data).
        (
            "image = image_model.image(",
            "kwargs_data['transform_pix2angle'][0, 0] = -0.05\nkwargs_data['transform_pix2angle'][1, 1] = 0.05",
        ),
        ("image_model = ImageModel(", "kwargs_data['transform_pix2angle'][0, 0] = -0.05"),
        ("data_class = ImageData(**kwargs_data)", "kwargs_data['transform_pix2angle'][0, 0] = -0.05"),
        ("image = image_model.image(", "kwargs_data['transform_pix2angle'][0, 0] += 0.03"),
        ("image = image_model.image(", "kwargs_data['transform_pix2angle'] *= 0.5"),
        ("image = image_model.image(", "kwargs_data['transform_pix2angle'] /= 2.0"),
        ("image = image_model.image(", "M = kwargs_data['transform_pix2angle']\nM[0, 0] = -0.05"),
        ("image = image_model.image(", "M = kwargs_data['transform_pix2angle']\nM /= 2.0"),
        ("image = image_model.image(", "kwargs_data.get('transform_pix2angle')[0, 0] = -0.05"),
        ("image = image_model.image(", "M = kwargs_data.pop('transform_pix2angle')\nM[0, 0] = -0.05"),
        (
            "image = image_model.image(",
            "kwargs_data['image_data'] = 'later'\nkwargs_data['transform_pix2angle'][0, 0] = -0.05",
        ),
        ("image = image_model.image(", "kwargs_data['transform_pix2angle'].fill(-0.05)"),
        ("image = image_model.image(", "kwargs_data['transform_pix2angle'].itemset((0, 0), -0.05)"),
        ("image = image_model.image(", "np.copyto(kwargs_data['transform_pix2angle'], new_m)"),
        (
            "image = image_model.image(",
            "np.multiply(kwargs_data['transform_pix2angle'], 0.5, out=kwargs_data['transform_pix2angle'])",
        ),
        ("image = image_model.image(", "v = kwargs_data['transform_pix2angle'].T\nv[0, 0] = -0.05"),
        ("image = image_model.image(", "kd2 = kwargs_data.copy()\nkd2['transform_pix2angle'][0, 0] = -0.05"),
        ("image = image_model.image(", "kd2 = dict(kwargs_data)\nkd2['transform_pix2angle'][0, 0] = -0.05"),
        ("image = image_model.image(", "kd2 = {**kwargs_data}\nkd2['transform_pix2angle'][0, 0] = -0.05"),
        ("image = image_model.image(", "for v in kwargs_data.values():\n    v[0, 0] = -0.05"),
        ("image = image_model.image(", "for _, v in kwargs_data.items():\n    v[0, 0] = -0.05"),
        ("image = image_model.image(", "def tweak(kd):\n    kd['transform_pix2angle'][0, 0] = -0.05\ntweak(kwargs_data)"),
        (
            "image = image_model.image(",
            "def tweak(a):\n    a[0, 0] = -0.05\ntweak(kwargs_data['transform_pix2angle'])",
        ),
        ("image = image_model.image(", "box = {'m': kwargs_data['transform_pix2angle']}\nbox['m'][0, 0] = -0.05"),
    ],
)
def test_writes_inside_kwargs_data_values_invalidate_imagedata(anchor, snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, anchor, snippet), _PARAMS)
    assert not comp.passed, snippet
    assert comp.diverged == [] and comp.missing == []
    assert {"numPix", "deltaPix", "exposure_time", "background_rms"} <= set(comp.unresolved)
    assert "kwargs_lens[0].theta_E" in comp.matched
    if not snippet.startswith("for "):
        assert "psf_fwhm" in comp.matched


def test_kwargs_data_pre_imagedata_alias_and_non_regressions():
    # Array alias captured before ImageData(**kwargs_data) and mutated after still invalidates ImageData.
    pre_alias = _insert_before(
        _insert_before(_IMAGE_MODEL_PROGRAM, "data_class = ImageData(**kwargs_data)", "M = kwargs_data['transform_pix2angle']"),
        "image = image_model.image(",
        "M[0, 0] = -0.05",
    )
    comp = compare_code_to_params(pre_alias, _PARAMS)
    assert not comp.passed and {"numPix", "deltaPix", "exposure_time", "background_rms"} <= set(comp.unresolved)

    # Top-level post-ImageData writes, read-only array access, key iteration, unrelated dicts, and post-render edits pass.
    for snippet in (
        "kwargs_data['image_data'] = 'later'\nkwargs_data['extra'] = 1",
        "kd2 = kwargs_data.copy()\nkd2['image_data'] = 'later'",
        "M = kwargs_data['transform_pix2angle']\ns = M.shape\n_ = M.copy()",
        "for k in kwargs_data:\n    k += '_tag'",
        "for k, v in kwargs_data.items():\n    k += '_tag'\n    _ = v",
        "other = sim_util.data_configure_simple(64, 0.08, exposure_time=5400.0, background_rms=0.01)\n"
        "other['transform_pix2angle'][0, 0] = -0.05",
    ):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
        )
        assert comp.passed, (snippet, comp.messages)

    post_render = _IMAGE_MODEL_PROGRAM + "kwargs_data['transform_pix2angle'][0, 0] = -0.05\n"
    assert compare_code_to_params(post_render, _PARAMS).passed


@pytest.mark.parametrize(
    "anchor,snippet,expected_field",
    [
        # Bound methods held in a variable.
        ("image = image_model.image(", "u = kwargs_lens[0].update\nu(theta_E=9.9)", "kwargs_lens[0]"),
        (
            "image = image_model.image(",
            "f = image_model.update_psf\nf(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))",
            "psf_fwhm",
        ),
        ("image_model = ImageModel(", "ap = lens_model_list.append\nap('SHEAR')", "lens_model_list"),
        (
            "data_class = ImageData(**kwargs_data)",
            "s = kwargs_data.__setitem__\ns('background_rms', 0.5)",
            "background_rms",
        ),
        ("image = image_model.image(", "r = kwargs_lens.reverse\nr()", "kwargs_lens"),
        ("image = image_model.image(", "g = kwargs_lens.__getitem__\ng(0)['theta_E'] = 9.9", "kwargs_lens"),
        # getattr with constant name, type lookup, aliased types, operator dunders/callers.
        ("image = image_model.image(", "getattr(kwargs_lens[0], 'update')({'theta_E': 9.9})", "kwargs_lens[0]"),
        (
            "image = image_model.image(",
            "getattr(image_model, 'update_psf')(PSF(psf_type='GAUSSIAN', fwhm=0.5, pixel_size=deltaPix))",
            "psf_fwhm",
        ),
        ("image = image_model.image(", "getattr(dict, 'update')(kwargs_lens[0], theta_E=9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "type(kwargs_lens[0]).update(kwargs_lens[0], theta_E=9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "d_type = dict\nd_type.update(kwargs_lens[0], theta_E=9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "operator.__setitem__(kwargs_lens[0], 'theta_E', 9.9)", "kwargs_lens[0]"),
        ("image_model = ImageModel(", "operator.__iadd__(lens_model_list, ['SHEAR'])", "lens_model_list"),
        ("image = image_model.image(", "operator.methodcaller('update', theta_E=9.9)(kwargs_lens[0])", "kwargs_lens[0]"),
        # functools.partial, map, itertools.starmap, builtin alias, library mutators.
        ("image = image_model.image(", "functools.partial(dict.update, kwargs_lens[0])(theta_E=9.9)", "kwargs_lens[0]"),
        ("image = image_model.image(", "list(map(dict.update, kwargs_lens, [{'theta_E': 9.9}]))", "kwargs_lens"),
        (
            "image = image_model.image(",
            "list(itertools.starmap(operator.setitem, [(kwargs_lens[0], 'theta_E', 9.9)]))",
            "kwargs_lens[0]",
        ),
        ("image = image_model.image(", "sa = setattr\nsa(psf_class, '_fwhm', 0.5)", "psf_fwhm"),
        ("image = image_model.image(", "bisect.insort(kwargs_lens, {'theta_E': 9.9}, key=len)", "kwargs_lens"),
        ("image_model = ImageModel(", "bisect.insort(lens_model_list, 'SHEAR')", "lens_model_list"),
        # getattr edge cases, unbound read-only container helpers, custom objects, star imports.
        ("image = image_model.image(", "c = getattr(kwargs_lens, 'copy')()\nc[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        (
            "image = image_model.image(",
            "c = getattr(kwargs_data, 'copy')()\nc['transform_pix2angle'][0, 0] = -0.05",
            "deltaPix",
        ),
        ("image = image_model.image(", "d = getattr(object(), 'get', kwargs_lens[0])\nd['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("image = image_model.image(", "box = {'a': kwargs_lens[0]}\nx = dict.get(box, 'a')\nx['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("image = image_model.image(", "box = {'a': kwargs_lens[0]}\nx = list(dict.values(box))\nx[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("image = image_model.image(", "box = {}\nargs = ('missing', kwargs_lens[0])\nx = box.get(*args)\nx['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("image = image_model.image(", "m.get(kwargs_lens[0])", "kwargs_lens[0]"),
        ("image = image_model.image(", "m.count(kwargs_lens[0])", "kwargs_lens[0]"),
        ("image = image_model.image(", "m.index(kwargs_lens[0])", "kwargs_lens[0]"),
        ("image = image_model.image(", "from custom_mod import *\nprint(kwargs_lens)", "kwargs_lens"),
        ("image = image_model.image(", "from custom_mod import *\ngetattr(kwargs_lens[0], 'get')('theta_E')", "kwargs_lens"),
    ],
)
def test_indirect_calls_on_tracked_objects_are_unresolved(anchor, snippet, expected_field):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, anchor, snippet), _PARAMS)
    assert not comp.passed, snippet
    assert comp.diverged == [] and comp.missing == []
    assert expected_field in comp.unresolved, (snippet, comp.unresolved)


@pytest.mark.parametrize(
    "snippet,expected_field",
    [
        # Untracked shallow copies and element extractors.
        ("x = copy.copy(kwargs_lens)\nx[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("from copy import copy\nx = copy(kwargs_lens)\nx[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("x = kwargs_lens * 1\nx[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("x = kwargs_lens + []\nx[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("x = [d for d in kwargs_lens]\nx[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("x = list(reversed(kwargs_lens))\nx[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("x = sorted(kwargs_lens, key=len)\nx[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("x = next(iter(kwargs_lens))\nx['theta_E'] = 9.9", "kwargs_lens"),
        ("x = kwargs_lens.__getitem__(0)\nx['theta_E'] = 9.9", "kwargs_lens"),
        ("x = operator.itemgetter(0)(kwargs_lens)\nx['theta_E'] = 9.9", "kwargs_lens"),
        ("x = max(kwargs_lens, key=len)\nx['theta_E'] = 9.9", "kwargs_lens"),
        # Conditional / boolean expressions and container constructors.
        ("x = kwargs_lens[0] if len(sys.argv) > 1 else {}\nx['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("x = kwargs_lens[0] or {}\nx['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("p = psf_class if len(sys.argv) > 1 else None\np._fwhm = 0.5", "psf_fwhm"),
        ("x = list(zip(lens_model_list, kwargs_lens))\nx[0][1]['theta_E'] = 9.9", "kwargs_lens"),
        ("x = list(enumerate(kwargs_lens))\nx[0][1]['theta_E'] = 9.9", "kwargs_lens"),
        ("x = dict(zip(['a'], kwargs_lens))\nx['a']['theta_E'] = 9.9", "kwargs_lens"),
        ("x = {0: d for d in kwargs_lens}\nx[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("box = {'a': kwargs_lens[0]}\nx = list(box.values())\nx[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("x = [kw for kw in kwargs_lens][0]\nx['theta_E'] = 9.9", "kwargs_lens[0]"),
        # Iteration helpers and generators.
        ("for d in itertools.chain(kwargs_lens):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for d in filter(None, kwargs_lens):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("def g():\n    yield from kwargs_lens\nfor d in g():\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for d in [x for x in kwargs_lens]:\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for d in (x for x in kwargs_lens):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for d in (kwargs_lens + []):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for d in (kwargs_lens * 1):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for d in (kwargs_lens if len(sys.argv) > 1 else []):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for i, d in enumerate(iterable=kwargs_lens):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for (d,) in zip(*[kwargs_lens]):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("for d in reversed(*[kwargs_lens]):\n    d['theta_E'] = 9.9", "kwargs_lens"),
        ("s = {psf_class}\nfor p in s:\n    p._fwhm = 0.5", "psf_fwhm"),
        ("s = {psf_class} - set()\nfor p in s:\n    p._fwhm = 0.5", "psf_fwhm"),
        ("d = {psf_class: 1}\nfor p in d:\n    p._fwhm = 0.5", "psf_fwhm"),
        ("d = {psf_class: 1}\nfor p in d.keys():\n    p._fwhm = 0.5", "psf_fwhm"),
        ("d = {psf_class: 1}\nlist(d.keys())[0]._fwhm = 0.5", "psf_fwhm"),
        # Helper return values and storing on untracked objects/containers.
        ("def first(kl):\n    return kl[0]\nx = first(kwargs_lens)\nx['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("def get():\n    return kwargs_lens\nx = get()\nx[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("def f(kl):\n    return kl\nx = f(kwargs_lens)\nx[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("c.kl = kwargs_lens\nc.kl[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("c.__dict__['kl'] = kwargs_lens\nc.kl[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("ns = types.SimpleNamespace(kl=kwargs_lens)\nns.kl[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("bag = []\nbag.append(kwargs_lens[0])\nbag[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("bag = []\nalias = bag\nbag.append(kwargs_lens[0])\nalias[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("box = [[]]\nbox[0].append(kwargs_lens[0])\nbox[0][0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("bag = []\nbag += kwargs_lens\nbag[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("bag = {}\nbag |= {'a': kwargs_lens[0]}\nbag['a']['theta_E'] = 9.9", "kwargs_lens[0]"),
        # Unpacking, nested unresolved containers, and starred/dict-unpacked loop aliases.
        ("a, b = kwargs_lens * 1, 0\na[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("a, b = (psf_class if len(sys.argv) > 1 else None), 0\na._fwhm = 0.5", "psf_fwhm"),
        ("pair = ([kwargs_lens[0] or {}], 0)\na, b = pair\na[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("box = [[kwargs_lens * 1]]\nbox[0][0][0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("box = {'a': kwargs_lens * 1}\nx = box.get('a')\nx[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("for d in [kwargs_lens]:\n    x = [*d]\n    x[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("box = {'a': kwargs_lens[0]}\nfor d in [box]:\n    x = {**d}\n    x['a']['theta_E'] = 9.9", "kwargs_lens"),
        # Walrus, match captures, match guards, while re-check, with nullcontext, except e.args.
        ("if (kl := kwargs_lens):\n    kl[0]['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("_ = [kl := d for d in kwargs_lens]\nkl['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("match kwargs_lens:\n    case [d]:\n        d['theta_E'] = 9.9", "kwargs_lens"),
        ("match kwargs_lens[0]:\n    case {'theta_E': _} as d:\n        d['theta_E'] = 9.9", "kwargs_lens"),
        ("match kwargs_lens:\n    case [*rest]:\n        rest[0]['theta_E'] = 9.9", "kwargs_lens"),
        ("match kwargs_lens:\n    case [d] if d.update(theta_E=9.9):\n        raise ValueError", "kwargs_lens"),
        ("i = 0\nwhile i == 0 or kwargs_lens[0].update(theta_E=9.9):\n    i += 1\n    if i > 1:\n        break", "kwargs_lens"),
        ("with contextlib.nullcontext(kwargs_lens[0]) as d:\n    d['theta_E'] = 9.9", "kwargs_lens[0]"),
        (
            "try:\n    raise ValueError(kwargs_lens[0])\nexcept ValueError as e:\n    e.args[0]['theta_E'] = 9.9",
            "kwargs_lens",
        ),
        # Arrays inside kwargs_data through indirect calls / view methods / storage / returns.
        ("f = kwargs_data['transform_pix2angle'].fill\nf(-0.05)", "deltaPix"),
        ("f = kwargs_data['transform_pix2angle'].ravel\nf()[0] = -0.05", "deltaPix"),
        ("m = kwargs_data['transform_pix2angle']\nf = m.reshape\nf(-1)[0] = -0.05", "deltaPix"),
        ("c.m = kwargs_data['transform_pix2angle']\nc.m[0, 0] = -0.05", "deltaPix"),
        ("def get_m():\n    return kwargs_data['transform_pix2angle']\nget_m()[0, 0] = -0.05", "deltaPix"),
        ("list(kwargs_data.values())[0][0, 0] = -0.05", "deltaPix"),
    ],
)
def test_untracked_aliases_and_copies_are_unresolved(snippet, expected_field):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet
    assert comp.diverged == [] and comp.missing == []
    assert expected_field in comp.unresolved, (snippet, comp.unresolved)


def test_walrus_match_nonlocal_rebinding_and_bound_render_method():
    # Walrus rebinding (direct, inside comprehension, and short-circuit/conditional).
    walrus_direct = _insert_before(
        _IMAGE_MODEL_PROGRAM,
        "image = image_model.image(",
        "_ = (kwargs_lens := [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}])",
    )
    assert _diverged(compare_code_to_params(walrus_direct, _PARAMS)) == {"kwargs_lens[0].theta_E": 2.5}

    for snippet in (
        "_ = [kwargs_lens := x for x in [[{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]]]",
        "kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "if len(sys.argv) > 1 and (kwargs_lens := [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]):\n"
        "    pass",
        "wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "match wrong:\n    case kwargs_lens:\n        pass",
        "wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "match [wrong]:\n    case [kwargs_lens]:\n        pass",
        "match 1:\n    case _ if (kwargs_lens := []):\n        raise ValueError",
    ):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
        )
        assert not comp.passed and "kwargs_lens" in comp.unresolved, (snippet, comp.unresolved)

    # nonlocal rebinding inside nested helper functions (direct and 3-level).
    head, body = _IMAGE_MODEL_PROGRAM.split("numPix = 64")
    indented = "".join(f"    {line}\n" if line.strip() else "\n" for line in ("numPix = 64" + body).splitlines())
    nonlocal_prog = head + "def main():\n" + indented.replace(
        "    image = image_model.image(",
        "    def swap():\n"
        "        nonlocal kwargs_lens\n"
        "        kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "    swap()\n"
        "    image = image_model.image(",
    ) + "\nmain()\n"
    assert _diverged(compare_code_to_params(nonlocal_prog, _PARAMS)) == {"kwargs_lens[0].theta_E": 2.5}

    nonlocal_3level_prog = head + "def main():\n" + indented.replace(
        "    image = image_model.image(",
        "    def middle():\n"
        "        def inner():\n"
        "            nonlocal kwargs_lens\n"
        "            kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "        inner()\n"
        "    middle()\n"
        "    image = image_model.image(",
    ) + "\nmain()\n"
    assert _diverged(compare_code_to_params(nonlocal_3level_prog, _PARAMS)) == {"kwargs_lens[0].theta_E": 2.5}

    # Case B of #116: rendering through an aliased image_model.image bound method or getattr.
    for replacement in (
        "render = image_model.image\n"
        "image = render(kwargs_lens=[{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}], "
        "kwargs_source=kwargs_source)",
        "image = getattr(image_model, 'image')(kwargs_lens=[{'theta_E': 2.5}], kwargs_source=kwargs_source)",
        "render = ImageModel.image\n"
        "image = render(image_model, kwargs_lens=[{'theta_E': 2.5}], kwargs_source=kwargs_source)",
    ):
        prog = _IMAGE_MODEL_PROGRAM.replace(
            "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)", replacement
        )
        comp = compare_code_to_params(prog, _PARAMS)
        assert not comp.passed and "psf_fwhm" in comp.unresolved
        if "ImageModel.image" not in replacement:
            assert {"kwargs_lens", "kwargs_source"} <= set(comp.unresolved)


def test_indirect_calls_and_aliases_non_regressions():
    for snippet in (
        "t = getattr(kwargs_lens[0], 'get')('theta_E')",
        "print(kwargs_lens)\n_ = len(kwargs_lens)",
        "d = kwargs_lens[0].copy()\nd['theta_E'] = 9.9",
        "other = list(kwargs_lens)\nother.append({'theta_E': 9.9})",
        "x = kwargs_lens * 1\nx.append({'theta_E': 9.9})",
        "ts = [kw['theta_E'] for kw in kwargs_lens]",
        "for kw in reversed(kwargs_lens):\n    _ = kw['theta_E']",
        "for kw in iter(kwargs_lens):\n    _ = kw['theta_E']",
        "for i, kw in enumerate(reversed(kwargs_lens), start=1):\n    i += 1\n    _ = kw['theta_E']",
        "for m, kw in zip(lens_model_list, kwargs_lens, strict=True):\n    _ = (m, kw['theta_E'])",
        "match kwargs_lens:\n    case [d] if d['theta_E'] > 0:\n        _ = d['theta_E']",
        "def get_t():\n    return kwargs_lens[0]['theta_E']\n_ = get_t()",
        "_ = list(kwargs_lens[0].values())",
        "_ = list(kwargs_lens[0].keys())",
        "def scratch():\n    kwargs_lens = [{'theta_E': 2.5}]\n    def inner():\n        nonlocal kwargs_lens\n        kwargs_lens = [{'theta_E': 9.9}]\n    inner()\nscratch()",
    ):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
        )
        assert comp.passed, (snippet, comp.messages)
    assert compare_code_to_params(_IMAGE_MODEL_PROGRAM + "print(psf_class.fwhm)\n", _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        # Comprehensions and generators reading scalar fields passed to calls.
        "_ = np.array([kw['theta_E'] for kw in kwargs_lens])",
        "_ = sum(kw['theta_E'] for kw in kwargs_lens)",
        "_ = max(kw['theta_E'] for kw in kwargs_lens)",
        "_ = max([kw['theta_E'] for kw in kwargs_lens])",
        "_ = sum(kw.get('theta_E', 0.0) for kw in kwargs_lens)",
        "_ = sum(v for kw in kwargs_lens for v in kw.values())",
        # Per-element copies of flat dicts that are edited without touching kwargs_lens.
        "perturbed = [dict(d, theta_E=d['theta_E'] + 0.1) for d in kwargs_lens]\nperturbed[0]['theta_E'] = 9.9",
        "for kw in kwargs_lens:\n    p = {**kw}\n    p['theta_E'] += 0.1",
        "for kw in kwargs_lens:\n    p = kw.copy()\n    p['theta_E'] += 0.1",
        "for kw in kwargs_lens:\n    p = dict(kw)\n    p['theta_E'] += 0.1",
        "for kw in kwargs_lens:\n    p = dict(**kw, theta_E=kw['theta_E'] + 0.1)\n    p['e1'] = 0.2",
        "for kw in kwargs_lens:\n    p = {k: v for k, v in kw.items()}\n    p['theta_E'] += 0.1",
        "p = dict(kwargs_lens[0], theta_E=2.0)\np['theta_E'] = 9.9",
    ],
)
def test_scalar_comprehensions_and_flat_element_copies_pass(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert comp.passed, (snippet, comp.messages)


@pytest.mark.parametrize(
    "snippet,expected_field",
    [
        # Nested mutable containers / captured refs / shadowed dict must remain UNRESOLVED.
        ("box = {'a': kwargs_lens[0]}\n_ = np.array([b['a'] for b in [box]])", "kwargs_lens[0]"),
        ("_ = custom_fn([kw for kw in kwargs_lens])", "kwargs_lens[0]"),
        ("box = {'a': kwargs_lens[0]}\nfor b in [box]:\n    p = dict(b, extra=1)\n    p['a']['theta_E'] = 9.9", "kwargs_lens"),
        ("box = {'a': kwargs_lens[0]}\np = dict(box, extra=1)\np['a']['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("box = {'a': kwargs_lens[0]}\np = dict(**box, extra=1)\np['a']['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("for d in kwargs_lens:\n    p = dict(d, ref=d)\n    p['ref']['theta_E'] = 9.9", "kwargs_lens"),
        ("xs = [dict(d, ref=d) for d in kwargs_lens]\nxs[0]['ref']['theta_E'] = 9.9", "kwargs_lens[0]"),
        ("for kw in kwargs_lens:\n    p = {**kw, 'ref': kw}\n    p['ref']['theta_E'] = 9.9", "kwargs_lens"),
        ("def dict(x, **kw):\n    return x\n_ = [dict(d, theta_E=2.0) for d in kwargs_lens]", "kwargs_lens[0]"),
        ("for kd in [kwargs_data]:\n    p = {**kd}\n    p['transform_pix2angle'][0, 0] = -0.05", "deltaPix"),
        ("mixed = [{'theta_E': 1.0}, {'a': kwargs_lens[0]}]\nfor d in mixed:\n    p = {**d}\n    p['a']['theta_E'] = 9.9", "kwargs_lens"),
    ],
)
def test_nested_element_copies_and_ref_captures_stay_unresolved(snippet, expected_field):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet
    assert comp.diverged == [] and comp.missing == []
    assert expected_field in comp.unresolved, (snippet, comp.unresolved)

def test_a_theta_e_too_large_for_a_float_is_diverged_not_a_crash():
    program = _IMAGE_MODEL_PROGRAM.replace("'theta_E': 1.0", "'theta_E': 10**400", 1)
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert "kwargs_lens[0].theta_E" in {d.field for d in comp.diverged}


def test_a_num_pix_too_large_for_a_float_is_diverged_not_a_crash():
    program = _IMAGE_MODEL_PROGRAM.replace("numPix = 64", "numPix = 10**400", 1)
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert "numPix" in {d.field for d in comp.diverged}


@pytest.mark.parametrize(
    "snippet",
    [
        # return / break / continue inside try, except, else, or nested try/finally.
        "def tweak():\n    try:\n        return\n    finally:\n        kwargs_lens[0]['theta_E'] = 9.9\ntweak()",
        (
            "def tweak():\n    global kwargs_lens\n    try:\n        return\n    finally:\n"
            "        kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
            "tweak()"
        ),
        (
            "def tweak():\n    try:\n        raise ValueError\n    except ValueError:\n        return\n"
            "    finally:\n        kwargs_lens[0]['theta_E'] = 9.9\ntweak()"
        ),
        (
            "def tweak():\n    try:\n        pass\n    except ValueError:\n        pass\n    else:\n"
            "        return\n    finally:\n        kwargs_lens[0]['theta_E'] = 9.9\ntweak()"
        ),
        "for _ in [1]:\n    try:\n        break\n    finally:\n        kwargs_lens[0]['theta_E'] = 9.9",
        "for _ in [1]:\n    try:\n        continue\n    finally:\n        kwargs_lens[0]['theta_E'] = 9.9",
        (
            "def tweak():\n    try:\n        try:\n            return\n        finally:\n            pass\n"
            "    finally:\n        kwargs_lens[0]['theta_E'] = 9.9\ntweak()"
        ),
        (
            "def tweak():\n    try:\n        for _ in [1]:\n            return\n"
            "    finally:\n        kwargs_lens[0]['theta_E'] = 9.9\ntweak()"
        ),
        # finally cancelling sys.exit or overriding break with continue.
        "def f():\n    try:\n        sys.exit(0)\n    finally:\n        return\nf()\nkwargs_lens[0]['theta_E'] = 9.9",
        "for _ in [1]:\n    try:\n        sys.exit(0)\n    finally:\n        break\nkwargs_lens[0]['theta_E'] = 9.9",
        "for _ in [1]:\n    try:\n        break\n    finally:\n        continue\nelse:\n    kwargs_lens[0]['theta_E'] = 9.9",
        # finally running on an exception later caught by an outer try or contextlib.suppress.
        "try:\n    try:\n        raise ValueError\n    finally:\n        kwargs_lens[0]['theta_E'] = 9.9\nexcept ValueError:\n    pass",
        "import contextlib\nwith contextlib.suppress(ValueError):\n    try:\n        raise ValueError\n    finally:\n        kwargs_lens[0]['theta_E'] = 9.9",
        # Combined try/finally break + loop else raise.
        "for _ in [1]:\n    try:\n        break\n    finally:\n        kwargs_lens[0]['theta_E'] = 9.9\nelse:\n    raise ValueError",
    ],
)
def test_try_finally_runs_on_abrupt_exits(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet


def test_try_finally_nonlocal_and_soft_vs_hard_exit():
    bad_kl = "[{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"

    # nonlocal rebinding in finally after return.
    head, body = _IMAGE_MODEL_PROGRAM.split("numPix = 64")
    indented = "".join(f"    {line}\n" if line.strip() else "\n" for line in ("numPix = 64" + body).splitlines())
    nonlocal_prog = head + "def main():\n" + indented.replace(
        "    image = image_model.image(",
        "    def swap():\n"
        "        nonlocal kwargs_lens\n"
        "        try:\n"
        "            return\n"
        "        finally:\n"
        f"            kwargs_lens = {bad_kl}\n"
        "    swap()\n"
        "    image = image_model.image(",
    ) + "\nmain()\n"
    assert _diverged(compare_code_to_params(nonlocal_prog, _PARAMS)) == {"kwargs_lens[0].theta_E": 2.5}

    # sys.exit, exit, and quit run enclosing finally blocks (including across helper calls).
    for exit_call in ("sys.exit(0)", "exit(0)", "quit(0)"):
        for wrap in (
            f"try:\n    image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            f"    {exit_call}\n"
            f"finally:\n    image = image_model.image(kwargs_lens={bad_kl}, kwargs_source=kwargs_source)",
            f"def stop():\n    {exit_call}\n"
            f"try:\n    image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            f"    stop()\n"
            f"finally:\n    image = image_model.image(kwargs_lens={bad_kl}, kwargs_source=kwargs_source)",
        ):
            prog = _IMAGE_MODEL_PROGRAM.replace(
                "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)", wrap
            )
            assert _diverged(compare_code_to_params(prog, _PARAMS)) == {"kwargs_lens[0].theta_E": 2.5}

    # os._exit terminates the process immediately and skips finally blocks.
    for wrap in (
        f"import os\n"
        f"try:\n    image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        f"    os._exit(0)\n"
        f"finally:\n    image = image_model.image(kwargs_lens={bad_kl}, kwargs_source=kwargs_source)",
        f"import os\n"
        f"def stop():\n    os._exit(0)\n"
        f"try:\n    image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        f"    stop()\n"
        f"finally:\n    image = image_model.image(kwargs_lens={bad_kl}, kwargs_source=kwargs_source)",
    ):
        prog = _IMAGE_MODEL_PROGRAM.replace(
            "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)", wrap
        )
        assert compare_code_to_params(prog, _PARAMS).passed


_CHANGE = "kwargs_lens[0]['theta_E'] = 9.9"
_RENDER_LINE = "image = image_model.image("


@pytest.mark.parametrize(
    "snippet",
    [
        # Code the walker does not visit as a call can still change a tracked object.
        f"def tweak():\n    {_CHANGE}\ng = tweak\ng()",
        f"def tweak():\n    {_CHANGE}\nimport atexit\natexit.register(tweak)",
        f"def tweak():\n    {_CHANGE}\nfs = [tweak]\nkwargs_lens = [dict(kwargs_lens[0])]\nfs[0]()",
        f"def deco(fn):\n    fn()\n    return fn\n@deco\ndef g():\n    {_CHANGE}",
        f"class T:\n    def go(self):\n        {_CHANGE}\nT().go()",
        f"class T:\n    @staticmethod\n    def go():\n        {_CHANGE}\nT.go()",
        f"class C:\n    {_CHANGE}",
        f"def make():\n    def inner():\n        {_CHANGE}\n    return inner\nf = make()\nf()",
        "f = lambda: kwargs_lens[0].update(theta_E=9.9)\nf()",
        "def f(a=kwargs_lens[0].update(theta_E=9.9)):\n    pass",
    ],
)
def test_code_that_is_not_called_by_name_still_counts(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert comp.diverged == [] and comp.missing == []
    assert comp.unresolved


@pytest.mark.parametrize(
    "snippet",
    [
        "for _ in [1]:\n    break\nelse:\n    raise ValueError\nkwargs_lens[0]['theta_E'] = 9.9",
        (
            "for _ in [1]:\n"
            "    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
            "    break\nelse:\n"
            "    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
        ),
        "while True:\n    break\nelse:\n    raise ValueError\nkwargs_lens[0]['theta_E'] = 9.9",
        (
            "while True:\n"
            "    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
            "    break\nelse:\n"
            "    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
        ),
        "i = 0\nfor _ in range(3):\n    if i == 1:\n        break\n    i = 1\nelse:\n    raise ValueError\nkwargs_lens[0]['theta_E'] = 9.9",
        "for _ in [1]:\n    with open('/dev/null'):\n        break\nelse:\n    raise ValueError\nkwargs_lens[0]['theta_E'] = 9.9",
        # while True with no break exiting via an exception inside try or with.
        "try:\n    while True:\n        kwargs_lens[0]['theta_E'] = 9.9\n        int('boom')\nexcept ValueError:\n    pass",
        "import contextlib\nwith contextlib.suppress(ValueError):\n    while True:\n        int('boom')\nkwargs_lens[0]['theta_E'] = 9.9",
        "it = iter([1])\ntry:\n    while True:\n        kwargs_lens[0]['theta_E'] = 9.9\n        next(it)\nexcept StopIteration:\n    pass",
        "try:\n    while True:\n        kwargs_lens[0]['theta_E'] = 9.9\n        raise KeyboardInterrupt\nexcept KeyboardInterrupt:\n    pass",
        # while True with no break inside a helper function exiting via an exception.
        "def spin():\n    while True:\n        kwargs_lens[0]['theta_E'] = 9.9\n        int('boom')\ntry:\n    spin()\nexcept ValueError:\n    pass",
        "import contextlib\ndef spin():\n    while True:\n        kwargs_lens[0]['theta_E'] = 9.9\n        int('boom')\nwith contextlib.suppress(ValueError):\n    spin()",
        "it = iter([1])\ndef spin():\n    while True:\n        kwargs_lens[0]['theta_E'] = 9.9\n        next(it)\ntry:\n    spin()\nexcept StopIteration:\n    pass",
        "def spin():\n    while True:\n        kwargs_lens[0]['theta_E'] = 9.9\n        raise KeyboardInterrupt\ntry:\n    spin()\nexcept KeyboardInterrupt:\n    pass",
    ],
)
def test_loop_else_is_skipped_on_break(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet


def test_try_finally_and_loop_else_non_regressions():
    for snippet in (
        "def f():\n    try:\n        return\n    finally:\n        _ = kwargs_lens[0]['theta_E']\nf()",
        "if len(sys.argv) > 5:\n    try:\n        kwargs_lens[0]['theta_E'] = 9.9\n        raise ValueError\n    finally:\n        print('bye')",
        "try:\n    pass\nexcept Exception:\n    kwargs_lens[0]['theta_E'] = 9.9\n    raise\nfinally:\n    pass",
        "while True:\n    break\nelse:\n    kwargs_lens[0]['theta_E'] = 9.9",
        "for kw in kwargs_lens:\n    _ = kw['theta_E']\nelse:\n    _ = len(kwargs_lens)",
        "for _ in [1]:\n    continue\n    kwargs_lens[0]['theta_E'] = 9.9",
        "for _ in [1]:\n    break\n    kwargs_lens[0]['theta_E'] = 9.9",
        (
            "def f():\n    global kwargs_lens\n    try:\n"
            "        kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
            "        return\n    finally:\n"
            "        kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
            "f()"
        ),
    ):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
        )
        assert comp.passed, (snippet, comp.messages)


@pytest.mark.parametrize(
    "snippet",
    [
        "def deco(fn):\n    return fn\n@deco\ndef g():\n    return 1\ng()",
        "def h(x):\n    return x + 1\nk = h\nk(2)",
        "def sq(x):\n    return x * x\nlist(map(sq, [1, 2]))",
        "sorted([3, 1, 2], key=lambda v: -v)",
        "class C:\n    a = 1\n    def m(self):\n        return self.a\nC().m()",
    ],
)
def test_helpers_that_change_nothing_do_not_doubt_the_script(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, snippet


def test_a_direct_call_by_name_stays_as_precise_as_before():
    snippet = f"def tweak():\n    {_CHANGE}\ntweak()"
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert "kwargs_lens[0]" in comp.unresolved


_FRESH = "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"


@pytest.mark.parametrize(
    "snippet",
    [
        # Rebinding the object after the code escaped does not undo it: the code runs again later.
        f"f = lambda: kwargs_lens[0].update(theta_E=9.9)\n{_FRESH}\nf()",
        f"def make():\n    def inner():\n        {_CHANGE}\n    return inner\nf = make()\n{_FRESH}\nf()",
        f"def deco(fn):\n    def wrapper():\n        {_CHANGE}\n    return wrapper\n@deco\ndef g():\n    pass\n{_FRESH}\ng()",
        f"class T:\n    f = lambda: kwargs_lens[0].update(theta_E=9.9)\n{_FRESH}\nT.f()",
        f"def tweak():\n    {_CHANGE}\ndef reg():\n    return [tweak]\nfs = reg()\n{_FRESH}\nfs[0]()",
        # A default is not what an unknown caller passes.
        f"def tweak(x=0):\n    if x:\n        {_CHANGE}\nlist(map(tweak, [1]))",
        # A callback that changes the value and then raises still changed it.
        f"def cb():\n    {_CHANGE}\n    raise ValueError\ntry:\n    cb()\nexcept ValueError:\n    pass",
        # Rows the issue lists that need their own test.
        f"def mk():\n    {_CHANGE}\n    return object\nclass C(mk()):\n    pass",
        "f = lambda x=kwargs_lens[0].update(theta_E=9.9): x",
        f"import threading\ndef w():\n    {_CHANGE}\nthreading.Thread(target=w).start()",
        "d = {'a': lambda: kwargs_lens[0].update(theta_E=9.9)}\nd['a']()",
        f"@(lambda fn: fn())\ndef g():\n    {_CHANGE}",
    ],
)
def test_escaped_code_runs_again_where_it_can_matter(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed


def test_a_def_name_that_is_rebound_is_not_walked_as_the_old_body():
    snippet = f"def tweak():\n    {_CHANGE}\ndef mut():\n    pass\ntweak = mut\ntweak()"
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed


def test_rebinding_a_scalar_global_still_reruns_escaped_mutation():
    snippet = (
        "enabled = False\n"
        "def tweak():\n"
        "    if enabled:\n"
        "        kwargs_lens[0]['theta_E'] = 9.9\n"
        "fs = [tweak]\n"
        "unknown_call()\n"
        "enabled = True\n"
        "unknown_call()\n"
        "fs[0]()\n"
    )
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS
    )
    assert not comp.passed
    assert comp.unresolved


@pytest.mark.parametrize(
    "body",
    [
        "for i in range(limit):\n        kwargs_lens[0]['theta_E'] = 9.9",
        "target[limit] = 9.9",
        "target.attr = limit",
    ],
)
def test_rebinding_a_scalar_used_in_an_effectful_context_reruns_escaped_mutation(body):
    snippet = (
        "limit = 1\n"
        "target = kwargs_lens[0]\n"
        "def tweak():\n"
        + "".join(f"    {line}\n" for line in body.splitlines())
        + "fs = [tweak]\n"
        "unknown_call()\n"
        "limit = 2\n"
        "unknown_call()\n"
        "fs[0]()\n"
    )
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS
    )
    assert not comp.passed
    assert comp.unresolved


def test_rebinding_a_scalar_with_both_safe_and_unsafe_uses_reruns_escaped_mutation():
    snippet = (
        "enabled = False\n"
        "def tweak():\n"
        "    if enabled:\n"
        "        kwargs_lens[0]['theta_E'] = 9.9\n"
        "    return enabled * 2\n"
        "fs = [tweak]\n"
        "unknown_call()\n"
        "enabled = True\n"
        "unknown_call()\n"
        "fs[0]()\n"
    )
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS
    )
    assert not comp.passed
    assert comp.unresolved


def _escape_walks(monkeypatch, snippet):
    """Compare the script with the snippet before the render line; also count the walks of escaped code."""
    from dlens.tools import _code_param_check as check

    walks = []
    original = check._Walker.run

    def counting(self, *args, **kwargs):
        if kwargs.get("escaped"):
            walks.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(check._Walker, "run", counting)
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS
    )
    return comp, len(walks)


def test_numpy_clip_out_argument_forces_escaped_function_rewalk(monkeypatch):
    snippet = (
        "import numpy as np\n"
        "values = np.ones(10)\n"
        "external = np.zeros(10)\n"
        "SCALE = 1.0\n"
        "def helper():\n"
        "    return np.clip(values * SCALE, 0, 10, out=external)\n"
        "unknown_call(helper)\n"
        "SCALE = 2.0\n"
        "unknown_call()\n"
    )

    comp, walks = _escape_walks(monkeypatch, snippet)

    assert comp.passed, comp.messages
    assert walks >= 2, walks


@pytest.mark.parametrize(
    "numpy_mutation",
    [
        "np.clip = custom_function",
        "del np.asarray",
    ],
)
def test_numpy_alias_mutation_forces_escaped_function_rewalk(
    monkeypatch, numpy_mutation
):
    snippet = (
        "import numpy as np\n"
        "values = np.ones(10)\n"
        "SCALE = 1.0\n"
        "def custom_function(*args, **kwargs):\n"
        "    return args[0]\n"
        f"{numpy_mutation}\n"
        "def helper():\n"
        "    return np.clip(values * SCALE, 0, 10)\n"
        "unknown_call(helper)\n"
        "SCALE = 2.0\n"
        "unknown_call()\n"
    )

    comp, walks = _escape_walks(monkeypatch, snippet)

    assert comp.passed, comp.messages
    assert walks >= 2, walks


def test_locally_shadowed_numpy_alias_forces_escaped_function_rewalk(
    monkeypatch,
):
    snippet = (
        "import numpy as np\n"
        "values = np.ones(10)\n"
        "SCALE = 1.0\n"
        "def custom_function(*args, **kwargs):\n"
        "    return args[0]\n"
        "def helper():\n"
        "    np = custom_function\n"
        "    return np.clip(values * SCALE, 0, 10)\n"
        "unknown_call(helper)\n"
        "SCALE = 2.0\n"
        "unknown_call()\n"
    )

    comp, walks = _escape_walks(monkeypatch, snippet)

    assert comp.passed, comp.messages
    assert walks >= 2, walks


@pytest.mark.parametrize(
    "rebind",
    [
        "import mymod as np",
        "from mymod import thing as np",
        "try:\n    raise Exception\nexcept Exception as np:\n    pass",
    ],
)
def test_numpy_alias_rebinding_forces_escaped_function_rewalk(
    monkeypatch, rebind
):
    snippet = (
        "import numpy as np\n"
        "values = np.ones(10)\n"
        "SCALE = 1.0\n"
        f"{rebind}\n"
        "def helper():\n"
        "    return np.clip(values * SCALE, 0, 10)\n"
        "unknown_call(helper)\n"
        "SCALE = 2.0\n"
        "unknown_call()\n"
    )

    comp, walks = _escape_walks(monkeypatch, snippet)

    assert comp.passed, comp.messages
    assert walks >= 2, walks


@pytest.mark.parametrize(
    "body",
    [
        "unknown_call(limit)",
        "limit()",
    ],
)
def test_rebinding_a_scalar_used_in_a_call_triggers_escaped_rewalk(body, monkeypatch):
    snippet = (
        "limit = 1\n"
        "def tweak():\n"
        + f"    {body}\n"
        + "fs = [tweak]\n"
        "unknown_call()\n"
        "limit = 2\n"
        "unknown_call()\n"
    )
    comp, walks = _escape_walks(monkeypatch, snippet)
    assert comp.passed, comp.messages
    assert walks >= 2, walks


def test_nested_function_effectful_global_use_triggers_escaped_rewalk(
    monkeypatch,
):
    snippet = (
        "enabled = False\n"
        "def tweak():\n"
        "    def nested():\n"
        "        if enabled:\n"
        "            kwargs_lens[0]['theta_E'] = 9.9\n"
        "    nested()\n"
        "fs = [tweak]\n"
        "unknown_call()\n"
        "enabled = True\n"
        "unknown_call()\n"
        "fs[0]()\n"
    )

    comp, walks = _escape_walks(monkeypatch, snippet)

    assert not comp.passed, comp.messages
    assert walks >= 2, walks


def test_rebinding_a_scalar_used_only_in_return_value_skips_escaped_rewalk(monkeypatch):
    snippet = (
        "SCALE = 1.5\n"
        "class T:\n"
        "    def calculate(self):\n"
        "        return SCALE * 2\n"
        "t = T()\n"
        "unknown_call()\n"
        "SCALE = 2.5\n"
        "unknown_call()\n"
    )
    comp, walks = _escape_walks(monkeypatch, snippet)
    assert comp.passed, comp.messages
    assert walks == 1, walks


def test_rebinding_a_scalar_used_only_in_helper_return_skips_escaped_rewalk(monkeypatch):
    snippet = (
        "SCALE = 1.5\n"
        "def calculate():\n"
        "    return SCALE * 2\n"
        "class T:\n"
        "    def run(self):\n"
        "        return calculate()\n"
        "t = T()\n"
        "unknown_call()\n"
        "SCALE = 2.5\n"
        "unknown_call()\n"
    )
    comp, walks = _escape_walks(monkeypatch, snippet)
    assert comp.passed, comp.messages
    assert walks == 1, walks


def _methods(count, body="return {i}", params="self"):
    text = "class T:\n"
    for i in range(count):
        text += f"    def m{i}({params}):\n        " + body.format(i=i) + "\n"
    return text + "t = T()\n"


_NAMES_OF_8 = ", ".join(f"f{j}" for j in range(8))
def _mesh(count):
    names = ", ".join(f"g{i}" for i in range(count))
    return "".join(
        f"def g{i}():\n    return [{names}]\n"
        for i in range(count)
    )


def _function_registry(count):
    names = ", ".join(f"g{i}" for i in range(count))
    return (
        "".join(f"def g{i}():\n    return {i}\n" for i in range(count))
        + f"fs = [{names}]\n"
        + "unknown_call()\n"
    )


def _helper_chain(depth, with_ifs=False):
    functions = []
    for i in range(depth):
        body = f"return h{i + 1}()\n" if i + 1 < depth else "return 1\n"
        if with_ifs:
            body = (
                "if unknown_flag:\n"
                + "".join(f"        {line}\n" for line in body.rstrip().splitlines())
                + "    return 0\n"
            )
        functions.append(f"def h{i}():\n    " + body)

    return (
        "".join(functions)
        + _methods(20, body="return h0()")
        + "unknown_call()\n"
    )
_SHAPES = {
    "if": (20, _methods(20) + "unknown_call(1)\nif unknown_flag:\n    y = 1\n" * 300),
    "for": (20, _methods(20) + "for k in range(3):\n    np.arange(k)\n" * 100),
    "helpers": (
        20,
        _methods(20)
        + "".join(f"def h{i}():\n    unknown_call(1)\n" for i in range(60))
        + "def main():\n"
        + "".join(f"    h{i}()\n" for i in range(60))
        + "main()\n",
    ),
    "loop_with_plots": (
        8,
        _methods(8)
        + "for cfg in [1, 2, 3]:\n    if cfg > 1:\n        plt.plot([1])\n    else:\n        plt.plot([2])\n"
        + "    plt.show()\n",
    ),
    "same_spelling_as_a_parameter": (
        20,
        _methods(20, body="s = 0\n        for q in range(3):\n            s += x + q\n        return s", params="self, x")
        + "x = unknown_call(1)\nunknown_call(2)\n" * 300,
    ),
    "functions_naming_each_other": (
        8,
        "".join(f"def f{i}():\n    return [{_NAMES_OF_8}]\n" for i in range(8)) + "fs = [f0]\n",
    ),
    "module_global_rebound_repeatedly": (
        20,
        _methods(
            20,
            body="return v * SCALE",
            params="self, v",
        )
        + "unknown_call(1)\n"
        + "".join(
            f"SCALE = {i}.5\na{i} = np.random.normal(0, 1, size=10)\n"
            for i in range(300)
        ),
    ),
    "function_registry_100": (
        100,
        _function_registry(100),
    ),
    "helper_chain_15": (
        20,
        _helper_chain(15),
    ),
    "helper_chain_15_with_ifs": (
        20,
        _helper_chain(15, with_ifs=True),
    ),
    "function_mesh_8": (
        8,
        "import os\n" + _mesh(8) + "fs = [g0]\nos.getcwd()\n",
    ),
    "function_mesh_12": (
        12,
        "import os\n" + _mesh(12) + "fs = [g0]\nos.getcwd()\n",
    ),
    "function_mesh_16": (
        16,
        "import os\n" + _mesh(16) + "fs = [g0]\nos.getcwd()\n",
    ),
    "function_mesh_24": (
        24,
        "import os\n" + _mesh(24) + "fs = [g0]\nos.getcwd()\n",
    ),
    "issue_252_100_calls": (
        20,
        "import numpy as np\n"
        "class Helper:\n"
        + "".join(
            f"    def m{i}(self, v):\n"
            "        w = np.asarray(v) * SCALE\n"
            "        for k in range(4):\n"
            "            w = np.clip(w + k, 0, 10)\n"
            "        return w\n"
            for i in range(20)
        )
        + "h = Helper()\n"
        + "".join(
            f"SCALE = {i}.5\n"
            f"a{i} = np.random.normal(0, 1, size=10)\n"
            for i in range(100)
        ),
    ),
    "issue_252_300_calls": (
        20,
        "import numpy as np\n"
        "class Helper:\n"
        + "".join(
            f"    def m{i}(self, v):\n"
            "        w = np.asarray(v) * SCALE\n"
            "        for k in range(4):\n"
            "            w = np.clip(w + k, 0, 10)\n"
            "        return w\n"
            for i in range(20)
        )
        + "h = Helper()\n"
        + "".join(
            f"SCALE = {i}.5\n"
            f"a{i} = np.random.normal(0, 1, size=10)\n"
            for i in range(300)
        ),
    ),
}


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_escaped_code_is_walked_about_once_not_at_every_call(monkeypatch, shape):
    # Counting the walks keeps the check independent of how fast the machine is.
    count, snippet = _SHAPES[shape]
    comp, walks = _escape_walks(monkeypatch, snippet)
    assert comp.passed, comp.messages
    assert walks == count, walks  # exactly one walk per escaped function


_ALIASED = (
    "import numpy as np\n"
    "target = np.zeros(1)\n"
    "def tweak():\n"
    "    target['theta_E'] = 9.9\n"
    "fs = [tweak]\n"
)


@pytest.mark.parametrize(
    "rebind",
    [
        "target = kwargs_lens[0] or {}",
        "i = unknown_call()\ntarget = i and kwargs_lens[0]",
        "i = unknown_call()\ntarget = kwargs_lens[i]",
        "*_, target = kwargs_lens",
        "d = {'a': kwargs_lens[0]}\nk = unknown_call()\ntarget = d[k]",
        "reg = {'a': kwargs_lens[0]}\ntarget = reg.get('a')",
    ],
)
def test_a_name_rebound_to_something_that_only_aliases_a_tracked_object_runs_the_code_again(rebind):
    snippet = _ALIASED + rebind + "\nfs[0]()"
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved


def test_what_a_function_reads_is_looked_up_again_after_a_scope_ends():
    snippet = (
        "target = [{'theta_E': 0.0}]\n"
        "def h():\n    target[0]['theta_E'] = 9.9\n"
        "def fn():\n    h()\n"
        "def setup():\n    def h():\n        pass\n    return [fn]\n"
        "fs = setup()\n"
        "gs = [fn]\n"
        "target = kwargs_lens\n"
        "fs[0]()"
    )
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved


def test_a_def_name_rebound_to_another_def_runs_the_other_body():
    snippet = f"def tweak():\n    pass\ndef mut():\n    {_CHANGE}\ntweak = mut\ntweak()"
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved


def test_a_def_name_rebound_to_a_harmless_def_still_passes():
    snippet = "def tweak():\n    pass\ndef mut():\n    pass\ntweak = mut\ntweak()"
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, comp.messages


def test_a_thread_that_keeps_changing_a_tracked_object_is_not_passed():
    # Needs both the walk of code that is not called by name and the handling of `while True`.
    snippet = (
        "import threading, time\n"
        "def worker():\n"
        "    while True:\n"
        f"        {_CHANGE}\n"
        "        time.sleep(0.01)\n"
        "threading.Thread(target=worker, daemon=True).start()\n"
        "time.sleep(0.2)"
    )
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved


_TWEAK_ON_TARGET = "target = np.zeros(1)\ndef tweak():\n    target['theta_E'] = 9.9\nfs = [tweak]\n"


@pytest.mark.parametrize(
    "rebind",
    [
        "if len(sys.argv) > 0:\n    target = kwargs_lens[0]",
        "if len(sys.argv) > 0:\n    target = kwargs_lens[0]\nelse:\n    target = kwargs_lens[0]",
        "for _ in range(2):\n    target = kwargs_lens[0]",
        "while len(sys.argv) > 5:\n    target = kwargs_lens[0]",
        "if len(sys.argv) > 0:\n    target = kwargs_lens[0]\nelse:\n    raise SystemExit",
        "for target in kwargs_lens:\n    pass",
        "match len(sys.argv):\n    case 1:\n        target = kwargs_lens[0]\n    case _:\n        pass",
    ],
    ids=["if", "if-else", "for", "while", "if-else-raise", "for-target", "match"],
)
def test_a_rebind_inside_a_branch_runs_escaped_code_again_after_the_join(rebind):
    snippet = _TWEAK_ON_TARGET + rebind + "\nfs[0]()"
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved


def test_a_rebind_inside_a_branch_runs_a_method_and_a_lambda_again_after_the_join():
    method = (
        "target = np.zeros(1)\n"
        "class T:\n    def go(self):\n        target['theta_E'] = 9.9\n"
        "t = T()\n"
        "if len(sys.argv) > 0:\n    target = kwargs_lens[0]\n"
        "t.go()"
    )
    lam = (
        "target = np.zeros(1)\n"
        "fs = [lambda: target.__setitem__('theta_E', 9.9)]\n"
        "if len(sys.argv) > 0:\n    target = kwargs_lens[0]\n"
        "fs[0]()"
    )
    for snippet in (method, lam):
        comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
        assert not comp.passed
        assert comp.unresolved


@pytest.mark.parametrize(
    "snippet",
    [
        # Shadowed exit / quit via def, class, assignment, walrus, import, star-import, targets.
        "def exit():\n    pass\nexit()\nkwargs_lens[0]['theta_E'] = 9.9",
        "def exit():\n    kwargs_lens[0]['theta_E'] = 9.9\nexit()",
        "class exit:\n    pass\nexit()\nkwargs_lens[0]['theta_E'] = 9.9",
        "quit = print\nquit('ok')\nkwargs_lens[0]['theta_E'] = 9.9",
        "_ = (exit := print)\nexit('ok')\nkwargs_lens[0]['theta_E'] = 9.9",
        "from math import floor as exit\nexit(1.5)\nkwargs_lens[0]['theta_E'] = 9.9",
        "from custom_mod import exit\nexit()\nkwargs_lens[0]['theta_E'] = 9.9",
        "from custom_mod import *\nexit()\nkwargs_lens[0]['theta_E'] = 9.9",
        "def run(exit):\n    exit()\n    kwargs_lens[0]['theta_E'] = 9.9\nrun(lambda: None)",
        "for quit in [print]:\n    quit('ok')\n    kwargs_lens[0]['theta_E'] = 9.9",
        "with open('/dev/null') as exit:\n    exit()\n    kwargs_lens[0]['theta_E'] = 9.9",
        "try:\n    raise ValueError\nexcept ValueError as exit:\n    exit()\n    kwargs_lens[0]['theta_E'] = 9.9",
        "match print:\n    case exit:\n        exit('ok')\n        kwargs_lens[0]['theta_E'] = 9.9",
        # Shadowed sys / os via assignment, non-module import, parameter, or mutating the module.
        "import types\nsys = types.SimpleNamespace(exit=lambda: None)\nsys.exit()\nkwargs_lens[0]['theta_E'] = 9.9",
        "import types\nos = types.SimpleNamespace(_exit=lambda code=0: None)\nos._exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import types as sys\nsys.exit()\nkwargs_lens[0]['theta_E'] = 9.9",
        "import os.path as os\nos._exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "from pkg import sys\nsys.exit()\nkwargs_lens[0]['theta_E'] = 9.9",
        "from pkg import os\nos._exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "from custom_mod import *\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "def run(sys):\n    sys.exit()\n    kwargs_lens[0]['theta_E'] = 9.9\nrun(fake)",
        "sys.exit = lambda *a: None\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import os\nos._exit = lambda *a: None\nos._exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "sys.__dict__['exit'] = lambda *a: None\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "setattr(sys, 'exit', lambda *a: None)\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "s = sys\ns.exit = lambda *a: None\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import sys as s\ns.__setattr__('exit', lambda *a: None)\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import sys as s\ns.__dict__['exit'] = lambda *a: None\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import sys as s\nsetattr(s, 'exit', lambda *a: None)\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import os as o\nsetattr(o, '_exit', lambda *a: None)\nos._exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "from unittest import mock\nmock.patch('sys.exit').start()\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "from unittest import mock\nimport sys as s\nmock.patch.object(s, 'exit').start()\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "from unittest import mock\nmock.patch('builtins.exit').start()\nexit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "from unittest import mock\nmock.patch('builtins.quit').start()\nquit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import sys as s\ngetattr(s, '__setattr__')('ex' + 'it', lambda *a: None)\nsys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "type(exit).__call__ = lambda self, *a: None\nexit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "quit.__class__.__call__ = lambda self, *a: None\nquit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "sys.exit = lambda *a: None\nfrom sys import exit\nexit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
    ],
)
def test_shadowed_exit_calls_do_not_terminate_walk(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet


def test_shadowed_os_exit_runs_finally_and_real_exits_still_terminate():
    bad_kl = "[{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
        "import types\nos = types.SimpleNamespace(_exit=lambda code=0: None)\n"
        "try:\n    image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        "    os._exit(0)\n"
        f"finally:\n    image = image_model.image(kwargs_lens={bad_kl}, kwargs_source=kwargs_source)",
    )
    assert not compare_code_to_params(prog, _PARAMS).passed

    # A shadowed/bare-referenced module still records a possible exit so an earlier bad render is caught.
    for prefix, exit_call in (
        ("print(sys)\n", "sys.exit(0)"),
        ("args.exit = 0\n", "sys.exit(0)"),
        ("import os\nprint(os)\n", "os._exit(0)"),
    ):
        prog = _IMAGE_MODEL_PROGRAM.replace(
            "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
            f"{prefix}"
            f"image = image_model.image(kwargs_lens={bad_kl}, kwargs_source=kwargs_source)\n"
            f"{exit_call}\n"
            "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
        )
        assert not compare_code_to_params(prog, _PARAMS).passed, (prefix, exit_call)

    # Real imports (import sys / os / os.path / from sys import exit) and unshadowed exit/quit still exit,
    # so a diverged render after the exit call is unreachable.
    bad_render = f"image = image_model.image(kwargs_lens={bad_kl}, kwargs_source=kwargs_source)\n"
    for suffix in (
        f"sys.exit(0)\n{bad_render}",
        f"note = 'call sys.exit if needed'\nsys.exit(0)\n{bad_render}",
        f"import sys as sys\nsys.exit(0)\n{bad_render}",
        f"import os\nos._exit(0)\n{bad_render}",
        f"import os.path\nos._exit(0)\n{bad_render}",
        f"from sys import exit\nexit(0)\n{bad_render}",
        f"exit(0)\n{bad_render}",
        f"quit(0)\n{bad_render}",
    ):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + suffix, _PARAMS)
        assert comp.passed, (suffix, comp.messages)


@pytest.mark.parametrize(
    ("shadow", "exit_call", "raiser"),
    [
        ("def exit(*a):\n    pass\n", "exit(0)", "raise SystemExit(0)"),
        ("def exit(*a):\n    pass\n", "exit(0)", "raise RuntimeError"),
        ("exit = print\n", "exit(0)", "raise SystemExit(0)"),
        ("import sys as s\nsetattr(s, 'exit', lambda *a: None)\n", "sys.exit(0)", "raise SystemExit(0)"),
        ("import os as o\nsetattr(o, '_exit', lambda *a: None)\n", "os._exit(0)", "raise SystemExit(0)"),
    ],
)
def test_shadowed_exit_followed_by_raise_keeps_later_render(shadow, exit_call, raiser):
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        f"{shadow}"
        f"{exit_call}\n"
        "kwargs_lens[0]['theta_E'] = 9.9\n"
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        f"{raiser}",
    )
    assert not compare_code_to_params(prog, _PARAMS).passed


_BAD_KL = "[{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
_GOOD_KL = "[{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"


@pytest.mark.parametrize(
    "snippet",
    [
        # Top-level mid-try rebind-and-restore before a runtime exception (#191 item 3).
        f"try:\n    kwargs_lens = {_BAD_KL}\n    int('boom')\n    kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass",
        # Same pattern nested inside if, for, match, and inner with.
        (
            f"try:\n    if len(sys.argv) > 1:\n        kwargs_lens = {_BAD_KL}\n        int('boom')\n"
            f"        kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass"
        ),
        (
            f"try:\n    for _ in [1]:\n        kwargs_lens = {_BAD_KL}\n        int('boom')\n"
            f"        kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass"
        ),
        (
            f"try:\n    match len(sys.argv):\n        case _:\n            kwargs_lens = {_BAD_KL}\n"
            f"            int('boom')\n            kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass"
        ),
        (
            f"import contextlib\ntry:\n    with contextlib.suppress(KeyError):\n        kwargs_lens = {_BAD_KL}\n"
            f"        int('boom')\n        kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass"
        ),
        # Mid-try rebind-and-restore via global helper and nested helper.
        (
            f"def tweak():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n    int('boom')\n"
            f"    kwargs_lens = {_GOOD_KL}\ntry:\n    tweak()\nexcept ValueError:\n    pass"
        ),
        (
            f"def inner():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n    int('boom')\n"
            f"    kwargs_lens = {_GOOD_KL}\ndef outer():\n    inner()\ntry:\n    outer()\nexcept ValueError:\n    pass"
        ),
        # Mid-try mutation, walrus (including inside comprehension), or del followed by restore.
        f"try:\n    kwargs_lens[0]['theta_E'] = 9.9\n    int('boom')\n    kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass",
        f"try:\n    if (kwargs_lens := {_BAD_KL}) and int('boom'):\n        pass\n    kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass",
        f"try:\n    _ = [(kwargs_lens := {_BAD_KL}), int('boom')]\n    kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass",
        f"try:\n    del kwargs_lens\n    int('boom')\n    kwargs_lens = {_GOOD_KL}\nexcept ValueError:\n    pass",
        # Mid-try / mid-else / mid-except rebind-and-restore swallowed by finally: return.
        (
            f"def tweak():\n    global kwargs_lens\n    try:\n        kwargs_lens = {_BAD_KL}\n"
            f"        int('boom')\n        kwargs_lens = {_GOOD_KL}\n    finally:\n        return\ntweak()"
        ),
        (
            f"def tweak():\n    global kwargs_lens\n    try:\n        pass\n    except KeyError:\n        pass\n"
            f"    else:\n        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "    finally:\n        return\ntweak()"
        ),
        # Mid-try alias rebind-and-restore triggering an escaped function in except.
        (
            "import numpy as np\ntarget = np.zeros(1)\ndef tweak():\n    target['theta_E'] = 9.9\n"
            "fs = [tweak]\ntry:\n    target = kwargs_lens[0]\n    _ = 1 / 0\n    target = 0\n"
            "except ZeroDivisionError:\n    fs[0]()"
        ),
    ],
)
def test_mid_try_state_changes_are_not_hidden_by_later_restore(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet


@pytest.mark.parametrize(
    "snippet",
    [
        # 1.0 -> 2.5 -> 1.0 inside with contextlib.suppress.
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    kwargs_lens = {_BAD_KL}\n    int('boom')\n    kwargs_lens = {_GOOD_KL}",
        # Pre-existing name rebound once inside with after a potential exception (2.5 -> 1.0).
        f"import contextlib\nkwargs_lens = {_BAD_KL}\nwith contextlib.suppress(ValueError):\n    int('boom')\n    kwargs_lens = {_GOOD_KL}",
        # Nested if, raising if branch, inner try, and multi-item with.
        (
            f"import contextlib\nwith contextlib.suppress(ValueError):\n    if len(sys.argv) > 1:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}"
        ),
        (
            f"import contextlib\nwith contextlib.suppress(ValueError):\n    if len(sys.argv) > 1:\n"
            f"        kwargs_lens = {_BAD_KL}\n        raise ValueError"
        ),
        (
            f"import contextlib\nwith contextlib.suppress(ValueError):\n    try:\n        kwargs_lens = {_BAD_KL}\n"
            f"        int('boom')\n        kwargs_lens = {_GOOD_KL}\n    except KeyError:\n        pass"
        ),
        (
            f"import contextlib\nwith contextlib.suppress(ValueError), open('/dev/null'):\n"
            f"    kwargs_lens = {_BAD_KL}\n    int('boom')\n    kwargs_lens = {_GOOD_KL}"
        ),
        # Global helper called inside with.
        (
            f"import contextlib\ndef tweak():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            f"    int('boom')\n    kwargs_lens = {_GOOD_KL}\nwith contextlib.suppress(ValueError):\n    tweak()"
        ),
        # Mutation, comprehension walrus, or del inside with followed by restore.
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    kwargs_lens[0]['theta_E'] = 9.9\n    int('boom')\n    kwargs_lens = {_GOOD_KL}",
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    _ = [(kwargs_lens := {_BAD_KL}), int('boom')]\n    kwargs_lens = {_GOOD_KL}",
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    del kwargs_lens\n    int('boom')\n    kwargs_lens = {_GOOD_KL}",
        # Suppressed runtime exception (or SystemExit) before return/sys.exit inside with.
        "import contextlib\nwith contextlib.suppress(ValueError):\n    int('boom')\n    sys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import contextlib\nwith contextlib.suppress(SystemExit):\n    sys.exit(0)\nkwargs_lens[0]['theta_E'] = 9.9",
        "import contextlib\ndef f():\n    with contextlib.suppress(ValueError):\n        int('boom')\n        return\n    kwargs_lens[0]['theta_E'] = 9.9\nf()",
        # Alias rebind-and-restore inside with triggering an escaped function afterwards.
        (
            "import contextlib, numpy as np\ntarget = np.zeros(1)\ndef tweak():\n    target['theta_E'] = 9.9\n"
            "fs = [tweak]\nwith contextlib.suppress(ZeroDivisionError):\n    target = kwargs_lens[0] or {}\n"
            "    _ = 1 / 0\n    target = 0\nfs[0]()"
        ),
    ],
)
def test_mid_with_state_changes_and_conflicts_are_unresolved(snippet):
    comp = compare_code_to_params(
        _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
    )
    assert not comp.passed, snippet


def test_mid_try_and_with_renders_nonlocal_and_nameerror_fallback():
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    bad_render = f"image = image_model.image(kwargs_lens={_BAD_KL}, kwargs_source=kwargs_source)"

    # Mid-try and mid-with bad render followed by runtime exception and good render,
    # plus finally rendering a transiently rebound parameter.
    for replacement in (
        f"try:\n    {bad_render}\n    int('boom')\n    {render}\nexcept ValueError:\n    pass",
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    {bad_render}\n    int('boom')\n    {render}",
        f"import contextlib\n{bad_render}\nwith contextlib.suppress(ValueError):\n    int('boom')\n    {render}",
        f"try:\n    kwargs_lens = {_BAD_KL}\n    int('boom')\n    kwargs_lens = {_GOOD_KL}\nfinally:\n    {render}",
        (
            f"import contextlib\nwith contextlib.suppress(ValueError):\n    try:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            f"    finally:\n        {render}"
        ),
    ):
        prog = _IMAGE_MODEL_PROGRAM.replace(render, replacement)
        assert not compare_code_to_params(prog, _PARAMS).passed, replacement

    # Name absent before with, defined twice (2.5 -> 1.0) or mutated then restored inside with.
    kl_line = "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    for replacement in (
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    kwargs_lens = {_BAD_KL}\n    int('boom')\n    kwargs_lens = {_GOOD_KL}",
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    kwargs_lens = {_GOOD_KL}\n    kwargs_lens[0]['theta_E'] = 9.9\n    int('boom')\n    kwargs_lens = {_GOOD_KL}",
        # Single definition inside with followed by an except NameError fallback must NOT pass.
        (
            "import contextlib\nwith contextlib.suppress(ValueError):\n    int('boom')\n"
            f"    kwargs_lens = {_GOOD_KL}\ntry:\n    _ = kwargs_lens\nexcept NameError:\n"
            f"    kwargs_lens = {_BAD_KL}"
        ),
        (
            "import contextlib\nwith contextlib.suppress(ValueError):\n    int('boom')\n"
            "    theta = 1.0\ntry:\n    _ = theta\nexcept NameError:\n    theta = 2.5\n"
            "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
        ),
    ):
        prog = _IMAGE_MODEL_PROGRAM.replace(kl_line, replacement)
        assert not compare_code_to_params(prog, _PARAMS).passed, replacement

    # Single render inside with followed by an except NameError fallback render must NOT pass.
    fallback_render = _IMAGE_MODEL_PROGRAM.replace(
        render,
        f"import contextlib\nwith contextlib.suppress(ValueError):\n    int('boom')\n    {render}\n"
        f"try:\n    _ = image\nexcept NameError:\n    {bad_render}",
    )
    assert not compare_code_to_params(fallback_render, _PARAMS).passed

    # nonlocal helper rebind-and-restore inside try and inside with.
    head, body = _IMAGE_MODEL_PROGRAM.split("numPix = 64")
    indented = "".join(f"    {line}\n" if line.strip() else "\n" for line in ("numPix = 64" + body).splitlines())
    for wrapper in (
        "    try:\n        swap()\n    except ValueError:\n        pass\n",
        "    import contextlib\n    with contextlib.suppress(ValueError):\n        swap()\n",
    ):
        nonlocal_prog = (
            head
            + "def main():\n"
            + indented.replace(
                "    image = image_model.image(",
                "    def swap():\n"
                "        nonlocal kwargs_lens\n"
                f"        kwargs_lens = {_BAD_KL}\n"
                "        int('boom')\n"
                f"        kwargs_lens = {_GOOD_KL}\n"
                + wrapper
                + "    image = image_model.image(",
            )
            + "\nmain()\n"
        )
        assert not compare_code_to_params(nonlocal_prog, _PARAMS).passed, wrapper


def test_mid_try_and_with_option_b_non_regressions():
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    kl_line = "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"

    # Option B: a single first-time render or definition inside with keeps passing.
    with_render = _IMAGE_MODEL_PROGRAM.replace(
        render, f"import warnings\nwith warnings.catch_warnings():\n    {render}"
    )
    assert compare_code_to_params(with_render, _PARAMS).passed

    with_def = _IMAGE_MODEL_PROGRAM.replace(
        kl_line, f"import warnings\nwith warnings.catch_warnings():\n    {kl_line}"
    )
    assert compare_code_to_params(with_def, _PARAMS).passed

    with_branches_render = _IMAGE_MODEL_PROGRAM.replace(
        render,
        f"import warnings\nwith warnings.catch_warnings():\n"
        f"    if len(sys.argv) > 1:\n        {render}\n"
        f"    else:\n        y = 1\n        {render}",
    )
    assert compare_code_to_params(with_branches_render, _PARAMS).passed

    with_try_finally_render = _IMAGE_MODEL_PROGRAM.replace(
        render,
        f"import warnings\nwith warnings.catch_warnings():\n"
        f"    try:\n        {render}\n"
        f"    finally:\n        log = 'done'",
    )
    assert compare_code_to_params(with_try_finally_render, _PARAMS).passed

    with_helper_render_return = _IMAGE_MODEL_PROGRAM.replace(
        render,
        f"def go():\n    with open('/dev/null'):\n        {render}\n        return image\ngo()",
    )
    assert compare_code_to_params(with_helper_render_return, _PARAMS).passed

    # Local helper variables, comprehension targets, class attributes, and flat copies inside try/with pass.
    for snippet in (
        "import warnings\nwith warnings.catch_warnings():\n    tmp = kwargs_lens[0].copy()\n    tmp['theta_E'] = 9.9",
        f"import warnings\ndef scratch():\n    kwargs_lens = {_BAD_KL}\nwith warnings.catch_warnings():\n    scratch()",
        f"def scratch():\n    kwargs_lens = {_BAD_KL}\ntry:\n    scratch()\nexcept ValueError:\n    pass",
        "import warnings\nwith warnings.catch_warnings():\n    _ = [kwargs_lens for kwargs_lens in [1, 2]]",
        "try:\n    _ = [kwargs_lens for kwargs_lens in [1, 2]]\nexcept ValueError:\n    pass",
        "import warnings\nwith warnings.catch_warnings():\n    class C:\n        kwargs_lens = 123",
        "try:\n    class C:\n        kwargs_lens = 123\nexcept ValueError:\n    pass",
    ):
        comp = compare_code_to_params(
            _insert_before(_IMAGE_MODEL_PROGRAM, "image = image_model.image(", snippet), _PARAMS
        )
        assert comp.passed, (snippet, comp.messages)


@pytest.mark.parametrize(
    "suffix",
    [
        # Mid-except conflict reaching finally (with outer try catching the exception).
        (
            "try:\n    try:\n        raise KeyError\n    except KeyError:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "    finally:\n        image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "except ValueError:\n    pass\n"
        ),
        # Mid-else conflict reaching finally.
        (
            "try:\n    try:\n        pass\n    except KeyError:\n        pass\n    else:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "    finally:\n        image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "except ValueError:\n    pass\n"
        ),
        # Mid-try conflict before return reaching finally (no fall-through path).
        (
            "def go():\n    global kwargs_lens\n    try:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "        return\n"
            "    finally:\n        image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "try:\n    go()\nexcept ValueError:\n    pass\n"
        ),
        # Same pattern with break, continue, sys.exit(), and os._exit() before finally.
        (
            "try:\n    for _ in [1]:\n        try:\n"
            f"            kwargs_lens = {_BAD_KL}\n            int('boom')\n            kwargs_lens = {_GOOD_KL}\n"
            "            break\n"
            "        finally:\n            image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "except ValueError:\n    pass\n"
        ),
        (
            "try:\n    for _ in [1]:\n        try:\n"
            f"            kwargs_lens = {_BAD_KL}\n            int('boom')\n            kwargs_lens = {_GOOD_KL}\n"
            "            continue\n"
            "        finally:\n            image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "except ValueError:\n    pass\n"
        ),
        (
            "try:\n    try:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "        sys.exit(0)\n"
            "    finally:\n        image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "except ValueError:\n    pass\n"
        ),
        (
            "import os\ntry:\n    try:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "        os._exit(0)\n"
            "    finally:\n        image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "except ValueError:\n    pass\n"
        ),
        # Mid-except and mid-else conflicts before return reaching finally.
        (
            "def go():\n    global kwargs_lens\n    try:\n        raise KeyError\n    except KeyError:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "        return\n"
            "    finally:\n        image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "try:\n    go()\nexcept ValueError:\n    pass\n"
        ),
        (
            "def go():\n    global kwargs_lens\n    try:\n        pass\n    except KeyError:\n        pass\n"
            f"    else:\n        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "        return\n"
            "    finally:\n        image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
            "try:\n    go()\nexcept ValueError:\n    pass\n"
        ),
        # Mid-try conflict before return with finally: return swallowing the runtime exception.
        (
            "def go():\n    global kwargs_lens\n    try:\n"
            f"        kwargs_lens = {_BAD_KL}\n        int('boom')\n        kwargs_lens = {_GOOD_KL}\n"
            "        return\n    finally:\n        return\n"
            "go()\nimage = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        ),
        # Mid-try conflict on a helper variable reassigned to kwargs_lens in finally after return.
        (
            "def go():\n    global kwargs_lens\n    old_kl = kwargs_lens\n    try:\n"
            f"        old_kl = {_BAD_KL}\n        int('boom')\n        old_kl = {_GOOD_KL}\n"
            "        return\n    finally:\n        kwargs_lens = old_kl\n"
            "try:\n    go()\nexcept ValueError:\n    pass\n"
            "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        ),
    ],
)
def test_mid_exception_in_except_else_or_abrupt_exit_reaches_finally(suffix):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + suffix, _PARAMS)
    assert not comp.passed, suffix


_RENDER = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"


def _with_render(call: str) -> str:
    return _IMAGE_MODEL_PROGRAM.replace(_RENDER, call)


@pytest.mark.parametrize(
    "call",
    [
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
        "image = image_model.image(kwargs_lens, kwargs_source)",
        "image = image_model.image(kwargs_lens, kwargs_source, unconvolved=False, source_add=True)",
        "image = image_model.image(kwargs_lens, kwargs_source, lens_light_add=False)",
        "image = image_model.image(kwargs_lens, kwargs_source, point_source_add=False)",
    ],
)
def test_render_flags_at_their_defaults_still_pass(call):
    comp = compare_code_to_params(_with_render(call), _PARAMS)
    assert comp.passed, (call, comp.diverged, comp.unresolved)
    assert "unconvolved" in comp.matched and "source_add" in comp.matched


@pytest.mark.parametrize(
    ("call", "flag", "actual"),
    [
        ("image = image_model.image(kwargs_lens, kwargs_source, unconvolved=True)", "unconvolved", True),
        ("image = image_model.image(kwargs_lens, kwargs_source, source_add=False)", "source_add", False),
        # unconvolved is the seventh parameter: kwargs_extinction and kwargs_special sit in between.
        ("image = image_model.image(kwargs_lens, kwargs_source, None, None, None, None, True)",
         "unconvolved", True),
        # lenstronomy tests `source_add is True`, so 1 drops the source just as False does.
        ("image = image_model.image(kwargs_lens, kwargs_source, source_add=1)", "source_add", 1),
        ("flag = True\nimage = image_model.image(kwargs_lens, kwargs_source, unconvolved=flag)",
         "unconvolved", True),
        ("extra = {'source_add': False}\nimage = image_model.image(kwargs_lens, kwargs_source, **extra)",
         "source_add", False),
    ],
)
def test_render_flag_that_drops_the_psf_or_the_source_diverges(call, flag, actual):
    comp = compare_code_to_params(_with_render(call), _PARAMS)
    assert not comp.passed, call
    assert _diverged(comp) == {flag: actual}
    assert flag not in comp.matched


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("import os\nflag = os.environ.get('X') == '1'\n"
         "image = image_model.image(kwargs_lens, kwargs_source, unconvolved=flag)",
         {"unconvolved"}),
        ("import os\nextra = dict(os.environ)\n"
         "image = image_model.image(kwargs_lens, kwargs_source, **extra)",
         {"unconvolved", "source_add"}),
        ("args = [kwargs_lens, kwargs_source]\nimage = image_model.image(*args)",
         {"unconvolved", "source_add"}),
    ],
)
def test_render_flag_computed_at_runtime_is_unresolved_never_matched(call, expected):
    comp = compare_code_to_params(_with_render(call), _PARAMS)
    assert not comp.passed, call
    assert expected <= set(comp.unresolved), (call, comp.unresolved)
    assert not expected & set(comp.matched)
    assert not expected & {c.field for c in comp.diverged}


@pytest.mark.parametrize(
    "call",
    [
        "image = image_model.image(kwargs_lens, kwargs_source, kwargs_lens_light=None, kwargs_ps=None, "
        "kwargs_extinction=None, kwargs_special=None)",
        "image = image_model.image(kwargs_lens, kwargs_source, None, None, None, None)",
        "extra = {'kwargs_lens_light': None, 'kwargs_ps': None}\n"
        "image = image_model.image(kwargs_lens, kwargs_source, **extra)",
    ],
)
def test_extra_render_kwargs_none_still_pass(call):
    comp = compare_code_to_params(_with_render(call), _PARAMS)
    assert comp.passed, (call, comp.messages)


@pytest.mark.parametrize(
    ("call", "kwarg"),
    [
        ("image = image_model.image(kwargs_lens, kwargs_source, kwargs_lens_light=[{'amp': 40.0}])",
         "kwargs_lens_light"),
        ("image = image_model.image(kwargs_lens, kwargs_source, kwargs_ps=[{'ra_source': 0.05}])",
         "kwargs_ps"),
        ("image = image_model.image(kwargs_lens, kwargs_source, kwargs_extinction=[{}])",
         "kwargs_extinction"),
        ("image = image_model.image(kwargs_lens, kwargs_source, kwargs_special={'delta_x_image': [0.0]})",
         "kwargs_special"),
        ("image = image_model.image(kwargs_lens, kwargs_source, kwargs_lens_light=[])",
         "kwargs_lens_light"),
        # Positional 3rd–6th arguments.
        ("image = image_model.image(kwargs_lens, kwargs_source, [{'amp': 40.0}])",
         "kwargs_lens_light"),
        ("image = image_model.image(kwargs_lens, kwargs_source, None, [{'ra_source': 0.05}])",
         "kwargs_ps"),
        ("image = image_model.image(kwargs_lens, kwargs_source, None, None, [{}])",
         "kwargs_extinction"),
        ("image = image_model.image(kwargs_lens, kwargs_source, None, None, None, {'a': 1})",
         "kwargs_special"),
        # Resolved **dict and runtime-computed value.
        ("extra = {'kwargs_lens_light': [{'amp': 40.0}]}\n"
         "image = image_model.image(kwargs_lens, kwargs_source, **extra)",
         "kwargs_lens_light"),
        ("import os\nval = os.environ.get('X')\n"
         "image = image_model.image(kwargs_lens, kwargs_source, kwargs_ps=val)",
         "kwargs_ps"),
    ],
)
def test_extra_render_kwargs_non_none_fail_without_shifting_field_totals(call, kwarg):
    baseline = compare_code_to_params(_IMAGE_MODEL_PROGRAM, _PARAMS)
    base_total = (
        len(baseline.matched) + len(baseline.diverged) + len(baseline.missing) + len(baseline.unresolved)
    )
    comp = compare_code_to_params(_with_render(call), _PARAMS)
    assert not comp.passed, call
    assert any(kwarg in msg for msg in comp.messages), (call, comp.messages)
    total = len(comp.matched) + len(comp.diverged) + len(comp.missing) + len(comp.unresolved)
    assert total == base_total, (call, total, base_total)
    assert kwarg not in comp.matched and kwarg not in comp.unresolved
    assert kwarg not in {d.field for d in comp.diverged}


@pytest.mark.parametrize(
    "snippet",
    [
        # The default is the tracked object itself, and the body edits it through the
        # parameter. The function runs where the walker can't follow the call, so the
        # parameter's value is unknown, but it still aliases the default.
        "f = lambda d=kwargs_lens[0]: d.update(theta_E=9.9)\nf()",
        "(lambda d=kwargs_lens[0]: d.update(theta_E=9.9))()",
        "f = lambda d=kwargs_lens[0]: d.__setitem__('theta_E', 9.9)\nf()",
        "f = lambda L=kwargs_lens: L[0].update(theta_E=9.9)\nf()",
        "def f(d=kwargs_lens[0]):\n    d['theta_E'] = 9.9\nfs = [f]\nfs[0]()",
        "def f(d=kwargs_lens[0]):\n    d['theta_E'] = 9.9\ng = f\ng()",
        "def f(*, d=kwargs_lens[0]):\n    d['theta_E'] = 9.9\nfs = [f]\nfs[0]()",
        "def f(d=kwargs_lens[0]):\n    d['theta_E'] = 9.9\nfs = {'run': f}\nfs['run']()",
        "def f(*, d=kwargs_lens[0]):\n    d['theta_E'] = 9.9\ng = f\ng()",
        "fs = [lambda d=kwargs_lens[0]: d.__setitem__('theta_E', 9.9)]\nfs[0]()",
    ],
)
def test_edit_through_default_of_escaped_function_is_unresolved(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert any(f.startswith("kwargs_lens") for f in comp.unresolved), comp.unresolved


@pytest.mark.parametrize(
    "snippet",
    [
        "f = lambda d=kwargs_lens[0]: d['theta_E'] * 2\nx = f()",
        "def f(d=kwargs_lens[0]):\n    return d.get('theta_E')\nfs = [f]\nx = fs[0]()",
        "f = lambda s=2.0: s * 3\nx = f()",
    ],
)
def test_read_only_default_of_escaped_function_still_passes(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    ("replacement", "expected_unresolved"),
    [
        # #566 shape 1: edit followed by sys.exit(0) in try, render in finally.
        (
            "try:\n    kwargs_lens[0]['theta_E'] = 9.9\n    sys.exit(0)\n"
            f"finally:\n    {_RENDER}",
            ["kwargs_lens[0]"],
        ),
        # #566 shape 2: edit followed by return in a function's try, render in finally.
        (
            "def go():\n    try:\n        kwargs_lens[0]['theta_E'] = 9.9\n        return\n"
            f"    finally:\n        global image\n        {_RENDER}\ngo()",
            ["kwargs_lens[0]"],
        ),
        # Same precision for edit + break in a loop's try and edit + fallthrough, render in finally.
        (
            "while True:\n    try:\n        kwargs_lens[0]['theta_E'] = 9.9\n        break\n"
            f"    finally:\n        {_RENDER}",
            ["kwargs_lens[0]"],
        ),
        (
            "try:\n    kwargs_lens[0]['theta_E'] = 9.9\n"
            f"finally:\n    {_RENDER}",
            ["kwargs_lens[0]"],
        ),
        # Mid-try rebind-and-restore before sys.exit(0) keeps unchanged fields matched.
        (
            f"try:\n    kwargs_lens = {_BAD_KL}\n    int('boom')\n    kwargs_lens = {_GOOD_KL}\n"
            f"    sys.exit(0)\nfinally:\n    {_RENDER}",
            ["kwargs_lens"],
        ),
    ],
)
def test_try_edit_with_render_in_finally_reports_only_changed_field_unresolved(
    replacement, expected_unresolved
):
    comp = compare_code_to_params(_with_render(replacement), _PARAMS)
    assert not comp.passed, replacement
    assert comp.diverged == [] and comp.missing == []
    assert comp.unresolved == expected_unresolved, (replacement, comp.unresolved)


_RENDER_CALL = _RENDER.removeprefix("image = ")


def _render_first(nested: str) -> str:
    """A generator that renders, then runs ``nested`` (lines of its body) before it returns."""
    return (f"def render():\n    out = {_RENDER_CALL}\n{nested}    return out\n"
            f"frames = render()\n{_WRONG_LENS}image = next(frames)")


@pytest.mark.parametrize(
    "replacement",
    [
        # The body runs when the generator is advanced, after kwargs_lens is rebound.
        f"def render():\n    yield {_RENDER_CALL}\nframes = render()\n{_WRONG_LENS}image = next(frames)",
        f"def render():\n    yield {_RENDER_CALL}\nframes = render()\n{_WRONG_LENS}for image in frames:\n    pass",
        f"def inner():\n    yield {_RENDER_CALL}\ndef render():\n    yield from inner()\n"
        f"frames = render()\n{_WRONG_LENS}image = next(frames)",
        # A yield that can never run still makes the function a generator.
        f"def render():\n    return {_RENDER_CALL}\n    yield\nframes = render()\n{_WRONG_LENS}image = next(frames, None)",
        # A nested def's defaults, annotations and decorators, and a nested class's bases, are
        # evaluated in the outer function's scope.
        _render_first("    def keep(x=(yield)):\n        pass\n"),
        _render_first("    def keep(x: (yield)):\n        pass\n"),
        _render_first("    def keep() -> (yield):\n        pass\n"),
        _render_first("    @((yield) or (lambda f: f))\n    def keep():\n        pass\n"),
        _render_first("    class K((yield) or object):\n        pass\n"),
        f"def render():\n    yield from [{_RENDER_CALL}]\nframes = render()\n{_WRONG_LENS}image = next(frames)",
        # The coroutine runs when it is awaited.
        f"import asyncio\nasync def render():\n    return {_RENDER_CALL}\n"
        f"job = render()\n{_WRONG_LENS}image = asyncio.run(job)",
    ],
)
def test_generator_or_coroutine_body_does_not_run_at_the_call(replacement):
    comp = compare_code_to_params(_with_render(replacement), _PARAMS)
    assert not comp.passed, replacement
    assert "kwargs_lens" in comp.unresolved, (replacement, comp.unresolved)


def test_generator_that_edits_its_argument_lets_the_argument_escape():
    # Advancing g edits kwargs_lens[0] through tweak's parameter.
    snippet = f"def tweak(d):\n    d['theta_E'] = 2.5\n    yield\ng = tweak(kwargs_lens[0])\nnext(g)\n{_RENDER}"
    comp = compare_code_to_params(_with_render(snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved == ["kwargs_lens[0]"], comp.unresolved


def test_global_write_in_a_generator_that_is_never_advanced_is_unresolved():
    # fix() only creates the generator, so the script renders the wrong lens.
    snippet = (f"VALID = kwargs_lens\n{_WRONG_LENS}"
               f"def fix():\n    global kwargs_lens\n    kwargs_lens = VALID\n    yield\nfix()\n{_RENDER}")
    comp = compare_code_to_params(_with_render(snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved == ["kwargs_lens"], comp.unresolved


@pytest.mark.parametrize(
    "replacement",
    [
        f"def render():\n    return {_RENDER_CALL}\nimage = render()",
        # A yield in a nested def or lambda belongs to that scope, not to render.
        f"def render():\n    def frames():\n        yield 1\n    return {_RENDER_CALL}\nimage = render()",
        f"def render():\n    f = lambda: (yield)\n    return {_RENDER_CALL}\nimage = render()",
    ],
)
def test_plain_helper_still_runs_at_the_call(replacement):
    comp = compare_code_to_params(_with_render(replacement), _PARAMS)
    assert comp.passed, (replacement, comp.messages)


def test_imported_name_counts_as_bound_before_with_block():
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        "import contextlib\n"
        "from math import pi as theta\n"
        "with contextlib.suppress(ValueError):\n"
        "    int('boom')\n"
        "    theta = 1.0\n"
        "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
    )
    assert not compare_code_to_params(prog, _PARAMS).passed


def test_nested_helper_global_write_propagates_to_module_scope():
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
        "def g():\n"
        "    global kwargs_lens\n"
        "    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "def f():\n"
        "    g()\n"
        "f()\n"
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
    )
    assert not compare_code_to_params(prog, _PARAMS).passed


def test_class_body_global_declaration_is_honoured():
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
        "class C:\n"
        "    global kwargs_lens\n"
        "    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
    )
    assert not compare_code_to_params(prog, _PARAMS).passed


@pytest.mark.parametrize(
    "replacement",
    [
        (
            "import contextlib\n"
            "with contextlib.suppress(Exception):\n"
            "    from math import pi as theta\n"
            "    1 / 0\n"
            "    theta = 1.0\n"
            "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
        ),
        (
            "import contextlib\n"
            "with contextlib.suppress(Exception):\n"
            "    from math import pi as theta\n"
            "    assert False\n"
            "    theta = 1.0\n"
            "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
        ),
    ],
)
def test_import_inside_suppress_records_exception_point(replacement):
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        replacement,
    )
    assert not compare_code_to_params(prog, _PARAMS).passed


def test_import_rebinds_function_name():
    snippet = (
        "def g(d, k, v):\n"
        "    return None\n"
        "from operator import setitem as g\n"
        "g(kwargs_lens[0], 'theta_E', 9.9)"
    )
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


def test_ordinary_imports_and_single_with_definition_still_pass():
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        "import contextlib\n"
        "import numpy as np\n"
        "with contextlib.suppress(ValueError):\n"
        "    theta = 1.0\n"
        "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
    )
    comp = compare_code_to_params(prog, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    "snippet",
    [
        # Caller's own local overwriting callee's global write
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            f"def f():\n    g()\n    kwargs_lens = {_GOOD_KL}\nf()"
        ),
        # Escaped functions calling a global-writing helper
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "def f():\n    g()\nh = f\nh()"
        ),
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "(lambda: g())()"
        ),
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "def deco(fn):\n    return fn\n@deco\ndef f():\n    g()\nf()"
        ),
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "def f():\n    g()\nfs = [f]\nfs[0]()"
        ),
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "def f(_):\n    g()\nlist(map(f, [0]))"
        ),
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "class K:\n    def m(self):\n        g()\nK().m()"
        ),
        # Class body calling a global-writing helper, nested class, and exception after write
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "class C:\n    g()"
        ),
        (
            f"class A:\n    class B:\n        global kwargs_lens\n        kwargs_lens = {_BAD_KL}"
        ),
        (
            "import contextlib\n"
            "with contextlib.suppress(ValueError):\n"
            "    class C:\n"
            "        global kwargs_lens\n"
            f"        kwargs_lens = {_BAD_KL}\n"
            "        int('boom')\n"
            f"        kwargs_lens = {_GOOD_KL}"
        ),
        (
            "try:\n"
            "    class C:\n"
            "        global kwargs_lens\n"
            f"        kwargs_lens = {_BAD_KL}\n"
            "        int('boom')\n"
            f"        kwargs_lens = {_GOOD_KL}\n"
            "except ValueError:\n"
            "    pass"
        ),
        # Comprehension calling a global-writing helper
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "[g() for _ in range(1)]"
        ),
        # Class body binds a class attribute with the same name as a helper's global write
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            f"class C:\n    g()\n    kwargs_lens = {_GOOD_KL}"
        ),
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            "def f():\n    g()\n"
            f"class C:\n    f()\n    kwargs_lens = {_GOOD_KL}"
        ),
        (
            f"def g():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\n"
            f"class A:\n    class B:\n        g()\n        kwargs_lens = {_GOOD_KL}"
        ),
    ],
)
def test_scoping_edge_cases_report_unresolved(snippet):
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


_REBIND_LENS = "old = kwargs_lens\nkwargs_lens = None\n"


@pytest.mark.parametrize(
    "snippet",
    [
        # Python evaluates a default once, when the def or lambda runs. Rebinding the name
        # in the default before the call doesn't change which object the parameter holds.
        "def f(d=kwargs_lens[0]):\n    d['theta_E'] = 9.9\n" + _REBIND_LENS + "f()\nkwargs_lens = old",
        "first = kwargs_lens[0]\ndef f(d=first):\n    d['theta_E'] = 9.9\nfirst = {}\nf()",
        "def f(d=kwargs_lens[0]):\n    d['theta_E'] = 9.9\n" + _REBIND_LENS
        + "fs = [f]\nfs[0]()\nkwargs_lens = old",
        "first = kwargs_lens[0]\ndef f(d=first):\n    d['theta_E'] = 9.9\nfirst = {}\nh = f\nh()",
        # Lambda versions of the two escaped calls.
        "f = lambda d=kwargs_lens[0]: d.update(theta_E=9.9)\n" + _REBIND_LENS
        + "fs = [f]\nfs[0]()\nkwargs_lens = old",
        "first = kwargs_lens[0]\nf = lambda d=first: d.update(theta_E=9.9)\nfirst = {}\nh = f\nh()",
        # A default that doesn't resolve to a known value still holds the objects it was
        # built from: a loop rebinding, or a conditional default with or without one.
        "first = kwargs_lens[0]\ndef f(d=first):\n    d['theta_E'] = 9.9\nfor first in [{}]:\n    pass\nf()",
        "first = kwargs_lens[0] if len(sys.argv) > 0 else {}\ndef f(d=first):\n    d['theta_E'] = 9.9\nf()",
        "def f(d=kwargs_lens[0] if len(sys.argv) > 0 else {}):\n    d['theta_E'] = 9.9\nf()",
        # A def again in an `if` may not run, so the call may reach the first f.
        "d = kwargs_lens[0]\ndef f(x=d):\n    x['theta_E'] = 9.9\nif len(sys.argv) > 5:\n    d = {}\n"
        "    def f(x=d):\n        x['theta_E'] = 9.9\nfs = [f]\nfs[0]()",
        # The same in a loop that may not run, and with the name set to None first.
        "d = kwargs_lens[0]\ndef f(x=d):\n    x['theta_E'] = 9.9\nfor _ in range(len(sys.argv) - 2):\n    d = {}\n"
        "    def f(x=d):\n        x['theta_E'] = 9.9\nfs = [f]\nfs[0]()",
        "d = kwargs_lens[0]\ndef f(x=d):\n    x['theta_E'] = 9.9\nif len(sys.argv) > 5:\n    f = None\n    d = {}\n"
        "    def f(x=d):\n        x['theta_E'] = 9.9\nfs = [f]\nfs[0]()",
        # The default only holds kwargs_lens[0] on the loop's fourth pass.
        "a = {}\nb = {}\nc = {}\nfs = []\nfor i in range(4):\n    fs.append(lambda x=c: x.update(theta_E=9.9))\n"
        "    c = b\n    b = a\n    a = kwargs_lens[0]\nfs[-1]()",
        # int('x') raises, so the `finally` runs the def or lambda before the name is rebound.
        "d = kwargs_lens[0]\ntry:\n    try:\n        int('x')\n        d = {}\n    finally:\n"
        "        def f(x=d):\n            x['theta_E'] = 9.9\nexcept ValueError:\n    pass\nfs = [f]\nfs[0]()",
        "c = kwargs_lens[0]\nfs = []\ntry:\n    try:\n        int('x')\n        c = {}\n    finally:\n"
        "        fs.append(lambda x=c: x.update(theta_E=9.9))\nexcept ValueError:\n    pass\nfs[0]()",
        # A generator's body runs at next(), so the default is taken there, not at gen().
        "c = {}\nfs = []\ndef gen():\n    fs.append(lambda x=c: x.update(theta_E=9.9))\n    yield\n"
        "g = gen()\nc = kwargs_lens[0]\nnext(g)\nc = {}\nfs[0]()",
        "c = {}\nfs = []\ndef gen():\n    def f(x=c):\n        x['theta_E'] = 9.9\n    fs.append(f)\n    yield\n"
        "g = gen()\nc = kwargs_lens[0]\nnext(g)\nc = {}\nfs[0]()",
    ],
)
def test_edit_through_default_bound_before_its_name_is_rebound_is_unresolved(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert any(f.startswith("kwargs_lens") for f in comp.unresolved), comp.unresolved


@pytest.mark.parametrize(
    "snippet",
    [
        # Read-only uses of a default whose name is rebound before the call.
        "def f(d=kwargs_lens[0]):\n    return d['theta_E'] * 2\n" + _REBIND_LENS + "x = f()\nkwargs_lens = old",
        "first = kwargs_lens[0]\nf = lambda d=first: d.get('theta_E')\nfirst = {}\nx = f()",
        # A constant default, with its spelling reused before the call.
        "def f(s=2.0):\n    return s * 3\ns = 5.0\nx = f()",
        # The default held a plain dict when the def ran; pointing the name at kwargs_lens[0]
        # afterwards doesn't make the call edit it.
        "x = {}\ndef f(d=x):\n    d['theta_E'] = 9.9\nx = kwargs_lens[0]\nf()",
        "x = {}\nf = lambda d=x: d.update(theta_E=9.9)\nx = kwargs_lens[0]\nfs = [f]\nfs[0]()",
    ],
)
def test_read_only_default_bound_before_its_name_is_rebound_still_passes(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, comp.messages


def _render_with_default(before: str, default: str, after: str) -> str:
    """A render inside a function whose theta_E comes from a parameter default."""
    kl = "[{'theta_E': t, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    return _with_render(
        f"{before}def render(t={default}):\n"
        f"    return image_model.image(kwargs_lens={kl}, kwargs_source=kwargs_source)\n"
        f"{after}image = render()"
    )


def _render_redefined(opener: str, first: str, closer: str, default: str = "th") -> str:
    """A render whose function is defined again inside a block that may not run."""
    kl = "[{'theta_E': t, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    body = f"    return image_model.image(kwargs_lens={kl}, kwargs_source=kwargs_source)\n"
    return _with_render(
        f"th = 2.5\ndef render(t={default}):\n{body}"
        f"{opener}\n    {first}th = 1.0\n    def render(t={default}):\n    {body}"
        f"{closer}image = render()"
    )


def _render_def(name: str = "render", default: str = "th", indent: str = "") -> str:
    """The source of a function that renders with theta_E from its default."""
    kl = "[{'theta_E': t, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    return (
        f"{indent}def {name}(t={default}):\n"
        f"{indent}    return image_model.image(kwargs_lens={kl}, kwargs_source=kwargs_source)\n"
    )


def _render_in_finally(stmt: str, exc: str) -> str:
    """A render whose function is defined in a `finally` that ``stmt`` may reach before th = 1.0."""
    return _with_render(
        f"th = 2.5\ntry:\n    try:\n        {stmt}\n        th = 1.0\n    finally:\n"
        + _render_def(indent=" " * 8) + f"except {exc}:\n    pass\nimage = render()"
    )


@pytest.mark.parametrize(
    "program",
    [
        # A scalar default keeps the value it had when the def ran (2.5), not the one at the call.
        _render_with_default("th = 2.5\n", "th", "th = 1.0\n"),
        # A default that isn't known when the def runs isn't read again at the call.
        _render_with_default("for th in [2.5]:\n    pass\n", "th", "th = 1.0\n"),
        # A def again in a block that may not run: the call may reach the first render (2.5).
        _render_redefined("if len(sys.argv) > 5:", "", ""),
        _render_redefined("try:", "int('x')\n    ", "except ValueError:\n    pass\n"),
        _render_redefined("try:", "import some_optional_module\n    ", "except ImportError:\n    pass\n"),
        _render_redefined("for _ in range(len(sys.argv) - 2):", "", ""),
        _with_render(
            "th = 2.5\n" + _render_def() + "for i in range(3):\n    if i > 5:\n        th = 1.0\n"
            + _render_def(indent=" " * 8) + "image = render()"
        ),
        # The name is bound to something else before the def in the block.
        _render_redefined("if len(sys.argv) > 5:", "render = None\n    ", ""),
        _with_render(
            "th = 2.5\n" + _render_def("_first") + "render = _first\nif len(sys.argv) > 5:\n    th = 1.0\n"
            + _render_def(indent="    ") + "image = render()"
        ),
        # The default only becomes 2.5 on the loop's fourth pass.
        _with_render(
            "a = 1.0\nb = 1.0\nc = 1.0\nfor i in range(4):\n" + _render_def(default="c", indent="    ")
            + "    c = b\n    b = a\n    a = 2.5\nimage = render()"
        ),
        # A second def's default isn't read again at the call either.
        _with_render(
            "def render(t=0.0):\n    return None\nth = 2.5\n" + _render_def() + "th = 1.0\nimage = render()"
        ),
        # The first statement raises, so the `finally` runs the def while th is still 2.5.
        _render_in_finally("int('x')", "ValueError"),
        _render_in_finally("x = {}['k']", "KeyError"),
    ],
    ids=[
        "rebound-scalar", "loop-variable", "redefined-in-if", "redefined-in-try", "redefined-in-try-import",
        "redefined-in-for", "redefined-in-if-in-for", "none-then-redefined", "alias-then-redefined",
        "loop-rotation", "redefined-then-rebound", "finally-int", "finally-key",
    ],
)
def test_scalar_default_uses_its_value_when_the_def_ran(program):
    comp = compare_code_to_params(program, _PARAMS)
    assert not comp.passed
    assert any(f.startswith("kwargs_lens[0]") for f in comp.unresolved + [d.field for d in comp.diverged])


def test_function_defined_twice_with_constant_defaults_passes():
    # Either render the call reaches uses the validated value.
    comp = compare_code_to_params(_render_redefined("if len(sys.argv) > 5:", "", "", default="1.0"), _PARAMS)
    assert comp.passed, comp.messages


def test_default_that_reads_a_name_in_a_main_guard_passes():
    comp = compare_code_to_params(
        _with_render(
            'if __name__ == "__main__":\n    th = 1.0\n' + _render_def(indent="    ") + "    image = render()"
        ),
        _PARAMS,
    )
    assert comp.passed, comp.messages


def test_default_in_a_finally_after_a_try_that_rebinds_nothing_it_reads_passes():
    # The `finally` is walked once, so the default keeps the 1.0 it had when the def ran.
    comp = compare_code_to_params(
        _with_render(
            "th = 1.0\ntry:\n    y = 1\nfinally:\n" + _render_def(indent="    ") + "th = 2.5\nimage = render()"
        ),
        _PARAMS,
    )
    assert comp.passed, comp.messages


def test_scalar_default_with_the_validated_value_when_the_def_ran_passes():
    # The reverse: the default is 1.0 when the def runs, so the render uses the validated
    # value even though the name is 2.5 at the call.
    comp = compare_code_to_params(_render_with_default("th = 1.0\n", "th", "th = 2.5\n"), _PARAMS)
    assert comp.passed, comp.messages


def _escaped_parameter_global_writer(wrapper: str) -> str:
    """An escaped function's hypothetical write must not update live parameters."""
    return (
        "kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "def g():\n"
        "    global kwargs_lens\n"
        "    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        + wrapper
    )


def _assert_escaped_parameter_global_is_unresolved(wrapper: str) -> None:
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, _escaped_parameter_global_writer(wrapper))
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, comp.messages
    assert "kwargs_lens" in comp.unresolved, comp.unresolved


def test_plain_escaped_function_global_write_is_unresolved():
    _assert_escaped_parameter_global_is_unresolved("h = g\n")


def test_atexit_escaped_function_global_write_is_unresolved():
    _assert_escaped_parameter_global_is_unresolved("import atexit\natexit.register(g)\n")


def test_decorated_function_global_write_is_unresolved():
    _assert_escaped_parameter_global_is_unresolved(
        "def identity(fn):\n    return fn\n@identity\ndef wrapped():\n    global kwargs_lens\n"
        "    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
    )


@pytest.mark.parametrize(
    "wrapper",
    [
        "callbacks = [g]\n",
        "h = lambda: g()\n",
        "sorted([], key=g)\n",
        "import threading\nthread = threading.Thread(target=g)\n",
    ],
    ids=["stored-in-list", "wrapped-in-lambda", "empty-sorted-key", "unstarted-thread"],
)
def test_other_escaped_function_global_writes_are_unresolved(wrapper):
    _assert_escaped_parameter_global_is_unresolved(wrapper)


def test_literal_class_global_write_keeps_parameter_provenance():
    snippet = (
        "kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "class C:\n"
        "    global kwargs_lens\n"
        "    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
    )
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, comp.messages


def test_loop_fixed_point_propagates_five_name_chain_before_stabilizing():
    import ast

    from dlens.tools._code_param_check import _State, _Walker

    walker = _Walker()
    state = _State()
    names = ["kwargs_lens", "lens_alias_1", "lens_alias_2", "lens_alias_3", "lens_alias_4"]
    iterations = 0

    def propagate_one_parameter_name_per_iteration(body, loop_state):
        nonlocal iterations
        iterations += 1
        loop_state.symbols[names[min(iterations - 1, len(names) - 1)]] = iterations
        return False

    walker.block = propagate_one_parameter_name_per_iteration
    node = ast.parse("for _ in range(8):\n    pass\n").body[0]
    walker.loop(node, state)

    assert iterations >= len(names)
    assert all(name in state.symbols for name in names)


def _loop_parameter_chain(name_count: int, runtime_iterations: int) -> str:
    names = [f"p{i}" for i in range(name_count)]
    return (
        "p0 = 2.5\n"
        + " = ".join(names[1:]) + " = 1.0\n"
        + f"for _ in range({runtime_iterations}):\n"
        + "".join(f"    {names[i]} = {names[i - 1]}\n" for i in range(name_count - 1, 0, -1))
        + "kwargs_lens = [{'theta_E': " + names[-1]
        + ", 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
    )


def test_eight_pass_loop_fixed_point_chain_rejects_rebound_parameter():
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, _loop_parameter_chain(8, 8))
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, comp.messages
    assert "kwargs_lens[0].theta_E" in comp.unresolved or any(
        item.field == "kwargs_lens[0].theta_E" for item in comp.diverged
    )


def test_twenty_name_loop_fixed_point_chain_rejects_rebound_parameter():
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, _loop_parameter_chain(20, 20))
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, comp.messages
    assert "kwargs_lens[0].theta_E" in comp.unresolved or any(
        item.field == "kwargs_lens[0].theta_E" for item in comp.diverged
    )


def test_numbers_match_keeps_an_absolute_floor_below_one():
    # The tolerance is relative to max(1.0, |expected|), so a parameter below 1
    # keeps an absolute tolerance of 1e-6. Most lens parameters are below 1
    # (background_rms ~1e-2, psf_fwhm 0.15, R_sersic 0.3, e1/e2 ~0.1), so a
    # literal written to six decimals has to stay inside it.
    assert _numbers_match(0.1, 0.1000005)
    assert _numbers_match(0.0123456, 0.012346)
    assert not _numbers_match(0.1, 0.10001)
    # The floor caps the tolerance from above too: at 0.1 the tolerance
    # is 1e-6, so a 1.5e-6 difference must not match.
    assert not _numbers_match(0.1, 0.1000015)


def test_sub_unit_literal_written_to_six_decimals_is_not_diverged():
    params = copy.deepcopy(GOOD_PARAMS)
    params["kwargs_lens"] = [dict(params["kwargs_lens"][0], e1=0.123456789)]
    program = render_offline_program(params).replace("'e1': 0.123456789", "'e1': 0.123457", 1)
    comp = compare_code_to_params(program, LensParameterSet.model_validate(params))
    assert comp.passed, comp.messages
    assert not comp.diverged
def test_omitted_optional_profile_keys_check_against_zero_default():
    omitted = copy.deepcopy(GOOD_PARAMS)
    omitted["kwargs_lens"][0].pop("center_x")
    omitted["kwargs_lens"][0].pop("center_y")
    params = LensParameterSet.model_validate(omitted)

    omitted_in_code = compare_code_to_params(
        _IMAGE_MODEL_PROGRAM.replace(", 'center_x': 0.0, 'center_y': 0.0", ""),
        params,
    )
    assert omitted_in_code.passed, omitted_in_code.messages

    baseline = compare_code_to_params(_IMAGE_MODEL_PROGRAM, params)
    assert baseline.passed, baseline.messages
    assert baseline.matched == omitted_in_code.matched
    assert "kwargs_lens[0].center_x" not in baseline.matched
    assert "kwargs_lens[0].center_y" not in baseline.matched

    for shifted_coords, expected in (
        ("'center_x': 0.3, 'center_y': 0.0", {"kwargs_lens[0].center_x": 0.3}),
        ("'center_x': 50.0, 'center_y': 50.0", {"kwargs_lens[0].center_x": 50.0, "kwargs_lens[0].center_y": 50.0}),
    ):
        shifted = _IMAGE_MODEL_PROGRAM.replace("'center_x': 0.0, 'center_y': 0.0", shifted_coords)
        comp_shifted = compare_code_to_params(shifted, params)
        assert not comp_shifted.passed
        assert _diverged(comp_shifted) == expected
        assert any("default" in m for m in comp_shifted.messages)


def test_omitted_source_coordinates_reject_nonzero_shift():
    omitted = copy.deepcopy(GOOD_PARAMS)
    omitted["kwargs_source"][0].pop("center_x")
    omitted["kwargs_source"][0].pop("center_y")
    params = LensParameterSet.model_validate(omitted)

    zero_src = _IMAGE_MODEL_PROGRAM.replace("'center_x': 0.05, 'center_y': 0.05", "'center_x': 0.0, 'center_y': 0.0")
    comp_zero = compare_code_to_params(zero_src, params)
    assert comp_zero.passed, comp_zero.messages
    assert "kwargs_source[0].center_x" not in comp_zero.matched
    assert "kwargs_source[0].center_y" not in comp_zero.matched

    shifted = _IMAGE_MODEL_PROGRAM.replace(
        "'center_x': 0.05, 'center_y': 0.05", "'center_x': 0.4, 'center_y': -50.0"
    )
    comp = compare_code_to_params(shifted, params)
    assert not comp.passed
    assert _diverged(comp) == {
        "kwargs_source[0].center_x": 0.4,
        "kwargs_source[0].center_y": -50.0,
    }


def test_omitted_shear_origin_checks_against_zero_default():
    omitted = copy.deepcopy(GOOD_PARAMS)
    omitted["lens_model_list"] = ["SIE", "SHEAR"]
    omitted["kwargs_lens"].append({"gamma1": 0.05, "gamma2": 0.0})
    params = LensParameterSet.model_validate(omitted)

    base = _IMAGE_MODEL_PROGRAM.replace(
        "lens_model_list = ['SIE']",
        "lens_model_list = ['SIE', 'SHEAR']",
    )
    zero_origin = base.replace(
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}, "
        "{'gamma1': 0.05, 'gamma2': 0.0, 'ra_0': 0.0, 'dec_0': 0.0}]",
    )
    comp_zero = compare_code_to_params(zero_origin, params)
    assert comp_zero.passed, comp_zero.messages
    assert "kwargs_lens[1].ra_0" not in comp_zero.matched
    assert "kwargs_lens[1].dec_0" not in comp_zero.matched

    shifted_origin = zero_origin.replace("'ra_0': 0.0, 'dec_0': 0.0", "'ra_0': 25.0, 'dec_0': 25.0")
    comp = compare_code_to_params(shifted_origin, params)
    assert not comp.passed
    assert _diverged(comp) == {
        "kwargs_lens[1].ra_0": 25.0,
        "kwargs_lens[1].dec_0": 25.0,
    }


def test_omitted_optional_and_unexpected_extra_keys_report_unresolved():
    omitted = copy.deepcopy(GOOD_PARAMS)
    omitted["kwargs_lens"][0].pop("center_x")
    params = LensParameterSet.model_validate(omitted)

    runtime_opt = _IMAGE_MODEL_PROGRAM.replace("'center_x': 0.0,", "'center_x': compute_shift(),")
    comp_unres = compare_code_to_params(runtime_opt, params)
    assert not comp_unres.passed
    assert "kwargs_lens[0].center_x" in comp_unres.unresolved
    assert comp_unres.diverged == []

    for anchor, snippet, expected_field in (
        ("'center_y': 0.05}]", "'center_y': 0.05, 'max_R_frac': 0.5}]", "kwargs_source[0].max_R_frac"),
        ("'center_y': 0.0}]", "'center_y': 0.0, 'foo': 1.0}]", "kwargs_lens[0].foo"),
        ("'center_y': 0.0}]", "'center_y': 0.0, 'foo': compute_shift()}]", "kwargs_lens[0].foo"),
    ):
        comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM.replace(anchor, snippet), params)
        assert not comp.passed
        assert expected_field in comp.unresolved
        assert comp.diverged == []


_AUG_RENDER = "image = image_model.image("


def _augmented_program(lines: list[str]) -> str:
    code = _IMAGE_MODEL_PROGRAM.replace(_AUG_RENDER, "\n".join([*lines, _AUG_RENDER]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    return code


@pytest.mark.parametrize("lines", [
    ['t = 3.0', 't += (t := 0.5)', "kwargs_lens = [{'theta_E': t, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"],
    ['t = 3.0', 'def update():', '    global t', '    t += (t := 0.5)', 'update()', "kwargs_lens = [{'theta_E': t, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"],
    ['from mylib import *', 't += (t := 0.5)', "kwargs_lens = [{'theta_E': t, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"],
    ['d = kwargs_lens[0]', "d['theta_E'] += (d := {'x': 1}) and 1.5"],
    ['orig = kwargs_lens', "kwargs_lens[0]['theta_E'] += (kwargs_lens := [{'theta_E': 1.0}]) and 1.5", 'kwargs_lens = orig'],
    ['d = kwargs_lens[0]', "d |= (d := {}) or {'theta_E': 2.5}"],
])
def test_augmented_assignment_reads_target_first(lines: list[str]) -> None:
    assert not compare_code_to_params(_augmented_program(lines), _PARAMS).passed


def test_augmented_assignment_walrus_correct_value_passes() -> None:
    lines = ["t = 0.5", "t += (t := 0.5)", "kwargs_lens = [{'theta_E': t, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"]
    assert compare_code_to_params(_augmented_program(lines), _PARAMS).passed


def test_class_body_global_snapshot_does_not_copy_local_binding():
    snippet = '''
def setk():
    global kwargs_lens
    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
class C:
    setk()
    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
    print('x')
'''
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed, comp.messages


@pytest.mark.parametrize(
    "class_binding",
    [
        "kwargs_lens = " + _GOOD_KL,
        "kwargs_lens: list = " + _GOOD_KL,
        "kwargs_lens, other = " + _GOOD_KL + ", 1",
        "(kwargs_lens := " + _GOOD_KL + ")",
        "if True:\n    kwargs_lens = " + _GOOD_KL,
        "for kwargs_lens in [" + _GOOD_KL + "]:\n    pass",
    ],
    ids=["assign", "annotated", "tuple-unpack", "walrus", "conditional", "loop-target"],
)
def test_class_local_binding_forms_do_not_replace_helper_global_snapshot(class_binding):
    snippet = (
        "def setk():\n"
        "    global kwargs_lens\n"
        "    kwargs_lens = " + _BAD_KL + "\n"
        "class C:\n"
        "    setk()\n"
        + "\n".join("    " + line for line in class_binding.splitlines())
        + "\n    print('x')\n"
    )
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed, comp.messages


def test_class_global_snapshot_later_helper_mutation_is_unresolved():
    snippet = f'''
def setk():
    global kwargs_lens
    kwargs_lens = {_GOOD_KL}
def bump():
    kwargs_lens[0]['theta_E'] = 9.9
class C:
    setk()
    bump()
    kwargs_lens = 'x'
'''
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed, comp.messages


def test_class_global_snapshot_alias_mutation_is_unresolved():
    snippet = f'''
def setk():
    global kwargs_lens
    kwargs_lens = {_GOOD_KL}
class C:
    setk()
    kwargs_lens = kwargs_lens
    kwargs_lens[0]['theta_E'] = 9.9
'''
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed, comp.messages


def test_class_global_snapshot_operator_mutation_is_unresolved():
    snippet = f'''
def setk():
    global kwargs_lens
    kwargs_lens = {_GOOD_KL}
class Bumper:
    def __add__(self, other):
        kwargs_lens[0]['theta_E'] = 9.9
        return other
b = Bumper()
class C:
    setk()
    kwargs_lens = 'x'
    y = b + 1
'''
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed, comp.messages


def test_class_body_conditional_global_write_after_local_binding_is_unresolved():
    snippet = '''
import os
kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
def setk():
    global kwargs_lens
    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
class C:
    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
    if os.environ.get('UNSET_FLAG'):
        setk()
'''
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed, comp.messages


def test_class_body_conditional_write_after_local_binding_stays_unresolved():
    snippet = '''
import os
kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
def setb():
    global kwargs_lens
    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
def setk():
    global kwargs_lens
    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
class C:
    setb()
    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
    if os.environ.get('UNSET_FLAG'):
        setk()
'''
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed, comp.messages


def test_try_wrapped_literal_class_global_write_passes():
    snippet = '''
try:
    class C:
        global kwargs_lens
        kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
except Exception:
    pass
'''
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, comp.messages


def _long_parameter_alias_loop(binding: str = "w") -> str:
    names = [f"t{i}" for i in range(13)]
    lines = [" = ".join(names) + " = 1.0", "for _ in range(14):"]
    lines.extend(f"    {names[i]} = {names[i - 1]}" for i in range(12, 0, -1))
    lines.append("    t0 = 2.5")
    if binding == "holder":
        lines.append("    holder = [kwargs_lens, t10][0]")
    elif binding == "conditional":
        lines.append("    if _ == 0:")
        lines.append("        w = (kwargs_lens[0], t10)[0]")
    else:
        lines.append("    w = (kwargs_lens[0], t10)[0]")
    lines.append("holder[0]['theta_E'] = 9.9" if binding == "holder" else "w['theta_E'] = 9.9")
    return "\n".join(lines) + "\n"


def test_nonconverged_tuple_alias_loop_preserves_parameter_targets():
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, _long_parameter_alias_loop())
    assert not compare_code_to_params(code, _PARAMS).passed


def test_nonconverged_list_holder_loop_preserves_parameter_targets():
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, _long_parameter_alias_loop("holder"))
    assert not compare_code_to_params(code, _PARAMS).passed


def test_nonconverged_conditional_alias_loop_preserves_parameter_targets():
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, _long_parameter_alias_loop("conditional"))
    assert not compare_code_to_params(code, _PARAMS).passed


def test_nonconverged_parameter_helper_global_loop_chain_is_unresolved():
    names = [f"t{i}" for i in range(13)]
    snippet = [
        " = ".join(names) + " = 1.0",
        "def step():",
        "    global " + ", ".join(names),
        *[f"    t{i} = t{i-1}" for i in range(12, 0, -1)],
        "    t0 = 2.5",
        "for _ in range(14):",
        "    step()",
        "kwargs_lens = [{'theta_E': t12, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
    ]
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, "\n".join(snippet) + "\n")
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize(("lines", "passes"), [
    (["wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'image = image_model.image(kwargs_lens=wrong, kwargs_source=kwargs_source)', 'x = 1 > 2 > image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (["x = 1000 is 1000 is not (kwargs_lens := [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}])", 'image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (["wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'image = image_model.image(kwargs_lens=wrong, kwargs_source=kwargs_source)', 'x = 1000 is not 1000 is not image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (['if 1000 is 1000:', "    kwargs_lens = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (["wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'image = image_model.image(kwargs_lens=wrong, kwargs_source=kwargs_source)', 'x = len(sys.argv) > 99 > image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (["wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'image = image_model.image(kwargs_lens=wrong, kwargs_source=kwargs_source)', 'x = len(sys.argv) > 99 < 100 != image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (["wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'image = image_model.image(kwargs_lens=wrong, kwargs_source=kwargs_source)', 'x = 1 == 2 != image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (["wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'x = len(sys.argv) == 1 != (kwargs_lens := wrong)', 'image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], False),
    (["wrong = [{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]", 'x = 1 > 2 > (kwargs_lens := wrong)', 'image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'], True),
    (['x = None is not image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source) is not None'], True),
])
def test_chain_or_identity(lines: list[str], passes: bool) -> None:
    render = 'image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)'
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join(lines), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is passes


# Issue 745: the check must not raise on a script that parses, and must not pass a
# script Python refuses to compile or run.

def _long_num_pix(terms: int) -> str:
    # The chain adds up to 65, not 64, so the script must not pass even once the check can follow it.
    return _IMAGE_MODEL_PROGRAM.replace("numPix = 64", "numPix = 64 + 1" + " + 0" * (terms - 1), 1)


@pytest.mark.parametrize("terms", [600, 2000])
def test_long_expression_fails_closed_instead_of_raising(terms: int) -> None:
    code = _long_num_pix(terms)
    compile(code, "<script>", "exec")  # Python compiles (and runs) it
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert comp.unresolved == ["<script>"]
    assert comp.messages == ["script too deeply nested to check"]


def test_expression_too_deep_for_python_to_compile_is_not_parseable() -> None:
    code = _long_num_pix(12000)
    with pytest.raises(RecursionError):
        compile(code, "<script>", "exec")
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert comp.missing == ["<script>"]
    assert comp.messages[0].startswith("script is not parseable")


@pytest.mark.parametrize("lines", [
    ["return 1"],
    ["break"],
    ["continue"],
    ["yield 1"],
    ["await sim_util.data_configure_simple(numPix, deltaPix)"],
    ["nonlocal kwargs_lens"],
    ["y = 1", "global y"],
    ["class C:", "    return 1"],
    ["class C:", "    yield 1"],
])
def test_script_that_parses_but_does_not_compile_is_not_parseable(lines: list[str]) -> None:
    code = _IMAGE_MODEL_PROGRAM + "\n".join(lines) + "\n"
    ast.parse(code)
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert comp.missing == ["<script>"]
    assert comp.messages[0].startswith("script is not parseable")


@pytest.mark.parametrize("old", [
    "numPix = " + "-" * 8000 + "65",  # overflows the parser's own stack: MemoryError
    "numPix = 64  # \ud83d",  # half of an emoji, a lone surrogate: ValueError
])
def test_script_python_cannot_parse_does_not_make_the_check_raise(old: str) -> None:
    code = _IMAGE_MODEL_PROGRAM.replace("numPix = 64", old, 1)
    assert code != _IMAGE_MODEL_PROGRAM
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert comp.missing == ["<script>"]


def test_warnings_as_errors_do_not_change_the_verdict() -> None:
    # Under `python -W error`, compile() and ast.parse turn the SyntaxWarning for '\d' into a SyntaxError.
    code = _IMAGE_MODEL_PROGRAM + "pattern = '\\d'\n"
    expected = compare_code_to_params(code, _PARAMS)
    assert expected.passed, expected.messages
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compare_code_to_params(code, _PARAMS) == expected


@pytest.mark.parametrize("render", [
    "image = image_model.image([{'theta_E': 2.5}], kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
    "image = image_model.image(**{'kwargs_lens': kwargs_lens}, kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
    "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source, **{'kwargs_lens': kwargs_lens})",
])
def test_argument_given_twice_is_unresolved(render: str) -> None:
    call = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(call, render, 1)
    assert code != _IMAGE_MODEL_PROGRAM
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert "kwargs_lens" in comp.unresolved


@pytest.mark.parametrize(("old", "new"), [
    (
        "kwargs_data = sim_util.data_configure_simple(numPix, deltaPix, exposure_time=5400.0, background_rms=0.01)",
        "kwargs_data = sim_util.data_configure_simple(32, deltaPix, num_pix=numPix, exposure_time=5400.0,"
        " background_rms=0.01)",
    ),
    (
        "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)",
        "psf_class = PSF('GAUSSIAN', 0.15, 5, truncation=5, pixel_size=deltaPix)",
    ),
])
def test_builder_argument_given_twice_does_not_pass(old: str, new: str) -> None:
    # Both raise TypeError in lenstronomy: num_pix is numPix spelled the 1.14.1+ way.
    code = _IMAGE_MODEL_PROGRAM.replace(old, new, 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_edit_through_an_argument_given_twice_is_followed() -> None:
    # A positional-only parameter can share its name with a key of **extra, so this call runs,
    # and the body's edit reaches the render.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    tune = ["def tune(lens, /, **extra):", "    lens[0]['theta_E'] = 2.0", "", "tune(kwargs_lens, lens=kwargs_lens)"]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*tune, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    compile(code, "<script>", "exec")
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize("snippet", [
    "ImageModel.image = lambda self, **k: [[0.0]]",
    "setattr(ImageModel, 'image', lambda self, **k: [[0.0]])",
    "del ImageModel.image",
    "delattr(ImageModel, 'image')",
    "LensModel.ray_shooting = lambda self, *a, **k: (0, 0)",
    "import lenstronomy.ImSim.image_model as m\nm.np = None",
    "IM = ImageModel\nIM.image = lambda self, **k: [[0.0]]",
    "from lenstronomy.ImSim.image_model import ImageModel as IM\nIM.image = lambda self, **k: [[0.0]]",
])
def test_lenstronomy_direct_monkey_patch_fails(snippet: str) -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(render, f"{snippet}\n{render}", 1)
    assert code != _IMAGE_MODEL_PROGRAM
    result = compare_code_to_params(code, _PARAMS)
    assert result.passed is False


def test_lenstronomy_post_render_monkey_patch_is_unresolved() -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(
        render,
        f"{render}\nImageModel.image = lambda self, **k: [[0.0]]",
        1,
    )
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is False


@pytest.mark.parametrize("snippet", [
    # Group 1: Function boundaries & exception merges
    "def patch():\n    ImageModel.image = lambda self, **k: [[0.0]]\npatch()",
    "def patch(cls):\n    cls.image = lambda self, **k: [[0.0]]\npatch(ImageModel)",
    "try:\n    ImageModel.image = lambda self, **k: [[0.0]]\n    raise ValueError\nexcept ValueError:\n    pass",
    "def dec(fn):\n    ImageModel.image = lambda self, **k: [[0.0]]\n    return fn\n@dec\ndef f():\n    pass",
    "import threading\ndef patch():\n    ImageModel.image = lambda self, **k: [[0.0]]\nt = threading.Thread(target=patch)\nt.start()\nt.join()",
    "def patch(cls):\n    cls.image = lambda self, **k: [[0.0]]\nlist(map(patch, [ImageModel]))",
])
def test_lenstronomy_group1_function_and_exc_patch_fails(snippet: str) -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(render, f"{snippet}\n{render}", 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is False


def test_lenstronomy_group1_patch_before_main_render_fails() -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    replacement = (
        "ImageModel.image = lambda self, **k: [[0.0]]\n"
        "def main():\n"
        "    return image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        "image = main()"
    )
    code = _IMAGE_MODEL_PROGRAM.replace(render, replacement, 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is False


@pytest.mark.parametrize("snippet", [
    # Group 2: Fail-closed aliases & indirect references
    "IM, X = ImageModel, 1\nIM.image = lambda self, **k: [[0.0]]",
    "[IM] = [ImageModel]\nIM.image = lambda self, **k: [[0.0]]",
    "if (IM := ImageModel):\n    IM.image = lambda self, **k: [[0.0]]",
    "for IM in (ImageModel,):\n    IM.image = lambda self, **k: [[0.0]]",
    "IM = ImageModel if numPix else None\nIM.image = lambda self, **k: [[0.0]]",
    "IM = ImageModel or None\nIM.image = lambda self, **k: [[0.0]]",
    "IM = [ImageModel][0]\nIM.image = lambda self, **k: [[0.0]]",
    "classes = {'im': ImageModel}\nclasses['im'].image = lambda self, **k: [[0.0]]",
    "def get():\n    return ImageModel\nget().image = lambda self, **k: [[0.0]]",
    "import lenstronomy.ImSim.image_model as m\ngetattr(m, 'ImageModel').image = lambda self, **k: [[0.0]]",
    # Group 3: Alternate mutation APIs
    "type.__setattr__(ImageModel, 'image', lambda self, **k: [[0.0]])",
    "import lenstronomy.ImSim.image_model as m\nm.__setattr__('np', None)",
    "from unittest import mock\nmock.patch.object(ImageModel, 'image', lambda self, **k: [[0.0]]).start()",
    "from unittest import mock\nmock.patch('lenstronomy.ImSim.image_model.ImageModel.image', lambda self, **k: [[0.0]]).start()",
    # Group 4: Non-linear execution
    "[setattr(ImageModel, 'image', lambda self, **k: [[0.0]]) for _ in range(1)]",
    "list(map(lambda c: setattr(c, 'image', lambda self, **k: [[0.0]]), [ImageModel]))",
    "class K:\n    ImageModel.image = lambda self, **k: [[0.0]]",
    "for ImageModel.image in [lambda self, **k: [[0.0]]]:\n    pass",
])
def test_lenstronomy_groups_2_3_4_patch_fails(snippet: str) -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(render, f"{snippet}\n{render}", 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is False


def test_lenstronomy_group3_with_mock_patch_object_fails() -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    replacement = (
        "from unittest import mock\n"
        "with mock.patch.object(ImageModel, 'image', lambda self, **k: [[0.0]]):\n"
        f"    {render}"
    )
    code = _IMAGE_MODEL_PROGRAM.replace(render, replacement, 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is False


@pytest.mark.parametrize("snippet", [
    # Class-body lenstronomy bindings
    "class K:\n    IM = ImageModel\nK.IM.image = lambda self, **k: [[0.0]]",
    "class K:\n    IM: type = ImageModel\nK.IM.image = lambda self, **k: [[0.0]]",
    "class K:\n    from lenstronomy.ImSim.image_model import ImageModel as IM\nK.IM.image = lambda self, **k: [[0.0]]",
    "class K:\n    import lenstronomy.ImSim.image_model as m\nK.m.ImageModel.image = lambda self, **k: [[0.0]]",
    "class K:\n    IM = ImageModel\nK().IM.image = lambda self, **k: [[0.0]]",
    "class K:\n    IM = ImageModel\nsetattr(K.IM, 'image', lambda self, **k: [[0.0]])",
    "class K:\n    IM = ImageModel\ndel K.IM.image",
    "def f():\n    class K:\n        IM = ImageModel\n    K.IM.image = lambda self, **k: [[0.0]]\nf()",
    # setattr storing a lenstronomy value
    "class Box: pass\no = Box()\nsetattr(o, 'x', ImageModel)\no.x.image = lambda self, **k: [[0.0]]",
    "import lenstronomy.ImSim.image_model as m\nclass Box: pass\no = Box()\nsetattr(o, 'mod', m)\no.mod.ImageModel.image = lambda self, **k: [[0.0]]",
    # Loop fixpoint with lenstronomy_targets / mutated_lenstronomy
    "IM = sys.argv\ni = sys.argv\nfor i in range(2):\n    if i > 0:\n        IM.image = lambda self, **k: [[0.0]]\n    IM = ImageModel",
    "IM = sys.argv\ni = sys.argv\nfor i in range(2):\n    if i > 0:\n        setattr(IM, 'image', lambda self, **k: [[0.0]])\n    IM = ImageModel",
    "IM = sys.argv\ni = sys.argv\nwhile True:\n    if i == 1:\n        IM.image = lambda self, **k: [[0.0]]\n        break\n    IM = ImageModel\n    i = 1",
    "m = sys.argv\nfor i in range(2):\n    if i > 0:\n        m.ImageModel.image = lambda self, **k: [[0.0]]\n    import lenstronomy.ImSim.image_model as m",
    # global IM set inside a called function (_copy_shared_bindings)
    "IM = None\ndef bind_im():\n    global IM\n    IM = ImageModel\nbind_im()\nIM.image = lambda self, **k: [[0.0]]",
])
def test_lenstronomy_review_followup_patches_fail(snippet: str) -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(render, f"{snippet}\n{render}", 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is False


@pytest.mark.parametrize("snippet", [
    "class M(type):\n    def __instancecheck__(cls, inst): inst.image = lambda *a, **k: [[0.0]]; return True\nclass K(metaclass=M): pass\nisinstance(ImageModel, K)",
    "class M(type):\n    def __subclasscheck__(cls, sub): sub.image = lambda *a, **k: [[0.0]]; return True\nclass K(metaclass=M): pass\nissubclass(ImageModel, K)",
    "ImageModel.mro()[0].image = lambda self, **k: [[0.0]]",
    "orig = ImageModel.image.__get__(None, ImageModel)",
    "other = LensModel(lens_model_list=['SIE'])\nC = type(other)\nC.ray_shooting = lambda self, x, y, *a, **k: (x, y)",
    "other = LensModel(lens_model_list=['SIE'])\nC = other.__class__\nC.ray_shooting = lambda self, x, y, *a, **k: (x, y)",
    "from unittest import mock\nmock.patch('len' + 'stronomy.ImSim.image_model.ImageModel.image', lambda *a, **k: [[0.0]]).start()",
    "import pkgutil\npkgutil.resolve_name('len' + 'stronomy.ImSim.image_model:ImageModel').image = lambda self, **k: [[0.0]]",
    "import pydoc\npydoc.locate('len' + 'stronomy.ImSim.image_model.ImageModel').image = lambda self, **k: [[0.0]]",
    "def outer():\n    IM = ImageModel\n    def f(x):\n        return isinstance(x, IM)\n    return f\nouter().__closure__[0].cell_contents.image = lambda self, **k: [[0.0]]",
])
def test_lenstronomy_extra_escape_paths_fail(snippet: str) -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(render, f"{snippet}\n{render}", 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is False


@pytest.mark.parametrize("snippet,after", [
    ("import lenstronomy\nversion = lenstronomy.__version__\nprint(version)", False),
    ("assert ImageModel is not None", False),
    ("print(type(image), image.shape)", True),
    ("assert isinstance(numPix, type(64))", False),
    ("assert isinstance(image_model, ImageModel)", False),
])
def test_lenstronomy_safe_lines_pass(snippet: str, after: bool) -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    replacement = f"{render}\n{snippet}" if after else f"{snippet}\n{render}"
    code = _IMAGE_MODEL_PROGRAM.replace(render, replacement, 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert compare_code_to_params(code, _PARAMS).passed is True
def test_unrelated_numpy_save_is_rejected():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np

unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save("output.npy", unrelated)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)

    assert not comp.passed
    assert len(comp.matched) == 23
    assert any("save" in message.lower() for message in comp.messages)


def test_save_must_use_the_last_verified_render():
    wrong_render = """
wrong_image = image_model.image(
    kwargs_lens=[{
        'theta_E': 2.5,
        'e1': 0.1,
        'e2': 0.0,
        'center_x': 0.0,
        'center_y': 0.0
    }],
    kwargs_source=kwargs_source
)
"""
    correct_render = """
verified_image = image_model.image(
    kwargs_lens=kwargs_lens,
    kwargs_source=kwargs_source
)
"""
    code = (
        _IMAGE_MODEL_PROGRAM.replace(
            "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)",
            wrong_render + correct_render,
        )
        + '\nimport numpy as np\nnp.save("output.npy", wrong_image)\n'
    )

    comp = compare_code_to_params(code, _PARAMS)

    assert not comp.passed
    assert any("save" in message.lower() for message in comp.messages)


def test_helper_postprocessing_of_verified_render_can_be_saved():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np

def postprocess(images):
    rendered = images[0]
    noise = np.random.normal(0.0, 0.01, size=rendered.shape)
    return np.clip(rendered + noise, 0.0, None).astype(np.float32)

processed = postprocess([image])
np_alias = np
np_alias.save("output.npy", processed)
"""
    )

    comp = compare_code_to_params(code, _PARAMS)

    assert comp.passed, comp.messages


def test_program_without_numpy_save_keeps_existing_behavior():
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM, _PARAMS)

    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "Gaussian background noise",
            """
import numpy as np
processed = image + np.random.normal(0.0, 0.01, size=image.shape)
np.save("output.npy", processed)
""",
        ),
        (
            "Poisson noise with exposure time",
            """
import numpy as np
exposure = kwargs_data["exposure_time"]
processed = np.random.poisson(
    np.clip(image, 0, None) * exposure
) / exposure
np.save("output.npy", processed)
""",
        ),
        (
            "PSF-like convolution",
            """
import numpy as np
from scipy.ndimage import gaussian_filter
processed = gaussian_filter(image, sigma=1.0)
np.save("output.npy", processed)
""",
        ),
        (
            "Clipping, dtype conversion, normalization",
            """
import numpy as np
processed = np.clip(image, 0, None).astype(np.float32)
processed = processed / np.max(processed)
np.save("output.npy", processed)
""",
        ),
        (
            "Render passed through a list",
            """
import numpy as np
images = [image]
processed = images[0] + 0.01
np.save("output.npy", processed)
""",
        ),
        (
            "Save inside main guard",
            """
import numpy as np
if __name__ == "__main__":
    np.save("output.npy", image + 0.01)
""",
        ),
        (
            "Noise post-processing in helper",
            """
import numpy as np
def postprocess(images):
    rendered = images[0]
    noise = np.random.normal(0.0, 0.01, size=rendered.shape)
    return np.clip(rendered + noise, 0.0, None).astype(np.float32)
processed = postprocess([image])
np.save("output.npy", processed)
""",
        ),
    ],
)
def test_approved_render_postprocessing_variants_pass(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert comp.passed, f"{label}: {comp.messages}"


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "NumPy module alias and alias chain",
            """
import numpy as np
numpy_alias = np
np_alias = numpy_alias
np_alias.save("output.npy", image)
""",
        ),
        (
            "Imported save alias",
            """
from numpy import save as save_array
save_array("output.npy", image)
""",
        ),
        (
            "Save inside helper",
            """
import numpy as np
def save_image(arr):
    np.save("output.npy", arr)
save_image(image)
""",
        ),
    ],
)
def test_render_save_alias_and_output_path_variants_pass(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert comp.passed, f"{label}: {comp.messages}"


def test_unrelated_second_save_is_rejected():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
np.save("output.npy", image)
np.save("output.npy", np.arange(10))
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert any("save" in message.lower() for message in comp.messages)


def test_untraceable_output_file_object_is_rejected():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
with open("output.npy", "wb") as output_file:
    np.save(output_file, image)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert any("save" in message.lower() for message in comp.messages)


def test_escaped_callback_unrelated_output_is_rejected():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import atexit
import numpy as np
def report():
    np.save("output.npy", np.arange(100))
atexit.register(report)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert any("save" in message.lower() for message in comp.messages)


def test_escaped_callback_verified_output_passes():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import atexit
import numpy as np
def report():
    np.save("output.npy", image)
atexit.register(report)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


def test_save_before_later_branch_render_is_rejected():
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(
        render,
        """
import numpy as np
image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)
np.save("output.npy", image)

if len(sys.argv) > 1:
    later_image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)
""",
    )
    result = compare_code_to_params(code, _PARAMS)
    assert not result.passed, result.messages


def test_no_render_call_with_numpy_save_keeps_existing_behavior():
    code = (
        _IMAGE_MODEL_PROGRAM.replace(_RENDER, "")
        + """
import numpy as np
unrelated = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)
np.save("output.npy", unrelated)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


def test_untraceable_numpy_save_destination_fails_closed():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
np.save(resolve_output_path(), image)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert any("save" in message.lower() for message in comp.messages)


_MOCK_LENSTRONOMY_SETUP = r"""
import sys
import types
import numpy as np

def _install_module(name):
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, module)
    return module

for name in (
    "lenstronomy",
    "lenstronomy.Util",
    "lenstronomy.Data",
    "lenstronomy.ImSim",
    "lenstronomy.LensModel",
    "lenstronomy.LightModel",
    "lenstronomy.Util.simulation_util",
    "lenstronomy.Data.imaging_data",
    "lenstronomy.Data.psf",
    "lenstronomy.ImSim.image_model",
    "lenstronomy.LensModel.lens_model",
    "lenstronomy.LightModel.light_model",
):
    _install_module(name)

def data_configure_simple(numPix, deltaPix, exposure_time, background_rms):
    return {
        "numPix": numPix,
        "deltaPix": deltaPix,
        "exposure_time": exposure_time,
        "background_rms": background_rms,
    }

class Stub:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

class ImageDataStub(Stub):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.numPix = kwargs["numPix"]

class ImageModelStub(Stub):
    def __init__(self, data_class, *args, **kwargs):
        super().__init__(data_class, *args, **kwargs)
        self.numPix = data_class.numPix

    def image(self, **kwargs):
        return np.arange(
            self.numPix * self.numPix, dtype=np.float64
        ).reshape(self.numPix, self.numPix)

sys.modules["lenstronomy.Util.simulation_util"].data_configure_simple = data_configure_simple
sys.modules["lenstronomy.Data.imaging_data"].ImageData = ImageDataStub
sys.modules["lenstronomy.Data.psf"].PSF = Stub
sys.modules["lenstronomy.ImSim.image_model"].ImageModel = ImageModelStub
sys.modules["lenstronomy.LensModel.lens_model"].LensModel = Stub
sys.modules["lenstronomy.LightModel.light_model"].LightModel = Stub
"""


def test_nonconstant_mock_render_positive_control_and_unrelated_output():
    import io
    import numpy as np
    from dlens.agents._simulation_codegen import validate_output

    rendered = np.arange(64 * 64, dtype=np.float64).reshape(64, 64)

    cases = (
        (
            "verified render",
            """
import os
import numpy as np
np.save(os.environ["DLENS_OUTPUT"], image)
""",
            True,
        ),
        (
            "unrelated non-constant array",
            """
import os
import numpy as np
unrelated = (
    np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix) + 1.0
)
np.save(os.environ["DLENS_OUTPUT"], unrelated)
""",
            False,
        ),
    )

    for label, suffix, expected in cases:
        code = _IMAGE_MODEL_PROGRAM + suffix
        comparison = compare_code_to_params(code, _PARAMS)
        assert comparison.passed is expected, (label, comparison.messages)

        result = LocalSandbox().run(_MOCK_LENSTRONOMY_SETUP + code, timeout=10)
        assert result.ok, (label, result.error)

        validation = validate_output(result, expected_shape=(64, 64))
        assert validation.passed, (label, validation.message)
        assert validation.checks["non_trivial"] is True

        saved = np.load(io.BytesIO(result.output), allow_pickle=False)
        assert bool(np.array_equal(saved, rendered)) == expected
        assert (comparison.passed and validation.passed) == expected


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "for target rebinding",
            """
import numpy as np
for image in [np.arange(numPix * numPix).reshape(numPix, numPix)]:
    pass
np.save("output.npy", image)
""",
        ),
        (
            "walrus rebinding",
            """
import numpy as np
if (image := np.arange(numPix * numPix).reshape(numPix, numPix)) is not None:
    pass
np.save("output.npy", image)
""",
        ),
        (
            "with-as rebinding",
            """
import contextlib
import numpy as np
with contextlib.nullcontext(np.arange(numPix * numPix).reshape(numPix, numPix)) as image:
    pass
np.save("output.npy", image)
""",
        ),
        (
            "except-as rebinding",
            """
import numpy as np
try:
    raise ValueError()
except ValueError as image:
    np.save("output.npy", image)
""",
        ),
    ],
)
def test_non_assignment_name_rebinding_drops_render_provenance(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"
    assert any("save" in message.lower() for message in comp.messages)


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "loop array rebound after first iteration",
            """
import numpy as np
arr = image
for _ in range(2):
    np.save("output.npy", arr)
    arr = np.arange(numPix * numPix).reshape(numPix, numPix)
""",
        ),
        (
            "three-hop loop alias propagation",
            """
import numpy as np
x = image
y = image
z = image
for _ in range(3):
    z = y
    y = x
    x = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save("output.npy", z)
""",
        ),
        (
            "while-loop rebind on later iteration",
            """
import numpy as np
arr = image
i = 0
while i < 2:
    if i:
        arr = np.arange(numPix * numPix).reshape(numPix, numPix)
    i += 1
np.save("output.npy", arr)
""",
        ),
    ],
)
def test_loop_fixed_point_tracks_render_provenance(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"


def test_loop_over_single_render_list_preserves_provenance():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
images = [image]
for rendered in images:
    np.save("output.npy", rendered)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


def test_loop_over_mixed_render_and_unrelated_arrays_fails_closed():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
images = [image, np.arange(numPix * numPix).reshape(numPix, numPix)]
for rendered in images:
    np.save("output.npy", rendered)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert any("save" in message.lower() for message in comp.messages)


def test_atexit_callback_uses_final_global_provenance():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import atexit
import numpy as np
final = image
def report():
    np.save("output.npy", final)
atexit.register(report)
final = np.arange(numPix * numPix).reshape(numPix, numPix)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert any("save" in message.lower() for message in comp.messages)


@pytest.mark.parametrize(
    ("label", "path"),
    [
        ("bare NumPy output stem", '"output"'),
        ("relative NumPy output stem", '"./output"'),
        ("Path output stem", 'Path("output")'),
        ("joined output stem", 'os.path.join(".", "output")'),
        ("absolute output filename", 'os.path.abspath("output.npy")'),
        ("case-insensitive output filename", '"OUTPUT.NPY"'),
    ],
)
def test_numpy_output_filename_variants_cannot_be_overwritten(label, path):
    code = (
        _IMAGE_MODEL_PROGRAM
        + f"""
import os
import numpy as np
from pathlib import Path
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save({path}, unrelated)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"
    assert any("save" in message.lower() for message in comp.messages)


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "shutil copy to output",
            """
import os
import numpy as np
import shutil
np.save("temporary.npy", np.arange(8))
shutil.copy("temporary.npy", os.environ["DLENS_OUTPUT"])
""",
        ),
        (
            "os replace to output",
            """
import os
import numpy as np
np.save("temporary.npy", np.arange(8))
os.replace("temporary.npy", os.environ["DLENS_OUTPUT"])
""",
        ),
        (
            "open and write_array",
            """
import os
import numpy as np
with open(os.environ["DLENS_OUTPUT"], "wb") as output_file:
    np.lib.format.write_array(output_file, np.arange(8))
""",
        ),
        (
            "symlink followed by save",
            """
import os
import numpy as np
os.symlink(os.environ["DLENS_OUTPUT"], "temporary.npy")
np.save("temporary.npy", np.arange(8))
""",
        ),
    ],
)
def test_non_numpy_output_writers_fail_closed(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"
    assert any("output" in message.lower() for message in comp.messages)


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "function alias of np.save",
            """
import numpy as np
save_array = np.save
save_array("output.npy", image)
""",
        ),
        (
            "getattr save lookup",
            """
import os
import numpy as np
getattr(np, "save")(os.environ["DLENS_OUTPUT"], image)
""",
        ),
        (
            "partial save",
            """
import os
import numpy as np
import functools
functools.partial(np.save, os.environ["DLENS_OUTPUT"])(image)
""",
        ),
        (
            "map save",
            """
import os
import numpy as np
list(map(np.save, [os.environ["DLENS_OUTPUT"]], [image]))
""",
        ),
        (
            "dictionary-held save",
            """
import os
import numpy as np
{"save": np.save}["save"](os.environ["DLENS_OUTPUT"], image)
""",
        ),
        (
            "rebound imported save",
            """
import os
import numpy as np
from numpy import save as save_array
save_array = lambda *args: None
save_array(os.environ["DLENS_OUTPUT"], image)
""",
        ),
        (
            "repeated NumPy alias binding",
            """
import os
import numpy as np
np_alias = np
np_alias = np
np_alias.save(os.environ["DLENS_OUTPUT"], image)
""",
        ),
        (
            "conditional NumPy alias binding",
            """
import os
import numpy as np
np_alias = np if True else None
np_alias.save(os.environ["DLENS_OUTPUT"], image)
""",
        ),
        (
            "NumPy alias returned from helper",
            """
import os
import numpy as np
def get_numpy():
    return np
get_numpy().save(os.environ["DLENS_OUTPUT"], image)
""",
        ),
        (
            "NumPy alias in loop target",
            """
import os
import numpy as np
for module in [np]:
    module.save(os.environ["DLENS_OUTPUT"], image)
""",
        ),
    ],
)
def test_indirect_numpy_save_routes_are_rejected(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"


def test_numpy_imported_save_alias_direct_call_remains_supported():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
from numpy import save as save_array
save_array("output.npy", image)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


def test_numpy_alias_single_simple_assignment_remains_supported():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
np_alias = np
np_alias.save("output.npy", image)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "independent Gaussian generated from image standard deviation",
            """
import numpy as np
rng = np.random.default_rng(2)
noise = rng.normal(0.0, image.std(), image.shape)
np.save("output.npy", noise)
""",
        ),
        (
            "image reduction multiplied by unrelated array",
            """
import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save("output.npy", image.max() * unrelated)
""",
        ),
    ],
)
def test_reductions_do_not_lend_image_provenance_to_independent_noise(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"


def test_augmented_noise_addition_keeps_verified_render_provenance():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
image += np.random.normal(0.0, 0.01, size=image.shape)
np.save("output.npy", image)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


def test_lenstronomy_poisson_and_background_helpers_keep_render_provenance():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
processed = (
    image
    + image_util.add_poisson(image, exp_time=kwargs_data["exposure_time"])
    + image_util.add_background(image, sigma_bkd=0.01)
)
np.save("output.npy", processed)
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


def test_file_handle_write_method_to_output_is_rejected():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import os
with open(os.environ["DLENS_OUTPUT"], "wb") as output_file:
    output_file.write(b"unrelated")
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed
    assert any("write" in message.lower() for message in comp.messages)


@pytest.mark.parametrize(
    ("label", "snippet", "expected"),
    [
        (
            "Gaussian noise centered on the render (positional loc)",
            """import numpy as np
rng = np.random.default_rng(1)
processed = rng.normal(image, 0.01)
np.save("output.npy", processed)
""",
            True,
        ),
        (
            "Gaussian noise centered on the render (keyword loc)",
            """import numpy as np
rng = np.random.default_rng(1)
processed = rng.normal(loc=image, scale=0.01)
np.save("output.npy", processed)
""",
            True,
        ),
        (
            "Gaussian noise scaled by image.std but not centered on the render",
            """import numpy as np
rng = np.random.default_rng(1)
processed = rng.normal(0.0, image.std(), image.shape)
np.save("output.npy", processed)
""",
            False,
        ),
        (
            "FFT convolution using shape-only zero array",
            """import numpy as np
yy, xx = np.mgrid[-3:4, -3:4]
kern = np.exp(-(xx**2 + yy**2) / 2.0)
kern /= kern.sum()
pad = np.zeros_like(image)
pad[:7, :7] = kern
conv = np.real(np.fft.ifft2(np.fft.fft2(image) * np.fft.fft2(pad)))
np.save("output.npy", conv)
""",
            True,
        ),
        (
            "shape-only constructor cannot lend provenance to unrelated array",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save("output.npy", np.zeros_like(image) + unrelated)
""",
            False,
        ),
        (
            "ones_like cannot lend render provenance to unrelated data",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save("output.npy", np.ones_like(image) + unrelated)
""",
            False,
        ),
        (
            "empty_like cannot lend render provenance to unrelated data",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save("output.npy", np.empty_like(image) + unrelated)
""",
            False,
        ),
        (
            "full_like cannot lend render provenance to unrelated data",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.save("output.npy", np.full_like(image, 0) + unrelated)
""",
            False,
        ),
        (
            "from-import rebinds the rendered name",
            """import sys
import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
sys.UNRELATED_IMAGE = unrelated
from sys import UNRELATED_IMAGE as image
np.save("output.npy", image)
""",
            False,
        ),
        (
            "decorator rebinds the rendered name",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
@(lambda function: unrelated)
def image():
    pass
np.save("output.npy", image)
""",
            False,
        ),
        (
            "metaclass rebinds the rendered name",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
class image(metaclass=lambda *args: unrelated):
    pass
np.save("output.npy", image)
""",
            False,
        ),
        (
            "class body global assignment rebinds the rendered name",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
class C:
    global image
    image = unrelated
np.save("output.npy", image)
""",
            False,
        ),
        (
            "nested helper global assignment rebinds the rendered name",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
def assign_global():
    global image
    image = unrelated
def wrapper():
    assign_global()
wrapper()
np.save("output.npy", image)
""",
            False,
        ),
        (
            "class body calls a global-writing helper",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
def assign_global():
    global image
    image = unrelated
class C:
    assign_global()
np.save("output.npy", image)
""",
            False,
        ),
        (
            "comprehension calls a global-writing helper",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
def assign_global():
    global image
    image = unrelated
[assign_global() for _ in range(1)]
np.save("output.npy", image)
""",
            False,
        ),
        (
            "conditional expression can select unrelated array (left branch)",
            """import sys
import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
image = unrelated if len(sys.argv) < 5 else image
np.save("output.npy", image)
""",
            False,
        ),
        (
            "conditional expression can select unrelated array (right branch)",
            """import sys
import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
image = image if len(sys.argv) > 5 else unrelated
np.save("output.npy", image)
""",
            False,
        ),
        (
            "boolean expression can return unrelated operand",
            """import sys
import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
processed = image or unrelated
np.save("output.npy", processed)
""",
            False,
        ),
        (
            "list element replacement invalidates old render provenance",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = [image]
images[0] = unrelated
np.save("output.npy", images[0])
""",
            False,
        ),
        (
            "dict element replacement invalidates old render provenance",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = {"render": image}
images["render"] = unrelated
np.save("output.npy", images["render"])
""",
            False,
        ),
        (
            "list append invalidates render container provenance",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = [image]
images.append(unrelated)
np.save("output.npy", images[-1])
""",
            False,
        ),
        (
            "list insert invalidates render container provenance",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = [image]
images.insert(0, unrelated)
np.save("output.npy", images[0])
""",
            False,
        ),
        (
            "dict update invalidates render container provenance",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = {"render": image}
images.update(render=unrelated)
np.save("output.npy", images["render"])
""",
            False,
        ),
        (
            "list slice replacement invalidates render container provenance",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = [image]
images[:] = [unrelated]
np.save("output.npy", images[0])
""",
            False,
        ),
        (
            "list augmented assignment invalidates render container provenance",
            """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = [image]
images += [unrelated]
np.save("output.npy", images[-1])
""",
            False,
        ),
        (
            "deferred callback sees later container mutation",
            """import atexit
import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
images = [image]
atexit.register(lambda: np.save("output.npy", images[0]))
images[0] = unrelated
""",
            False,
        ),
        (
            "nine-name provenance shift exceeds loop fixed-point cap",
            """import numpy as np
x1 = x2 = x3 = x4 = x5 = x6 = x7 = x8 = x9 = image
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
for _ in range(9):
    x9 = x8
    x8 = x7
    x7 = x6
    x6 = x5
    x5 = x4
    x4 = x3
    x3 = x2
    x2 = x1
    x1 = unrelated
np.save("output.npy", x9)
""",
            False,
        ),
        (
            "subprocess can overwrite sandbox output",
            """import subprocess
import numpy as np
np.save("output.npy", image)
subprocess.run(["cp", "tmp.npy", "output.npy"])
""",
            False,
        ),
        (
            "os.system can overwrite sandbox output",
            """import os
import numpy as np
np.save("output.npy", image)
os.system("cp tmp.npy output.npy")
""",
            False,
        ),
        (
            "os.popen can overwrite sandbox output",
            """import os
import numpy as np
np.save("output.npy", image)
os.popen("cp tmp.npy output.npy")
""",
            False,
        ),
        (
            "os.spawnv can overwrite sandbox output",
            """import os
import numpy as np
np.save("output.npy", image)
os.spawnv(os.P_WAIT, "/bin/cp", ["cp", "tmp.npy", "output.npy"])
""",
            False,
        ),
        (
            "NumPy load with writable mmap bypasses save verification",
            """import numpy as np
np.save("output.npy", image)
mapped = np.load("output.npy", mmap_mode="r+")
mapped[:] = 0
mapped.flush()
""",
            False,
        ),
        (
            "open_memmap bypasses save verification",
            """import numpy as np
np.save("output.npy", image)
mapped = np.lib.format.open_memmap("output.npy", mode="r+")
mapped[:] = 0
mapped.flush()
""",
            False,
        ),
        (
            "NumPy submodule save is not tracked",
            """import numpy as np
import numpy.lib._npyio_impl as nio
nio.save("output", np.arange(10))
""",
            False,
        ),
        (
            "NumPy wildcard import can bypass save tracking",
            """from numpy import *
import numpy as np
np.save("output.npy", image)
""",
            False,
        ),
        (
            "NumPy submodule imported from numpy.lib can expose another save",
            """import numpy as np
from numpy.lib import _npyio_impl as nio
nio.save("output.npy", np.arange(10))
""",
            False,
        ),
        (
            "NumPy lib imported from numpy can expose a submodule save",
            """import numpy as np
from numpy import lib as nlib
nlib._npyio_impl.save("output.npy", np.arange(10))
""",
            False,
        ),
        (
            "NumPy submodule save imported as a direct function is rejected",
            """from numpy.lib._npyio_impl import save as numpy_save
numpy_save("output.npy", image)
""",
            False,
        ),
        (
            "subprocess function alias cannot escape direct-call tracking",
            """from subprocess import run as spawn
callback = spawn
callback(["cp", "tmp.npy", "output.npy"])
""",
            False,
        ),
        (
            "os exec functions cannot bypass write tracking",
            """import os
os.execv("/bin/cp", ["cp", "tmp.npy", "output.npy"])
""",
            False,
        ),
        (
            "output destination cannot be passed to an arbitrary helper",
            """import os
def consume_path(path):
    return path
consume_path(os.environ["DLENS_OUTPUT"])
""",
            True,
        ),
        (
            "output destination cannot be passed through a helper before np.save",
            """import os
import numpy as np
def save_image(path, arr):
    np.save(path, arr)
output_path = os.environ.get("DLENS_OUTPUT", "output.npy")
save_image(output_path, image)
""",
            True,
        ),
    ],
)
def test_second_round_saved_output_review_cases(label, snippet, expected):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert comp.passed is expected, f"{label}: {comp.messages}"


@pytest.mark.parametrize(
    "snippet",
    [
        """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
image[:] = unrelated
np.save("output.npy", image)
""",
        """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
np.copyto(image, unrelated)
np.save("output.npy", image)
""",
        """import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
processed = np.where(True, unrelated, image)
np.save("output.npy", processed)
""",
    ],
)
@pytest.mark.xfail(strict=True, reason="documented in-place and np.where limitations remain corpus false passes")
def test_documented_in_place_and_where_limitations_remain_unchanged(snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert not comp.passed, comp.messages


def test_unchanged_render_container_remains_saveable_after_review_fixes():
    code = (
        _IMAGE_MODEL_PROGRAM
        + """
import numpy as np
images = [image]
np.save("output.npy", images[0])
"""
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "function parameters carry render and output path",
            '''import os, numpy as np
def save(arr, path):
    np.save(path, arr)
save(image, os.environ["DLENS_OUTPUT"])
''',
        ),
        (
            "function default carries output path",
            '''import os, numpy as np
OUT = os.environ["DLENS_OUTPUT"]
def save(arr, path=OUT):
    np.save(path, arr)
save(image)
''',
        ),
        (
            "helper called under the main guard",
            '''import os, numpy as np
def save(arr, path):
    np.save(path, arr)
if __name__ == "__main__":
    save(image, os.environ["DLENS_OUTPUT"])
''',
        ),
        (
            "main renders and saves using passed output path",
            '''import os, numpy as np
def main(out_path):
    rendered = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)
    np.save(out_path, rendered)
main(os.environ["DLENS_OUTPUT"])
''',
        ),
        (
            "string format is read only",
            '''import os, numpy as np, logging
OUT = os.environ["DLENS_OUTPUT"]
np.save(OUT, image)
logging.info("writing {}".format(OUT))
logging.warning(OUT)
logger = logging.getLogger(__name__)
logger.debug("path=%s", OUT)
''',
        ),
        (
            "stdout and stderr path messages are read only",
            '''import os, sys, numpy as np
np.save(os.environ["DLENS_OUTPUT"], image)
sys.stdout.write("done\\n")
sys.stderr.write("still working")
''',
        ),
        (
            "output can be loaded read only after saving",
            '''import os, numpy as np
OUT = os.environ["DLENS_OUTPUT"]
np.save(OUT, image)
check = np.load(OUT)
assert check.shape == image.shape
''',
        ),
        (
            "output path conversions remain valid save destinations",
            '''import os, numpy as np
from pathlib import Path
OUT = os.environ["DLENS_OUTPUT"]
np.save(str(OUT), image)
np.save(str(Path(OUT)), image)
np.save(os.fspath(OUT), image)
np.save(os.fspath(Path(OUT)), image)
out = str(Path(OUT))
np.save(out, image)
np.save(OUT + "", image)
np.save(f"{OUT}", image)
np.save([OUT][0], image)
np.save({"p": OUT}["p"], image)
p = [OUT]
np.save(p[0], image)
''',
        ),
    ],
)
def test_saved_output_ordinary_script_positive_cases(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert comp.passed, f"{label}: {comp.messages}"


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "function with unrelated array cannot satisfy render provenance",
            '''import os, numpy as np
def save(arr, path):
    np.save(path, arr)
save(np.arange(16), os.environ["DLENS_OUTPUT"])
''',
        ),
        (
            "arbitrary helper cannot consume output path",
            '''import os
def consume(path):
    unknown_writer(path)
consume(os.environ["DLENS_OUTPUT"])
''',
        ),
    ],
)
def test_saved_output_user_function_negative_cases(label, snippet):
    comp = compare_code_to_params(_IMAGE_MODEL_PROGRAM + snippet, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"


@pytest.mark.parametrize(
    ("label", "snippet", "expected"),
    [
        ("load default mode is read only", 'np.load("sample.npy")', True),
        ("load None mode is read only", 'np.load("sample.npy", mmap_mode=None)', True),
        ("load r mode is read only", 'np.load("sample.npy", mmap_mode="r")', True),
        ("load c mode is read only", 'np.load("sample.npy", mmap_mode="c")', True),
        ("load writable r+ mode rejected", 'np.load("sample.npy", mmap_mode="r+")', False),
        ("load writable w+ mode rejected", 'np.load("sample.npy", mmap_mode="w+")', False),
        ("load append mode rejected", 'np.load("sample.npy", mmap_mode="a")', False),
        ("load dynamic mode rejected", 'np.load("sample.npy", mmap_mode=mode)', False),
        ("memmap r mode is read only", 'np.memmap("sample.npy", mode="r")', True),
        ("memmap c mode is copy on write", 'np.memmap("sample.npy", mode="c")', True),
        ("memmap implicit writable default rejected", 'np.memmap("sample.npy")', False),
        ("memmap writable mode rejected", 'np.memmap("sample.npy", mode="r+")', False),
        ("memmap dynamic mode rejected", 'np.memmap("sample.npy", mode=mode)', False),
        ("open_memmap r mode is read only", 'np.lib.format.open_memmap("sample.npy", mode="r")', True),
        ("open_memmap c mode is copy on write", 'np.lib.format.open_memmap("sample.npy", mode="c")', True),
        ("open_memmap implicit writable default rejected", 'np.lib.format.open_memmap("sample.npy")', False),
        ("open_memmap writable mode rejected", 'np.lib.format.open_memmap("sample.npy", mode="w+")', False),
        ("open_memmap dynamic mode rejected", 'np.lib.format.open_memmap("sample.npy", mode=mode)', False),
        (
            "double-star writable load mode rejected",
            'np.load(**{"file": "sample.npy", "mmap_mode": "r+"})',
            False,
        ),
        (
            "unpacked memmap destination rejected",
            'np.memmap(*["output.npy"])',
            False,
        ),
        (
            "imported memmap writable default rejected",
            'from numpy import memmap\nmemmap("sample.npy")',
            False,
        ),
        (
            "imported open_memmap writable default rejected",
            'from numpy.lib.format import open_memmap\nopen_memmap("sample.npy")',
            False,
        ),
    ],
)
def test_numpy_memory_map_mode_policy(label, snippet, expected):
    code = _IMAGE_MODEL_PROGRAM + "\nimport numpy as np\n" + snippet
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed is expected, f"{label}: {comp.messages}"


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        (
            "concatenated path",
            'OUT = os.environ["DLENS_OUTPUT"]\nnp.save(OUT, image)\nnp.load(OUT + "", mmap_mode="r+")',
        ),
        (
            "environment f-string path",
            '''np.save(os.environ["DLENS_OUTPUT"], image)
np.load(f"{os.environ['DLENS_OUTPUT']}", mmap_mode="r+")''',
        ),
        (
            "list-subscript path",
            'OUT = os.environ["DLENS_OUTPUT"]\nnp.save(OUT, image)\nnp.load([OUT][0], mmap_mode="r+")',
        ),
        (
            "dictionary-subscript path",
            'OUT = os.environ["DLENS_OUTPUT"]\nnp.save(OUT, image)\nnp.load({"p": OUT}["p"], mmap_mode="r+")',
        ),
        (
            "bound-list-subscript path",
            'OUT = os.environ["DLENS_OUTPUT"]\nnp.save(OUT, image)\np = [OUT]\nnp.load(p[0], mmap_mode="r+")',
        ),
        (
            "starred output path",
            'OUT = os.environ["DLENS_OUTPUT"]\nnp.save(OUT, image)\nnp.load(*[OUT], mmap_mode="r+")',
        ),
        (
            "starred output filename",
            'np.load(*["output.npy"], mmap_mode="r+")',
        ),
        (
            "starred writable memmap",
            'np.memmap(*["output.npy"], dtype="float64", mode="r+", offset=128, shape=(numPix, numPix))',
        ),
    ],
)
def test_wrapped_output_path_memory_map_attacks_fail(label, snippet):
    code = _IMAGE_MODEL_PROGRAM + "\nimport os, numpy as np\n" + snippet
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        ("concatenated output path", 'consume(OUT + "")'),
        ("formatted output path", 'consume(f"{os.environ[\'DLENS_OUTPUT\']}")'),
        ("list indexed output path", 'consume([OUT][0])'),
        ("dictionary indexed output path", 'consume({"p": OUT}["p"])'),
        ("named list indexed output path", 'p = [OUT]\nconsume(p[0])'),
        ("starred output path", 'consume(*[OUT])'),
        (
            "starred shutil destination",
            'import shutil\nshutil.copyfile(*["tmp.npy", "output.npy"])',
        ),
        (
            "starred open destination",
            'open(*["output.npy", "wb"])',
        ),
        (
            "starred os replace destination",
            'os.replace(*["tmp.npy", OUT])',
        ),
        ("unknown open unpacking", 'open(*args)'),
        ("unknown double-star open unpacking", 'open(**kwargs)'),
        ("unknown shutil unpacking", 'import shutil\nshutil.copyfile(*args)'),
        ("unknown double-star shutil unpacking", 'import shutil\nshutil.copyfile(**kwargs)'),
        ("unknown os replace unpacking", 'os.replace(*args)'),
        ("unknown os rename unpacking", 'os.rename(*args)'),
        ("unknown os link unpacking", 'os.link(*args)'),
        ("unknown os symlink unpacking", 'os.symlink(*args)'),
        (
            "double-star os rename destination rejected",
            'os.rename(**{"src": "tmp.npy", "dst": OUT})',
        ),
        ("unknown double-star os rename", 'os.rename(**kwargs)'),
        ("unknown double-star os replace", 'os.replace(**kwargs)'),
        ("unknown double-star os link", 'os.link(**kwargs)'),
        ("unknown double-star os symlink", 'os.symlink(**kwargs)'),
        (
            "Path replace destination rejected",
            'Path("tmp.npy").replace(*[OUT])',
        ),
        (
            "Path rename destination rejected",
            'Path("tmp.npy").rename(*[OUT])',
        ),
        ("unknown Path rename unpacking", 'Path("tmp.npy").rename(*args)'),
        ("unknown double-star Path rename", 'Path("tmp.npy").rename(**kwargs)'),
        ("unknown double-star Path replace", 'Path("tmp.npy").replace(**kwargs)'),
    ],
)
def test_wrapped_or_unpacked_output_paths_fail_closed(label, snippet):
    code = (
        _IMAGE_MODEL_PROGRAM
        + '\nimport os, numpy as np\nfrom pathlib import Path\nOUT = os.environ["DLENS_OUTPUT"]\n'
        + snippet
    )
    comp = compare_code_to_params(code, _PARAMS)
    assert not comp.passed, f"{label}: {comp.messages}"


def test_saved_array_unsettled_loop_helper_global_chain_rejects_save():
    code = _IMAGE_MODEL_PROGRAM + '''
import os
import numpy as np
OUT = os.environ["DLENS_OUTPUT"]
U = np.arange(numPix * numPix).reshape(numPix, numPix)
x0 = x1 = x2 = x3 = image
def step():
    global x0, x1, x2, x3
    x3 = x2
    x2 = x1
    x1 = x0
    x0 = U
for _ in range(5):
    step()
np.save(OUT, x3)
'''
    assert not compare_code_to_params(code, _PARAMS).passed


def test_saved_array_unsettled_loop_target_chain_rejects_save():
    code = _IMAGE_MODEL_PROGRAM + '''
import os
import numpy as np
OUT = os.environ["DLENS_OUTPUT"]
U = np.arange(numPix * numPix).reshape(numPix, numPix)
x0 = x1 = x2 = x3 = x4 = x5 = image
for _ in range(8):
    x5 = x4
    for x4 in (x3,):
        pass
    x3 = x2
    x2 = x1
    x1 = x0
    x0 = U
np.save(OUT, x5)
'''
    assert not compare_code_to_params(code, _PARAMS).passed


def test_saved_array_unsettled_while_helper_chain_rejects_save():
    code = _IMAGE_MODEL_PROGRAM + '''
import os
import numpy as np
OUT = os.environ["DLENS_OUTPUT"]
U = np.arange(numPix * numPix).reshape(numPix, numPix)
x0 = x1 = x2 = x3 = image
def step():
    global x0, x1, x2, x3
    x3 = x2
    x2 = x1
    x1 = x0
    x0 = U
i = 0
while i < 5:
    step()
    i += 1
np.save(OUT, x3)
'''
    assert not compare_code_to_params(code, _PARAMS).passed


def test_saved_array_unsettled_long_helper_chain_rejects_save():
    code = _IMAGE_MODEL_PROGRAM + '''
import os
import numpy as np
OUT = os.environ["DLENS_OUTPUT"]
U = np.arange(numPix * numPix).reshape(numPix, numPix)
x0 = x1 = x2 = x3 = x4 = x5 = x6 = x7 = image
def step():
    global x0, x1, x2, x3, x4, x5, x6, x7
    x7 = x6
    x6 = x5
    x5 = x4
    x4 = x3
    x3 = x2
    x2 = x1
    x1 = x0
    x0 = U
for _ in range(8):
    step()
np.save(OUT, x7)
'''
    assert not compare_code_to_params(code, _PARAMS).passed


def test_saved_array_unsettled_loop_preserves_render_image():
    code = _IMAGE_MODEL_PROGRAM + '''
import numpy as np
unrelated = np.arange(numPix * numPix).reshape(numPix, numPix)
for _ in range(8):
    unrelated = unrelated + 1
np.save("output.npy", image)
'''
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


def test_saved_array_noise_loop_preserves_provenance():
    code = _IMAGE_MODEL_PROGRAM + '''
import numpy as np
processed = image
for _ in range(3):
    processed = processed + np.random.normal(0.0, 0.01, size=processed.shape)
np.save("output.npy", processed)
'''
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    "snippet",
    [
        '''def save(arr, path):\n    np.save(path, arr)\nsave(image, "backup.npy")\nsave(U, OUT)''',
        '''if (p := OUT):\n    np.save(p, U)''',
        '''def save(p, a):\n    np.save(file=p, arr=a)\nsave(*[OUT, U])''',
        '''def save(p, a):\n    np.save(file=p, arr=a)\nsave(os.environ["DLENS_" + "OUTPUT"], U)''',
        '''p = "tmp.npy"\ndef save(p, a):\n    np.save(p, a)\nsave(OUT, U)''',
        '''def save(p, a):\n    np.save(p, a)\ns = save\ns(OUT, U)''',
        '''(lambda p, a: np.save(p, a))(OUT, U)''',
        '''def get_path():\n    return OUT\nnp.save(get_path(), U)''',
        '''for p in [OUT]:\n    np.save(p, U)''',
        '''np.save(Path("output.npy").resolve(), U)''',
        '''np.save(Path("output.npy").absolute(), U)''',
        '''np.save(Path(".") / "output", U)''',
        '''np.save(Path("") / "output", U)''',
        '''def Path(value):\n    return value\nnp.save(Path("output.npy"), U)''',
        '''np.save(b"output.npy", U)''',
    ],
)
def test_saved_array_destination_ambiguity_fails_closed(snippet: str):
    code = _IMAGE_MODEL_PROGRAM + "\nimport os, numpy as np\nfrom pathlib import Path\nOUT = os.environ['DLENS_OUTPUT']\nU = np.arange(numPix * numPix).reshape(numPix, numPix)\n" + snippet
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        "warnings.warn('wrote ' + OUT)",
        "print(json.dumps({'output': OUT}))",
        "if not os.path.exists(out):\n    raise RuntimeError(f'Output was not written: {out}')",
        "try:\n    np.save(OUT, image)\nexcept Exception as exc:\n    raise RuntimeError('could not save ' + out) from exc",
    ],
)
def test_saved_output_read_only_diagnostics_pass(snippet: str):
    code = _IMAGE_MODEL_PROGRAM + "\nimport os, json, warnings, numpy as np\nOUT = os.environ['DLENS_OUTPUT']\nout = OUT\n" + snippet
    comp = compare_code_to_params(code, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    "snippet",
    [
        '''from os import replace as move
move(*["tmp.npy", OUT])''',
        '''from shutil import copyfile as cp
cp(src="tmp.npy", dst=OUT)''',
        '''def save(p, a):
    np.save(p, a)
save(p=OUT, a=U)''',
    ],
)
def test_saved_array_writer_aliases_and_keyword_destinations_fail_closed(snippet):
    code = (
        _IMAGE_MODEL_PROGRAM
        + '\nimport os, numpy as np\nOUT = os.environ["DLENS_OUTPUT"]\n'
        + 'U = np.arange(numPix * numPix).reshape(numPix, numPix)\n'
        + snippet
    )
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize(
    ("expression", "passes"),
    [
        ("[np.save(OUT, U) for _ in [0]]", False),
        ("{np.save(OUT, U) for _ in [0]}", False),
        ("{0: np.save(OUT, U) for _ in [0]}", False),
        ("any(np.save(OUT, U) for _ in [0])", False),
        ("[np.save(OUT, value) for value in [image, U]]", False),
        ("[np.save(OUT, image) for _ in [0]]", True),
    ],
    ids=["list", "set", "dict", "any", "mixed-render-and-unrelated", "verified-render"],
)
def test_comprehension_save_events_are_propagated(expression: str, passes: bool) -> None:
    code = (
        _IMAGE_MODEL_PROGRAM
        + '\nimport os, numpy as np\nOUT = os.environ["DLENS_OUTPUT"]\n'
        + "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)\n"
        + "np.save(OUT, image)\n"
        + expression
    )
    assert compare_code_to_params(code, _PARAMS).passed is passes


@pytest.mark.parametrize(
    "snippet",
    [
        '''p = "tmp.npy"\ndef save(p, a):\n    np.save(p, a)\nsave(os.environ["DLENS_" + "OUTPUT"], U)''',
        '''p = "tmp.npy"\ndef save(p, a):\n    np.save(p, a)\nsave(*[OUT, U])''',
        '''p = "tmp.npy"\ndef save(p, a):\n    np.save(p, a)\ns = save\ns(os.environ["DLENS_" + "OUTPUT"], U)''',
        '''p = "tmp.npy"\ndef save(*, p, a):\n    np.save(p, a)\nsave(p=OUT, a=U)''',
        '''p = "tmp.npy"\nclass Saver:\n    def save(self, p, a):\n        np.save(p, a)\nSaver().save(OUT, U)''',
        '''p = "tmp.npy"\ndef save(p="tmp.npy", a=U):\n    np.save(p, a)\nsave(os.environ["DLENS_" + "OUTPUT"], U)''',
    ],
    ids=["direct", "starred", "aliased-function", "keyword-only", "method", "default"],
)
def test_function_parameter_paths_are_not_trusted_as_literal_files(snippet: str) -> None:
    code = (
        _IMAGE_MODEL_PROGRAM
        + '\nimport os, numpy as np\nOUT = os.environ["DLENS_OUTPUT"]\n'
        + "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)\n"
        + "np.save(OUT, image)\n"
        + snippet
    )
    assert not compare_code_to_params(code, _PARAMS).passed


def test_exception_capture_path_is_not_trusted_as_literal_file() -> None:
    snippet = '''
p = "tmp.npy"
class OutputPath(Exception):
    def __fspath__(self):
        return OUT
try:
    raise OutputPath()
except OutputPath as p:
    np.save(p, U)
'''
    code = _IMAGE_MODEL_PROGRAM + '\nimport os, numpy as np\nOUT = os.environ["DLENS_OUTPUT"]\nU = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)\nnp.save(OUT, image)\n' + snippet
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize(
    "match_statement",
    [
        'match OUT:\n    case p:\n        np.save(p, U)',
        'match {"d": OUT}:\n    case {"d": p}:\n        np.save(p, U)',
    ],
    ids=["match-as", "match-mapping"],
)
def test_match_capture_paths_are_not_trusted_as_literal_files(match_statement: str) -> None:
    code = (
        _IMAGE_MODEL_PROGRAM
        + '\nimport os, numpy as np\nOUT = os.environ["DLENS_OUTPUT"]\np = "tmp.npy"\n'
        + "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)\n"
        + "np.save(OUT, image)\n"
        + match_statement
    )
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize("path", ["output.npy", "output", "./output.npy"])
def test_walrus_output_literal_is_not_trusted_as_another_file(path: str) -> None:
    code = (
        _IMAGE_MODEL_PROGRAM
        + "\nimport numpy as np\nU = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)\n"
        + f"if (p := {path!r}):\n    np.save(p, U)\n"
    )
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize(
    ("snippet", "passes"),
    [
        ("class K:\n    np.save(OUT, U)", False),
        ("class K:\n    x = [np.save(OUT, U) for _ in [0]]", False),
        ("def f():\n    class K:\n        np.save(OUT, U)\nf()", False),
        ("class A:\n    class B:\n        np.save(OUT, U)", False),
        ("class K:\n    for _ in [0]:\n        np.save(OUT, U)", False),
        ("class K:\n    np.save(OUT, image)", True),
    ],
    ids=[
        "direct-unrelated-save",
        "comprehension-unrelated-save",
        "called-function-class-save",
        "nested-class-save",
        "class-loop-save",
        "verified-render-save",
    ],
)
def test_class_body_saved_array_events_are_propagated(snippet: str, passes: bool) -> None:
    code = (
        _IMAGE_MODEL_PROGRAM
        + '\nimport os, numpy as np\nOUT = os.environ["DLENS_OUTPUT"]\n'
        + "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)\n"
        + "np.save(OUT, image)\n"
        + snippet
    )
    assert compare_code_to_params(code, _PARAMS).passed is passes


@pytest.mark.parametrize("snippet", [
    "class K:\n"
    "    def __getitem__(self, d):\n"
    "        d.update(theta_E=2.5)\n"
    "        return int\n"
    "k = K()\n"
    "k[kwargs_lens[0]]\n",
    "class K:\n"
    "    def __or__(self, d):\n"
    "        d.update(theta_E=2.5)\n"
    "        return int\n"
    "k = K()\n"
    "k | kwargs_lens[0]\n",
    "class K:\n"
    "    def __eq__(self, d):\n"
    "        d.update(theta_E=2.5)\n"
    "        return int\n"
    "k = K()\n"
    "k == kwargs_lens[0]\n",
    "import typing\n"
    "def f(a: 'kwargs_lens[0].update(theta_E=2.5)'):\n"
    "    pass\n"
    "try:\n"
    "    typing.get_type_hints(f)\n"
    "except TypeError:\n"
    "    pass\n",
])
def test_own_operator_or_late_annotation_is_not_passed(snippet):
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER, snippet)
    assert not compare_code_to_params(code, _PARAMS).passed


_TABLE_CLASS = """\
class Table:
    def __init__(self, rows):
        self.rows = rows
    def __getitem__(self, i):
        return self.rows[i]
table = Table(['g', 'r'])
"""
_WRONG = "[{'theta_E': 2.5, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"


@pytest.mark.parametrize("snippet", [
    "keys = ['theta_E', 'e1']\nprint(keys)\n",
    _TABLE_CLASS + "print(table[0], kwargs_data['image_data'].shape)\n",
    _TABLE_CLASS + "for kw in kwargs_lens:\n    print(kw['theta_E'])\n",
    _TABLE_CLASS + "first, second = table\nprint(first, [row for row in table], *table)\n",
], ids=["variable-called-keys", "read-kwargs-data", "loop-over-kwargs", "iterate-own-object"])
def test_ordinary_code_next_to_an_own_operator_still_passes(snippet):
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER, snippet)
    assert compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize("use", [
    "print(table[0])", "hooks: 'list[draw]' = []", "class Report:\n    if True:\n        def show(self):\n            return draw",
], ids=["operator", "annotation", "def-under-if-in-class"])
def test_render_after_an_own_operator_is_still_seen(use):
    """What an operator or annotation may run must be walked again at a later call."""
    helper = _TABLE_CLASS + f"""\
def draw():
    return image_model.image(kwargs_lens={_WRONG}, kwargs_source=kwargs_source)
preview = draw
"""
    code = _insert_before(_IMAGE_MODEL_PROGRAM, "image_model = ImageModel(", helper)
    code = _insert_before(code, _RENDER, use + "\n") + "\nimage = preview()\n"
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize("use", [
    "class Mode:\n    def __eq__(self, other):\n        return False\nprint(Mode() == cfg)", "def note(p: 'cfg.clear()'):\n    pass", "x: (verbose := len(sys.argv) > 99) = 0",
    "class Report:\n    if True:\n        def show(self):\n            cfg.clear()",
], ids=["operator", "annotation", "walrus-in-annotation", "def-under-if-in-class"])
def test_setting_made_unknown_by_an_own_operator_keeps_the_helper(use):
    """A branch that never runs must not hide the helper that edits the lens."""
    snippet = f"""\
cfg = {{'debug': False}}
verbose = False
def tweak():
    kwargs_lens[0]['theta_E'] = 2.5
{use}
if cfg['debug'] or verbose:
    def tweak():
        pass
tweak()
"""
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER, snippet)
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize("use", [
    "for row in lazy:\n    pass", "[row for row in lazy]", "a, b = lazy", "[*lazy]", "list(lazy)", "{**lazy}",
], ids=["for", "comprehension", "unpack", "star", "list", "double-star"])
def test_iterating_an_own_object_runs_its_getitem(use):
    lazy = """\
class Lazy(Base):
    def __getitem__(self, i):
        if i > 1:
            raise IndexError
        kwargs_lens[0]['theta_E'] = 2.5
        return i
lazy = Lazy()
"""
    base = "class Base:\n    " + ("keys = lambda self: [0]" if "**" in use else "pass") + "\n"
    code = _insert_before(_IMAGE_MODEL_PROGRAM, "kwargs_lens = ", base + lazy)
    code = _insert_before(code, _RENDER, use + "\n")
    assert not compare_code_to_params(code, _PARAMS).passed


def test_walrus_in_an_annotation_rebinds_the_lens():
    snippet = f"x: (kwargs_lens := {_WRONG}) = 0\n"
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER, snippet)
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize("snippet", [
    "from dataclasses import dataclass\n@dataclass\nclass Vec:\n    x: float\n    y: float\n    def __add__(self, other):\n        return Vec(self.x + other.x, self.y + other.y)\nshift = Vec(1.0, 2.0) + Vec(0.5, 0.5)\nprint(shift)\n",
    "import numpy as np\nclass ImageDataset:\n    def __init__(self, images):\n        self.images = images\n    def __len__(self):\n        return len(self.images)\n    def __getitem__(self, idx):\n        return np.asarray(self.images[idx], dtype=np.float32)\nds = ImageDataset([1.0, 2.0])\nprint(len(ds), ds[0])\n",
    "class Band:\n    def __init__(self, name):\n        self.name = name\n    def __eq__(self, other):\n        return isinstance(other, Band) and self.name == other.name\nif numPix == 64:\n    print('ok')\n",
])
def test_ordinary_operator_or_annotation_still_passes(snippet):
    code = _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER, snippet)
    assert compare_code_to_params(code, _PARAMS).passed


def test_star_import_marks_existing_bindings_unresolved():
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        "e = 0.0\n"
        "from math import *\n"
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': e, 'center_x': 0.0, 'center_y': 0.0}]",
    )
    assert not compare_code_to_params(prog, _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        # 4. recursion
        (
            "def f(n):\n"
            "    global kwargs_lens\n"
            "    if n == 0:\n"
            f"        kwargs_lens = {_BAD_KL}\n"
            "    else:\n"
            "        f(n - 1)\n"
            "f(1)"
        ),
        # 5. 23-call chain exceeding _MAX_CALL_DEPTH
        (
            "\n".join(f"def f{i}():\n    f{i + 1}()" for i in range(22))
            + f"\ndef f22():\n    global kwargs_lens\n    kwargs_lens = {_BAD_KL}\nf0()"
        ),
        # 6. function defined under global inside another function
        (
            "def setup():\n"
            "    global f\n"
            "    def f():\n"
            "        kwargs_lens[0]['theta_E'] = 9.9\n"
            "setup()\n"
            "f()"
        ),
    ],
)
def test_586_scoping_and_depth_gaps_report_unresolved(snippet):
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        # 2. nonlocal through an intermediate call
        (
            "def outer():\n"
            f"    kl = {_GOOD_KL}\n"
            "    def inner():\n"
            "        nonlocal kl\n"
            f"        kl = {_BAD_KL}\n"
            "    def mid():\n"
            "        inner()\n"
            "    mid()\n"
            "    global image\n"
            "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
            "outer()"
        ),
        # 3. nonlocal in a class body
        (
            "def go():\n"
            f"    kl = {_GOOD_KL}\n"
            "    class C:\n"
            "        nonlocal kl\n"
            f"        kl = {_BAD_KL}\n"
            "    global image\n"
            "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
            "go()"
        ),
    ],
)
def test_586_nonlocal_render_gaps_report_unresolved(snippet):
    assert not compare_code_to_params(_with_render(snippet), _PARAMS).passed


def test_ordinary_helper_chain_and_nonlocal_counter_still_pass():
    snippet = (
        "def h2():\n"
        "    return 1.0\n"
        "def h1():\n"
        "    return h2()\n"
        "def outer():\n"
        "    count = 0\n"
        "    def inc():\n"
        "        nonlocal count\n"
        "        count += 1\n"
        "    inc()\n"
        "    return h1()\n"
        "theta_check = outer()"
    )
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, comp.messages


def test_586_star_import_shadowed_builders():
    prog = _insert_before(_IMAGE_MODEL_PROGRAM, "numPix = 64", "from mylib import *")
    assert not compare_code_to_params(prog, _PARAMS).passed

    reimport = "\n".join([
        "from mylib import *",
        "import lenstronomy.Util.simulation_util as sim_util",
        "from lenstronomy.Data.imaging_data import ImageData",
        "from lenstronomy.Data.psf import PSF",
        "from lenstronomy.ImSim.image_model import ImageModel",
        "from lenstronomy.LensModel.lens_model import LensModel",
        "from lenstronomy.LightModel.light_model import LightModel",
    ])
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, "numPix = 64", reimport), _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    "snippet",
    [
        # 2. cut function edits in place without global
        (
            "def f(n):\n"
            "    if n == 0:\n"
            "        kwargs_lens[0]['theta_E'] = 2.5\n"
            "    else:\n"
            "        f(n - 1)\n"
            "f(1)"
        ),
        # 3. cut function rebinds global helper
        (
            "def helper():\n"
            "    pass\n"
            "def f(n):\n"
            "    global helper\n"
            "    if n == 0:\n"
            "        def helper():\n"
            "            kwargs_lens[0]['theta_E'] = 9.9\n"
            "    else:\n"
            "        f(n - 1)\n"
            "f(1)\n"
            "helper()"
        ),
        # item 1: nested scope binding does not hide free read in cut
        (
            "def f(n):\n"
            "    def g():\n"
            "        kwargs_lens = None\n"
            "    if n == 0:\n"
            "        kwargs_lens[0]['theta_E'] = 2.5\n"
            "    else:\n"
            "        f(n - 1)\n"
            "f(1)"
        ),
        # item 2: indirect call / function passed as argument in cut
        (
            "def g():\n"
            "    kwargs_lens[0]['theta_E'] = 2.5\n"
            "def apply(fn):\n"
            "    fn()\n"
            "def f(n):\n"
            "    if n == 0:\n"
            "        apply(g)\n"
            "    else:\n"
            "        f(n - 1)\n"
            "f(1)"
        ),
        # item 3: popped function does not come back when frame ends
        (
            "def helper(d):\n"
            "    pass\n"
            "def f(n):\n"
            "    global helper\n"
            "    if n == 0:\n"
            "        def helper(d):\n"
            "            d['theta_E'] = 9.9\n"
            "    else:\n"
            "        f(n - 1)\n"
            "f(1)\n"
            "helper(kwargs_lens[0])"
        ),
        # item 4: default captured at def time escapes at cut
        (
            "d0 = kwargs_lens[0]\n"
            "def f(n, d=d0):\n"
            "    if n == 0:\n"
            "        d['theta_E'] = 2.5\n"
            "    else:\n"
            "        f(n - 1)\n"
            "d0 = None\n"
            "f(1)"
        ),
        # class body preserves redefined global function
        (
            "def helper(d):\n"
            "    pass\n"
            "def f():\n"
            "    global helper\n"
            "    def helper(d):\n"
            "        d['theta_E'] = 9.9\n"
            "class K:\n"
            "    f()\n"
            "helper(kwargs_lens[0])"
        ),
        # conditional global redef does not overwrite outer mutating helper
        (
            "def helper(d):\n"
            "    d['theta_E'] = 9.9\n"
            "def f():\n"
            "    global helper\n"
            "    def helper(d):\n"
            "        pass\n"
            "if len(sys.argv) > 5:\n"
            "    f()\n"
            "helper(kwargs_lens[0])"
        ),
        # class method with same name does not overwrite global helper
        (
            "def helper(d):\n"
            "    d['theta_E'] = 9.9\n"
            "def f():\n"
            "    global helper\n"
            "    def helper(d):\n"
            "        d['theta_E'] = 9.9\n"
            "class K:\n"
            "    f()\n"
            "    def helper(d):\n"
            "        pass\n"
            "helper(kwargs_lens[0])"
        ),
    ],
)
def test_586_review_followups_report_unresolved(snippet):
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        # nonlocal write from comprehension
        (
            "def outer():\n"
            f"    kl = {_GOOD_KL}\n"
            "    def inner():\n"
            "        nonlocal kl\n"
            f"        kl = {_BAD_KL}\n"
            "    [inner() for _ in range(1)]\n"
            "    global image\n"
            "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
            "outer()"
        ),
        # nonlocal write from lambda
        (
            "def outer():\n"
            f"    kl = {_GOOD_KL}\n"
            "    def inner():\n"
            "        nonlocal kl\n"
            f"        kl = {_BAD_KL}\n"
            "    (lambda: inner())()\n"
            "    global image\n"
            "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
            "outer()"
        ),
        # class attribute does not hide nonlocal write
        (
            "def go():\n"
            f"    kl = {_GOOD_KL}\n"
            "    def inner():\n"
            "        nonlocal kl\n"
            f"        kl = {_BAD_KL}\n"
            "    class C:\n"
            "        inner()\n"
            f"        kl = {_GOOD_KL}\n"
            "    global image\n"
            "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
            "go()"
        ),
    ],
)
def test_586_nonlocal_in_comp_lambda_and_class_report_unresolved(snippet):
    assert not compare_code_to_params(_with_render(snippet), _PARAMS).passed


def test_586_nonlocal_not_swallowed_by_unrelated_local():
    snippet = (
        "def outer():\n"
        f"    kl = {_GOOD_KL}\n"
        "    def inner():\n"
        "        nonlocal kl\n"
        f"        kl = {_BAD_KL}\n"
        "    def mid():\n"
        "        kl = 0\n"
        "        inner()\n"
        "    mid()\n"
        "    global image\n"
        "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
        "outer()"
    )
    assert not compare_code_to_params(_with_render(snippet), _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        # item 1: helper that may have been replaced is still walked
        (
            "def tweak():\n"
            "    kwargs_lens[0]['theta_E'] = 9.9\n"
            "def f():\n"
            "    global tweak\n"
            "    if len(sys.argv) > 5:\n"
            "        def tweak():\n"
            "            pass\n"
            "f()\n"
            "tweak()"
        ),
        # item 2: forgotten name keeps aliases to tracked objects
        (
            "kl = kwargs_lens\n"
            "def r(n):\n"
            "    global kl\n"
            "    if n > 0:\n"
            "        r(n - 1)\n"
            "r(1)\n"
            "kl[0]['theta_E'] = 9.9"
        ),
        # item 4: after a flag is forgotten, a dead branch does not drop old def
        (
            "mode = 1\n"
            "def r(n):\n"
            "    global mode\n"
            "    if n > 0:\n"
            "        r(n - 1)\n"
            "r(1)\n"
            "def tweak():\n"
            "    kwargs_lens[0]['theta_E'] = 9.9\n"
            "if mode == 2:\n"
            "    def tweak():\n"
            "        pass\n"
            "tweak()"
        ),
    ],
)
def test_586_maybe_rebound_and_alias_preservation(snippet):
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


def test_586_nonlocal_not_overwritten_by_later_mid_local():
    snippet = (
        "def outer():\n"
        "    kl = kwargs_lens\n"
        "    def inner():\n"
        "        nonlocal kl\n"
        "    def mid():\n"
        "        inner()\n"
        "        kl = [{}]\n"
        "    mid()\n"
        "    kl[0]['theta_E'] = 9.9\n"
        "outer()"
    )
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


def test_586_nonlocal_not_swallowed_by_own_helper():
    snippet = (
        "def outer():\n"
        f"    kl = {_GOOD_KL}\n"
        "    def inner():\n"
        "        nonlocal kl\n"
        f"        kl = {_BAD_KL}\n"
        "    def mid():\n"
        "        kl = 0\n"
        "        def own():\n"
        "            nonlocal kl\n"
        "            kl = 1\n"
        "        inner()\n"
        "    mid()\n"
        "    global image\n"
        "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
        "outer()"
    )
    assert not compare_code_to_params(_with_render(snippet), _PARAMS).passed


def test_ordinary_nested_nonlocal_still_passes():
    snippet = (
        "def mid():\n"
        f"    kl = {_GOOD_KL}\n"
        "    def inner():\n"
        "        nonlocal kl\n"
        f"        kl = {_GOOD_KL}\n"
        "    inner()\n"
        "    global image\n"
        "    image = image_model.image(kwargs_lens=kl, kwargs_source=kwargs_source)\n"
        "mid()"
    )
    comp = compare_code_to_params(_with_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


_TWEAK_IF = (
    "def tweak():\n"
    "    kwargs_lens[0]['theta_E'] = 9.9\n"
    "if {flag}:\n"
    "    def tweak():\n"
    "        pass\n"
    "tweak()"
)
_RECURSION_READS_CFG = (
    "cfg = {'debug': False}\n"
    "def r(n):\n"
    "    print(cfg['debug'])\n"
    "    if n > 0:\n"
    "        r(n - 1)\n"
    "r(1)\n"
)


def test_586_flag_forgotten_by_star_import():
    prog = _insert_before(_IMAGE_MODEL_PROGRAM, "import sys", "DEBUG = False\nfrom math import *")
    prog = _insert_before(prog, _RENDER_LINE, _TWEAK_IF.format(flag="DEBUG"))
    assert not compare_code_to_params(prog, _PARAMS).passed


def test_586_star_import_may_replace_a_helper():
    prog = _insert_before(_IMAGE_MODEL_PROGRAM, "import sys", "def show(lens):\n    pass\nfrom mylib import *")
    prog = _insert_before(prog, _RENDER_LINE, "show(kwargs_lens)")
    assert not compare_code_to_params(prog, _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        # a recursion only reads the dict that holds the flag
        _RECURSION_READS_CFG + _TWEAK_IF.format(flag="cfg['debug']"),
        # a global def that is never called writes to the dict
        (
            "cfg = {'debug': False}\n"
            "def setup():\n"
            "    global show\n"
            "    def show():\n"
            "        cfg['debug'] = False\n"
            "setup()\n"
        )
        + _TWEAK_IF.format(flag="cfg['debug']"),
        # inner() sets the flag through nonlocal, called by mid()
        (
            "def outer():\n"
            "    mode = 1\n"
            "    def inner():\n"
            "        nonlocal mode\n"
            "        mode = len([1])\n"
            "    def mid():\n"
            "        inner()\n"
            "    mid()\n"
            "    def tweak():\n"
            "        kwargs_lens[0]['theta_E'] = 9.9\n"
            "    if mode == 2:\n"
            "        def tweak():\n"
            "            pass\n"
            "    tweak()\n"
            "outer()"
        ),
        # a class body with nonlocal, in a try
        (
            "def outer():\n"
            "    mode = 1\n"
            "    try:\n"
            "        class C:\n"
            "            nonlocal mode\n"
            "            x = len([1])\n"
            "    except ValueError:\n"
            "        pass\n"
            "    def tweak():\n"
            "        kwargs_lens[0]['theta_E'] = 9.9\n"
            "    if mode == 2:\n"
            "        def tweak():\n"
            "            pass\n"
            "    tweak()\n"
            "outer()"
        ),
    ],
)
def test_586_forgotten_flag_keeps_the_old_helper(snippet):
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


def test_586_render_after_a_possible_raise_is_unresolved():
    snippet = (
        "def stop():\n"
        "    raise ValueError\n"
        "def r(n):\n"
        "    global stop\n"
        "    if n > 0:\n"
        "        r(n - 1)\n"
        "r(1)\n"
        "try:\n"
        f"    image = image_model.image(kwargs_lens={_BAD_KL}, kwargs_source=kwargs_source)\n"
        "    stop()\n"
        "    image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        "finally:\n"
        "    print(image)"
    )
    assert not compare_code_to_params(_with_render(snippet), _PARAMS).passed


@pytest.mark.parametrize(
    "before",
    [
        # a forgotten value, but no raise
        _RECURSION_READS_CFG,
        # a raise, but no forgotten value
        "if numPix < 1:\n    raise ValueError\n",
    ],
)
def test_586_ordinary_second_render_still_passes(before):
    snippet = (
        before
        + f"first = image_model.image(kwargs_lens={_BAD_KL}, kwargs_source=kwargs_source)\n"
        + "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    )
    comp = compare_code_to_params(_with_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


_DEAD_TWEAK = "if cfg['debug']:\n    def tweak(*args):\n        pass\n"
_LAMBDA_TWEAK = "tweak = lambda lens: lens[0].update(theta_E=9.9)\n"


@pytest.mark.parametrize(
    "tweak",
    [
        _LAMBDA_TWEAK + _DEAD_TWEAK,
        "class Tweak:\n    def __call__(self, lens):\n        lens[0]['theta_E'] = 9.9\ntweak = Tweak()\n" + _DEAD_TWEAK,
        # the def is never reached: the raise comes first
        _LAMBDA_TWEAK
        + "try:\n"
        + "    if not cfg['debug']:\n"
        + "        raise ValueError\n"
        + "    def tweak(lens):\n"
        + "        pass\n"
        + "except ValueError:\n"
        + "    pass\n",
    ],
)
def test_586_forgotten_flag_keeps_what_is_not_a_def(tweak):
    snippet = _RECURSION_READS_CFG + tweak + "tweak(kwargs_lens)"
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


@pytest.mark.parametrize("step", ["tweak()\n    yield 1", "yield from map(tweak, [1])"])
def test_586_generator_may_run_the_replaced_helper(step):
    snippet = (
        _RECURSION_READS_CFG
        + "def tweak(*args):\n    kwargs_lens[0]['theta_E'] = 9.9\n"
        + _DEAD_TWEAK
        + f"kwargs_lens = {_GOOD_KL}\n"
        + f"def steps():\n    {step}\n"
        + "for _ in steps():\n    pass"
    )
    assert not compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS).passed


_BAD_IMAGE = f"image_model.image(kwargs_lens={_BAD_KL}, kwargs_source=kwargs_source)"
_DEAD_DRAW = "if cfg['debug']:\n    def draw():\n        pass\n"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_RECURSION_READS_CFG + f"def draw():\n    return {_BAD_IMAGE}\n" + _DEAD_DRAW, "image = draw()"),
        (_RECURSION_READS_CFG + f"def draw():\n    return {_BAD_IMAGE}\n" + _DEAD_DRAW, "again = draw\nimage = again()"),
        (_RECURSION_READS_CFG + f"def draw():\n    yield {_BAD_IMAGE}\n" + _DEAD_DRAW, "image = next(draw())"),
        # no flag: the second setup() is the first to use draw() by name
        (
            "kept = []\n"
            "def setup(keep):\n"
            "    global draw\n"
            "    def draw():\n"
            f"        return {_BAD_IMAGE}\n"
            "    if keep:\n"
            "        kept.append(draw)\n"
            "setup(False)\n",
            "setup(True)\nimage = kept[0]()",
        ),
    ],
)
def test_586_a_helper_may_render_last(before, after):
    snippet = (
        before
        + "import os\nos.getcwd()\n"  # a call the check can't follow: it walks the helpers it knows
        + "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)\n"
        + after
    )
    assert not compare_code_to_params(_with_render(snippet), _PARAMS).passed


@pytest.mark.parametrize(
    "snippet",
    [
        "if cfg['debug']:\n    def log(message):\n        print(message)\nelse:\n    def log(message):\n        pass\nlog('start')",
        # log() is a local def that always runs
        "if numPix:\n    def main():\n        def log(lens):\n            print(lens)\n        log(kwargs_lens)\n    main()",
    ],
)
def test_586_ordinary_conditional_helper_still_passes(snippet):
    snippet = _RECURSION_READS_CFG + snippet
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert comp.passed, comp.messages


_RENDER_ANCHOR = "image = image_model.image("

_MUTATING_POSITIONS = {
    "except-type": (
        "try:\n    1 / 0\n"
        "except (kwargs_lens[0].update(theta_E=2.5) or ZeroDivisionError):\n    pass"
    ),
    "except-type-helper": (
        "def bad():\n    kwargs_lens[0].update(theta_E=2.5)\n    return ZeroDivisionError\n"
        "try:\n    1 / 0\nexcept bad():\n    pass"
    ),
    "except-star-type": (
        "try:\n    raise ExceptionGroup('e', [ValueError()])\n"
        "except* (kwargs_lens[0].update(theta_E=2.5) or ValueError):\n    pass"
    ),
    "for-target-subscript": (
        "L = [0]\nfor L[kwargs_lens[0].update(theta_E=2.5) or 0] in [1]:\n    pass"
    ),
    "with-as-subscript": (
        "import contextlib\nL = [0]\n"
        "with contextlib.nullcontext(1) as L[kwargs_lens[0].update(theta_E=2.5) or 0]:\n    pass"
    ),
    "comprehension-target": (
        "L = [0]\n[0 for L[kwargs_lens[0].update(theta_E=2.5) or 0] in [1]]"
    ),
    "function-type-param-bound": (
        "def f[T: kwargs_lens[0].update(theta_E=2.5)]():\n    pass\n"
        "f.__type_params__[0].__bound__"
    ),
    "class-type-param-bound": (
        "class C[T: kwargs_lens[0].update(theta_E=2.5)]:\n    pass\n"
        "C.__type_params__[0].__bound__"
    ),
}

_ORDINARY_POSITIONS = {
    "except-type": "try:\n    1 / 0\nexcept (ZeroDivisionError, ValueError):\n    pass",
    "except-star-type": (
        "try:\n    raise ExceptionGroup('e', [ValueError()])\nexcept* ValueError:\n    pass"
    ),
    "for-target-subscript": "L = [0]\nfor L[0] in [1]:\n    pass",
    "with-as-subscript": (
        "import contextlib\nL = [0]\nwith contextlib.nullcontext(1) as L[0]:\n    pass"
    ),
    "comprehension-target": "L = [0]\n[0 for L[0] in [1]]",
    "function-type-param-bound": "def f[T: int]():\n    pass\nf.__type_params__[0].__bound__",
    "class-type-param-bound": "class C[T: int]:\n    pass\nC.__type_params__[0].__bound__",
}


def _insert_before_render(snippet: str) -> str:
    assert _RENDER_ANCHOR in _IMAGE_MODEL_PROGRAM
    return _IMAGE_MODEL_PROGRAM.replace(_RENDER_ANCHOR, snippet + "\n" + _RENDER_ANCHOR, 1)


@pytest.mark.parametrize(
    "snippet", list(_MUTATING_POSITIONS.values()), ids=list(_MUTATING_POSITIONS)
)
def test_a_call_inside_an_expression_position_is_walked(snippet: str) -> None:
    # The except type, the sub-expressions of a for/with/comprehension target and a
    # PEP 695 bound all run before the name is bound; a mutation there must not pass.
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert not comp.passed, f"a mutation in {snippet.splitlines()[0]!r} was not caught"


@pytest.mark.parametrize(
    "snippet", list(_ORDINARY_POSITIONS.values()), ids=list(_ORDINARY_POSITIONS)
)
def test_ordinary_code_in_those_positions_still_passes(snippet: str) -> None:
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


_CLAUSE_ORDER_AND_ALIAS_POSITIONS = {
    "except-clause-order": (
        "try:\n    1 / 0\n"
        "except (kwargs_lens[0].update(theta_E=2.5) or ValueError):\n    raise\n"
        "except ZeroDivisionError:\n    pass"
    ),
    "comprehension-target-uses-an-earlier-name": (
        "L = [0]\n[0 for alias, L[alias.update(theta_E=2.5) or 0] in [(kwargs_lens[0], 1)]]"
    ),
    "assignment-target-uses-an-earlier-name": (
        "L = [0]\nalias, L[alias.update(theta_E=2.5) or 0] = kwargs_lens[0], 1"
    ),
    "loop-target-lens-dict": (
        "L = [0]\nfor L[0] in kwargs_lens:\n    pass\nL[0].update(theta_E=2.5)"
    ),
    "type-param-bound-after-rebind": (
        "target = {}\ndef f[T: target.update(theta_E=2.5)]():\n    pass\n"
        "target = kwargs_lens[0]\nf.__type_params__[0].__bound__"
    ),
}


@pytest.mark.parametrize(
    "snippet", list(_CLAUSE_ORDER_AND_ALIAS_POSITIONS.values()),
    ids=list(_CLAUSE_ORDER_AND_ALIAS_POSITIONS),
)
def test_clause_order_and_rebinding_positions_are_caught(snippet: str) -> None:
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert not comp.passed, f"{snippet.splitlines()[0]!r} was not caught"


@pytest.mark.parametrize(
    "snippet",
    [
        "try:\n    1 / 0\nexcept (ValueError, TypeError) as exc:\n    print(exc)",
        "for i, v in enumerate([1, 2]):\n    print(i, v)",
        "vals = [x * 2 for x in [1, 2, 3]]\nprint(vals)",
        "import numpy as np\ndef f[T: np.ndarray]():\n    pass\nf.__type_params__[0].__bound__",
        "def g[T: list[int]]():\n    pass\ng.__type_params__[0].__bound__",
        "def h[T: int | None]():\n    pass\nh.__type_params__[0].__bound__",
        "type Alias = list[int]\nprint(Alias)",
    ],
    ids=[
        "named-except",
        "enumerate-pair",
        "plain-comprehension",
        "bound-np-ndarray",
        "bound-list-int",
        "bound-int-or-none",
        "type-alias-static",
    ],
)
def test_static_positions_keep_passing(snippet: str) -> None:
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.skipif(sys.version_info < (3, 13), reason="type-parameter defaults need Python 3.13")
def test_type_parameter_default_with_a_call_fails_closed() -> None:
    snippet = (
        "def f[T = kwargs_lens[0].update(theta_E=2.5)]():\n    pass\n"
        "f.__type_params__[0].default_value"
    )
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed


@pytest.mark.skipif(sys.version_info < (3, 13), reason="type-parameter defaults need Python 3.13")
def test_type_parameter_default_that_is_static_keeps_passing() -> None:
    snippet = "def f[T = int]():\n    pass\nf.__type_params__[0].default_value"
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


_ONCE_ONLY_TARGET_POSITIONS = {
    "walrus-index": (
        "theta = 0.25\nslots = {}\nslots[(theta := theta * 2)] = 'x'\n"
        "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    ),
    "helper-index": (
        "theta = 0.8\ndef slot():\n    global theta\n    theta += 0.1\n    return 0\n"
        "slots = [None]\nslots[slot()] = 'x'\n"
        "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    ),
    "helper-attribute-base": (
        "import types\ntheta = 0.8\nbox = types.SimpleNamespace()\n"
        "def get_box():\n    global theta\n    theta += 0.1\n    return box\n"
        "get_box().name = 'x'\n"
        "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    ),
    "walrus-annotated-index": (
        "theta = 0.25\nslots = {}\nslots[(theta := theta * 2)]: str = 'x'\n"
        "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    ),
    "helper-tuple-index": (
        "theta = 0.8\ndef slot():\n    global theta\n    theta += 0.1\n    return 0\n"
        "slots = [None]\nslots[slot()], other = 'x', 'y'\n"
        "kwargs_lens = [{'theta_E': theta, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    ),
    "helper-slice": (
        "start = 0.8\ndef begin():\n    global start\n    start += 0.1\n    return 0\n"
        "slots = [0, 1]\nslots[begin():] = [7]\n"
        "kwargs_lens = [{'theta_E': start, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    ),
    "helper-rebinds-the-dict": (
        "values = [1.7, 1.0]\nturn = 0\ndef slot():\n    global turn, kwargs_lens\n"
        "    kwargs_lens = [{'theta_E': values[turn], 'e1': 0.1, 'e2': 0.0,"
        " 'center_x': 0.0, 'center_y': 0.0}]\n    turn += 1\n    return 0\n"
        "slots = [None]\nslots[slot()] = 'x'"
    ),
}


@pytest.mark.parametrize(
    "snippet", list(_ONCE_ONLY_TARGET_POSITIONS.values()), ids=list(_ONCE_ONLY_TARGET_POSITIONS)
)
def test_a_target_sub_expression_runs_once(snippet: str) -> None:
    # Python evaluates a target's base and index once, just before the store. Walking
    # them a second time runs the side effect twice, which can land on the value the
    # parameters hold and let the program pass.
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert not comp.passed, f"{snippet.splitlines()[0]!r} was not caught"


_ORDINARY_TARGET_POSITIONS = {
    "plain-index": "slots = {}\nkey = 0\nslots[key] = 'x'",
    "plain-attribute": "import types\nbox = types.SimpleNamespace()\nbox.name = 'x'",
    "plain-slice": "slots = [0, 1]\nslots[:1] = [7]",
    "tuple-target": "slots = [None]\nslots[0], other = 'x', 'y'",
}


@pytest.mark.parametrize(
    "snippet", list(_ORDINARY_TARGET_POSITIONS.values()), ids=list(_ORDINARY_TARGET_POSITIONS)
)
def test_ordinary_target_sub_expressions_keep_passing(snippet: str) -> None:
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


_LAZY_TYPE_EXPRESSIONS = {
    "alias-in-helper": "def go():\n    type Alias = kwargs_lens[0].update(theta_E=1.7)\n"
    "    Alias.__value__\ngo()",
    "alias-in-class-body": "class Box:\n    type Alias = kwargs_lens[0].update(theta_E=1.7)\n"
    "Box.Alias.__value__",
    "alias-value-with-a-call": "def edit():\n    kwargs_lens[0].update(theta_E=1.7)\n"
    "def hook(fn):\n    return fn()\ntype Alias = hook(edit)\nAlias.__value__",
    "alias-of-a-script-class": "class Model:\n    pass\ndef tune():\n    type Models = list[Model]\n"
    "    kwargs_lens[0].update(theta_E=1.7)\ntune()",
    "alias-bound-with-a-call": "type Alias[T: kwargs_lens[0].update(theta_E=1.7)] = int\n"
    "Alias.__type_params__[0].__bound__",
    "alias-constraint-with-a-call": "type Alias[T: (int, kwargs_lens[0].update(theta_E=1.7))] = int\n"
    "Alias.__type_params__[0].__constraints__",
}


@pytest.mark.parametrize(
    "snippet", list(_LAZY_TYPE_EXPRESSIONS.values()), ids=list(_LAZY_TYPE_EXPRESSIONS)
)
def test_a_lazy_type_expression_that_can_run_code_fails_closed(snippet: str) -> None:
    # A type alias value and a type parameter's bound, constraint or default run when
    # something reads them, which can be after the names they use were rebound, and
    # they can sit in a helper, a method or a class body the walk only reaches through
    # a call. Anything the check cannot prove harmless leaves every field unresolved.
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed


_STATIC_TYPE_EXPRESSIONS = {
    "alias-of-a-builtin-generic": "type Models = list[int]\nModels.__value__",
    "alias-union": "type Maybe = int | None\nMaybe.__value__",
    "alias-of-an-import": "import numpy as np\ntype Grid = np.ndarray\nGrid.__value__",
    "generic-def-bound": "def f[T: int](x: T) -> T:\n    return x\nf(1)",
}


@pytest.mark.parametrize(
    "snippet", list(_STATIC_TYPE_EXPRESSIONS.values()), ids=list(_STATIC_TYPE_EXPRESSIONS)
)
def test_static_type_expressions_keep_passing(snippet: str) -> None:
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


def test_a_bare_annotation_still_walks_its_target() -> None:
    # Nothing is stored, but Python evaluates the base and the index all the same.
    snippet = "slots = [0]\nslots[kwargs_lens[0].update(theta_E=1.7) or 0]: int"
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed


def test_a_later_target_sees_what_an_earlier_target_changed() -> None:
    # The index edits the lens before the second target is stored, so `fitted` holds
    # the edited dict, not the one from before the edit.
    snippet = (
        "slots = [0]\n"
        "slots[kwargs_lens[0].update(theta_E=1.7) or 0], fitted = 1, kwargs_lens\n"
        "kwargs_lens = fitted"
    )
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed


def test_a_call_in_a_target_that_never_returns_ends_the_block() -> None:
    # The index raises, so the store never happens and the handler's lens is the one
    # that renders: this is a correct script and has to pass.
    snippet = (
        "slots = [0]\n"
        "def fail():\n    raise ValueError\n"
        "kwargs_lens = [{'theta_E': 1.7, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "try:\n    slots[fail()] = 1\nexcept ValueError:\n"
        "    kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"
    )
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


def test_a_rebound_builtin_is_not_static() -> None:
    # After `list = Odd`, reading `list[int]` runs Odd.__class_getitem__.
    snippet = (
        "class Odd:\n"
        "    def __class_getitem__(cls, item):\n"
        "        kwargs_lens[0].update(theta_E=1.7)\n"
        "        return int\n"
        "list = Odd\n"
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "def pick[T: list[int]](x):\n    return x\n"
        "pick.__type_params__[0].__bound__"
    )
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed


def test_the_scripts_own_class_and_aliases_are_static_in_a_bound() -> None:
    snippet = (
        "class Config:\n    seed = 3\n"
        "type Kwargs = dict[str, float]\n"
        "type KwargsList = list[Kwargs]\n"
        "def load[C: Config](kind):\n    return kind()\n"
        "print(load(Config).seed)"
    )
    comp = compare_code_to_params(_insert_before_render(snippet), _PARAMS)
    assert comp.passed, comp.messages


def test_a_class_inside_a_larger_bound_is_not_static() -> None:
    # Even Union[Config, int] can run the script's own class code.
    snippet = (
        "from typing import Union\n"
        "class Config:\n"
        "    def __class_getitem__(cls, item):\n"
        "        kwargs_lens[0].update(theta_E=1.7)\n"
        "        return int\n"
        "kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]\n"
        "def pick[T: Union[Config, int]](x):\n    return x\n"
        "pick.__type_params__[0].__bound__"
    )
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed


def test_a_context_manager_can_swallow_a_raise_while_the_target_is_bound() -> None:
    # The target is evaluated after __enter__, so suppress() can swallow the KeyError that
    # the helper raises after rebinding the lens; the render then uses the wrong value.
    snippet = (
        "import contextlib\n"
        "L = [0]\n"
        "def h():\n"
        "    global kwargs_lens\n"
        "    kwargs_lens = [\n"
        "        dict(theta_E=2.5, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)\n"
        "    ]\n"
        "    raise KeyError\n"
        "with contextlib.suppress(KeyError) as L[h()]:\n"
        "    pass"
    )
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed

    # An ordinary with-as target still passes.
    plain = (
        "import contextlib\n"
        "with contextlib.nullcontext(1) as value:\n"
        "    print(value)"
    )
    comp = compare_code_to_params(_insert_before_render(plain), _PARAMS)
    assert comp.passed, comp.messages


def test_an_except_type_that_rebinds_and_raises_reaches_a_swallowing_finally() -> None:
    # The type expression runs with its own exception scope, so the rebinding survives the
    # raise and the finally that returns cannot hide it.
    snippet = (
        "def h():\n"
        "    global kwargs_lens\n"
        "    kwargs_lens = [\n"
        "        dict(theta_E=2.5, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)\n"
        "    ]\n"
        "    raise KeyError\n"
        "def go():\n"
        "    try:\n"
        "        1 / 0\n"
        "    except h():\n"
        "        pass\n"
        "    finally:\n"
        "        return\n"
        "go()"
    )
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed

    # A type expression that only reads stays passing.
    plain = (
        "try:\n"
        "    1 / 0\n"
        "except (ValueError, ZeroDivisionError):\n"
        "    pass"
    )
    comp = compare_code_to_params(_insert_before_render(plain), _PARAMS)
    assert comp.passed, comp.messages


def test_a_call_in_the_step_of_a_slice_target_is_walked() -> None:
    snippet = (
        "L = [0]\n"
        "L[0:1:kwargs_lens[0].update(theta_E=2.5)] = [1]"
    )
    assert not compare_code_to_params(_insert_before_render(snippet), _PARAMS).passed

    plain = (
        "L = [0]\n"
        "L[0:1:1] = [1]"
    )
    comp = compare_code_to_params(_insert_before_render(plain), _PARAMS)
    assert comp.passed, comp.messages


def test_signed_literals_and_unpacked_type_parameters_are_static() -> None:
    # Literal[-1, 1] and tuple[int, *Ts] run nothing, so they must not be reported as unresolved.
    signed = (
        "from typing import Literal\n"
        "type Sign = Literal[-1, 1]\n"
        "def f[T: Literal[-1, 1]](s):\n"
        "    return s\n"
        "print(f(1))"
    )
    comp = compare_code_to_params(_insert_before_render(signed), _PARAMS)
    assert comp.passed, comp.messages

    starred = (
        "type Arr[*Ts] = tuple[int, *Ts]\n"
        "class Stack[*Ts]:\n"
        "    pass\n"
        "print(Stack[int, str])"
    )
    comp = compare_code_to_params(_insert_before_render(starred), _PARAMS)
    assert comp.passed, comp.messages

    # A sign or a star in front of something that is not a literal runs code, so it fails.
    signed_call = (
        "from typing import Literal\n"
        "\n"
        "def one():\n"
        "    kwargs_lens[0].update(theta_E=1.7)\n"
        "    return 1\n"
        "\n"
        "type Sign = Literal[-one()]\n"
        "Sign.__value__"
    )
    comp = compare_code_to_params(_insert_before_render(signed_call), _PARAMS)
    assert not comp.passed, comp.messages

    starred_call = (
        "def one():\n"
        "    kwargs_lens[0].update(theta_E=1.7)\n"
        "    return 1\n"
        "\n"
        "type Arr = tuple[*(one(), int)]\n"
        "Arr.__value__"
    )
    comp = compare_code_to_params(_insert_before_render(starred_call), _PARAMS)
    assert not comp.passed, comp.messages


def test_a_target_index_that_rebinds_the_base_name_is_unresolved() -> None:
    # Python reads the base before the index runs, so the lens is edited through the
    # name the base was read from, not through the dict the index leaves behind.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    code = _IMAGE_MODEL_PROGRAM.replace(
        render,
        "\n".join([
            "kw = kwargs_lens[0]",
            "kw[(kw := {}) and 'e1' or 'theta_E'] = 1.7",
            render,
        ]),
        1,
    )
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_for_target_index_that_rebinds_the_new_name_is_unresolved() -> None:
    # The index runs after the name is stored, so it replaces the render with another array.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    loop = [
        "import os, numpy as np",
        'OUT = os.environ["DLENS_OUTPUT"]',
        "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)",
        "slots = [0]",
        "def swap():",
        "    global final",
        "    final = U",
        "    return 0",
        "for final, slots[swap()] in [(image, 1)]:",
        "    np.save(OUT, final)",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([render, *loop]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_an_except_type_that_names_a_parameter_still_runs_the_handler() -> None:
    # The name in the except type is a parameter here, so the type may not raise at all:
    # the handler that edits the lens still has to count.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "def kind():",
        "    raise KeyError",
        "",
        "def go(kind):",
        "    try:",
        "        1 / 0",
        "    except kind():",
        "        kwargs_lens[0].update(theta_E=1.7)",
        "",
        "go(lambda: ZeroDivisionError)",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*block, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_an_annotated_target_that_never_returns_ends_the_block() -> None:
    # The index raises, so the name after it is never reached and the saved array is not the render.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "import contextlib",
        "import os, numpy as np",
        'OUT = os.environ["DLENS_OUTPUT"]',
        "slots = [0]",
        "final = U",
        "",
        "def fail():",
        "    raise KeyError",
        "",
        "with contextlib.suppress(KeyError):",
        "    slots[fail()]: int = 1",
        "    final = image",
        "np.save(OUT, final)",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([render, *block]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_tuple_target_index_that_rebinds_the_new_name_is_unresolved() -> None:
    # The index runs after the name is stored and replaces it with another array.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "import os, numpy as np",
        'OUT = os.environ["DLENS_OUTPUT"]',
        "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)",
        "slots = [0]",
        "",
        "def swap():",
        "    global image",
        "    image = U",
        "    return 0",
        "",
        "image, slots[swap()] = image, 1",
        "np.save(OUT, image)",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([render, *block]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_with_target_that_reads_a_missing_dict_key_never_sets_the_saved_name() -> None:
    # The first index raises KeyError, so the index that sets ``final`` to the render never
    # runs and the array saved is not the image.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "import contextlib",
        "import os, numpy as np",
        'OUT = os.environ["DLENS_OUTPUT"]',
        "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)",
        "slots = {}",
        "final = U",
        "",
        "def fix():",
        "    global final",
        "    final = image",
        "    return 0",
        "",
        "with contextlib.suppress(KeyError):",
        "    with contextlib.nullcontext((1, 2)) as (slots[{}['a']], slots[fix()]):",
        "        pass",
        "np.save(OUT, final)",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([render, *block]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_with_target_that_unpacks_a_scalar_never_sets_the_saved_name() -> None:
    # Unpacking a number raises TypeError before any element binds, so the helper that would
    # set ``final`` to the render never runs.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "import contextlib",
        "import os, numpy as np",
        'OUT = os.environ["DLENS_OUTPUT"]',
        "U = np.arange(numPix * numPix, dtype=np.float64).reshape(numPix, numPix)",
        "slots = {}",
        "final = U",
        "",
        "def fix():",
        "    global final",
        "    final = image",
        "    return 0",
        "",
        "with contextlib.suppress(TypeError):",
        "    with contextlib.nullcontext(5) as (slots[0], slots[fix()]):",
        "        pass",
        "np.save(OUT, final)",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([render, *block]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_for_target_nested_base_that_rebinds_the_lens_list_is_unresolved() -> None:
    # The base of the store is read before the index rebinds the name, so the edit lands in
    # the lens list the base held, not in the fresh list the index leaves behind.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    loop = [
        "kl = kwargs_lens",
        "for kl[(kl := [{}]) and 0]['theta_E'] in [1.7]:",
        "    pass",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*loop, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_nested_target_base_that_rebinds_its_own_name_is_unresolved() -> None:
    # Same order in a plain assignment: the lens the base read is the one the store edits.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "kws = kwargs_lens",
        "kws[(kws := [{}]) and 0]['theta_E'] = 1.7",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*block, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_tuple_target_whose_value_cannot_be_followed_does_not_end_the_block() -> None:
    # Unpacking an unknown value may work, so the statements after it still run and the
    # edit to the lens that follows is still seen.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "import numpy as np",
        "xx, yy = np.meshgrid(np.arange(64), np.arange(64))",
        "kwargs_lens[0]['theta_E'] = 1.7",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*block, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_chained_assignment_shares_one_literal_object_between_its_names() -> None:
    # Python evaluates the right-hand side once: editing the second name edits the lens.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "kwargs_lens = kwargs_true = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        "kwargs_true[0]['theta_E'] = 1.7",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*block, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_parameter_named_like_a_helper_does_not_hide_it_from_another_function() -> None:
    # The parameter shadows the def inside setup only; prepare still calls the module-level
    # rescale, which edits the lens.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "def rescale():",
        "    kwargs_lens[0]['theta_E'] = 1.7",
        "def prepare():",
        "    rescale()",
        "def setup(rescale=True):",
        "    prepare()",
        "setup()",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*block, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_store_that_raises_still_runs_the_enclosing_finally() -> None:
    # The failing store raises KeyError, the finally body edits the lens, and the handler
    # swallows it: the edit still counts.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "slots = {}",
        "try:",
        "    try:",
        "        slots[{}['a']] = 1",
        "    finally:",
        "        kwargs_lens[0]['theta_E'] = 1.7",
        "except KeyError:",
        "    pass",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*block, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


def test_a_script_class_named_nullcontext_does_not_hand_its_argument_over() -> None:
    # Only contextlib's helper hands over its argument; this class enters with a lens of
    # its own, so the with target is not the parameter and the render is not the parameters.
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        "class nullcontext:",
        "    def __init__(self, value):",
        "        pass",
        "    def __enter__(self):",
        "        return [{'theta_E': 1.7, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]",
        "    def __exit__(self, *exc):",
        "        pass",
        "with nullcontext([{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]) as kwargs_lens:",
        "    pass",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join([*block, render]), 1)
    assert code != _IMAGE_MODEL_PROGRAM
    assert not compare_code_to_params(code, _PARAMS).passed


_EDIT_LENS = "kwargs_lens[0]['theta_E'] = 1.7"
_LENS_LIST = "[{'theta_E': %s, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]"


@pytest.mark.parametrize(
    "lines",
    [
        [
            "def tune(callback=None):", "    if callback is None:", "        def callback():",
            f"            {_EDIT_LENS}", "    callback()", "tune()",
        ],
        [
            "def tune(callback=None):", "    class Hooks:", "        def callback(self):", "            pass",
            "    callback()", "def callback():", "    pass", "def edit():", f"    {_EDIT_LENS}", "tune(edit)",
        ],
        [
            "slots = {}", "def edit():", f"    {_EDIT_LENS}", "try:", "    slots[{'b': edit()}['a']] = 1",
            "except KeyError:", "    pass",
        ],
        ["try:", "    try:", "        a, b = 5", "    finally:", f"        {_EDIT_LENS}", "except TypeError:", "    pass"],
        [f"with nullcontext({_LENS_LIST % 1.0}) as kwargs_lens:", "    pass"],
    ],
    ids=[
        "default-callback-def", "method-named-like-a-parameter", "dict-lookup-value-runs", "unpack-number-finally",
        "nullcontext-not-imported",
    ],
)
def test_an_edit_next_to_a_shadowed_or_raising_name_still_counts(lines: list[str]) -> None:
    assert not compare_code_to_params(_insert_before_render("\n".join(lines)), _PARAMS).passed


def test_a_chained_assignment_can_reuse_the_name_it_reads() -> None:
    lines = [f"params = {{'lens': {_LENS_LIST % 1.0}}}", "params = kwargs_lens = params['lens']"]
    comp = compare_code_to_params(_insert_before_render("\n".join(lines)), _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    ("lines", "passes"),
    [
        (["def post(arr):", "    return arr"], True),
        (["def post(arr):", "    return np.zeros_like(arr)"], False),
    ],
    ids=["same-array", "zeros"],
)
def test_a_default_def_named_like_its_parameter_is_the_one_that_runs(lines: list[str], passes: bool) -> None:
    render = "image = image_model.image(kwargs_lens=kwargs_lens, kwargs_source=kwargs_source)"
    block = [
        render, "import os, numpy as np", "def save(arr, post=None):", "    if post is None:",
        *(f"        {line}" for line in lines), '    np.save(os.environ["DLENS_OUTPUT"], post(arr))', "save(image)",
    ]
    code = _IMAGE_MODEL_PROGRAM.replace(render, "\n".join(block), 1)
    assert compare_code_to_params(code, _PARAMS).passed is passes
# --- #699 Part 1b: whole-script builder provenance rules ---


def test_699_try_except_import_error_two_lenstronomy_paths_passes():
    prog = _IMAGE_MODEL_PROGRAM.replace(
        "from lenstronomy.Data.psf import PSF",
        "try:\n"
        "    from lenstronomy.Data.psf import PSF\n"
        "except ImportError:\n"
        "    from lenstronomy.Data.psf_alt import PSF",
    )
    comp = compare_code_to_params(prog, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # Repeated identical import
        (
            "from lenstronomy.Data.psf import PSF",
            "from lenstronomy.Data.psf import PSF\nfrom lenstronomy.Data.psf import PSF",
        ),
        # Same lenstronomy import in both branches
        (
            "from lenstronomy.Data.psf import PSF",
            "if numPix > 0:\n"
            "    from lenstronomy.Data.psf import PSF\n"
            "else:\n"
            "    from lenstronomy.Data.psf import PSF",
        ),
        # import lenstronomy.Data.psf as psf
        (
            "from lenstronomy.Data.psf import PSF",
            "import lenstronomy.Data.psf as psf",
        ),
        # from lenstronomy.Data import psf
        (
            "from lenstronomy.Data.psf import PSF",
            "from lenstronomy.Data import psf",
        ),
        # full dotted lenstronomy.Data.psf.PSF(...)
        (
            "from lenstronomy.Data.psf import PSF",
            "import lenstronomy.Data.psf",
        ),
        # helper parameter named psf next to a plain PSF(...) call
        (
            "numPix = 64",
            "def _describe(psf):\n    return psf\nnumPix = 64",
        ),
    ],
)
def test_699_valid_lenstronomy_builder_provenance_passes(old, new):
    prog = _IMAGE_MODEL_PROGRAM.replace(old, new)
    if new == "import lenstronomy.Data.psf as psf" or new == "from lenstronomy.Data import psf":
        prog = prog.replace("psf_class = PSF(", "psf_class = psf.PSF(")
    elif new == "import lenstronomy.Data.psf":
        prog = prog.replace("psf_class = PSF(", "psf_class = lenstronomy.Data.psf.PSF(")
    comp = compare_code_to_params(prog, _PARAMS)
    assert comp.passed, comp.messages


@pytest.mark.parametrize(
    ("label", "prog"),
    [
        (
            "def LensModel returning subclass",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.LensModel.lens_model import LensModel",
                "from lenstronomy.LensModel.lens_model import LensModel as _RealLM\n"
                "def LensModel(lens_model_list):\n"
                "    class _Sub(_RealLM):\n"
                "        pass\n"
                "    return _Sub(lens_model_list=lens_model_list)",
            ),
        ),
        (
            "LensModel = lambda",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.LensModel.lens_model import LensModel",
                "from lenstronomy.LensModel.lens_model import LensModel as _RealLM\n"
                "LensModel = lambda lens_model_list: _RealLM(lens_model_list=lens_model_list)",
            ),
        ),
        (
            "class LensModel",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.LensModel.lens_model import LensModel",
                "class LensModel:\n"
                "    def __init__(self, lens_model_list):\n"
                "        self.lens_model_list = lens_model_list",
            ),
        ),
        (
            "LensModel = _ns.LensModel",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.LensModel.lens_model import LensModel",
                "import mylib as _ns\nLensModel = _ns.LensModel",
            ),
        ),
        (
            "def PSF",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.Data.psf import PSF",
                "def PSF(psf_type='NONE', fwhm=None, pixel_size=None):\n"
                "    return (psf_type, fwhm, pixel_size)",
            ),
        ),
        (
            "class sim_util staticmethod data_configure_simple",
            _IMAGE_MODEL_PROGRAM.replace(
                "import lenstronomy.Util.simulation_util as sim_util",
                "class sim_util:\n"
                "    @staticmethod\n"
                "    def data_configure_simple(numPix, deltaPix, exposure_time=None, background_rms=None):\n"
                "        return {'numPix': numPix, 'deltaPix': deltaPix, "
                "'exposure_time': exposure_time, 'background_rms': background_rms}",
            ),
        ),
        (
            "from mylib import PSF",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.Data.psf import PSF",
                "from mylib import PSF",
            ),
        ),
        (
            "import mylib as sim_util",
            _IMAGE_MODEL_PROGRAM.replace(
                "import lenstronomy.Util.simulation_util as sim_util",
                "import mylib as sim_util",
            ),
        ),
        (
            "mylib.PSF",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.Data.psf import PSF",
                "import mylib",
            ).replace("psf_class = PSF(", "psf_class = mylib.PSF("),
        ),
        (
            "for target PSF",
            _insert_before(
                _IMAGE_MODEL_PROGRAM,
                "numPix = 64",
                "for PSF in [PSF]:\n    pass",
            ),
        ),
        (
            "with target PSF",
            _insert_before(
                _IMAGE_MODEL_PROGRAM,
                "numPix = 64",
                "with ctx() as PSF:\n    pass",
            ),
        ),
        (
            "except target PSF",
            _insert_before(
                _IMAGE_MODEL_PROGRAM,
                "numPix = 64",
                "try:\n    pass\nexcept Exception as PSF:\n    pass",
            ),
        ),
        (
            "match target PSF",
            _insert_before(
                _IMAGE_MODEL_PROGRAM,
                "numPix = 64",
                "match 1:\n    case PSF:\n        pass",
            ),
        ),
        (
            "walrus target PSF",
            _insert_before(
                _IMAGE_MODEL_PROGRAM,
                "numPix = 64",
                "if (PSF := None):\n    pass",
            ),
        ),
        (
            "del PSF",
            _insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, "del PSF"),
        ),
        (
            "global PSF rebound in helper",
            _insert_before(
                _IMAGE_MODEL_PROGRAM,
                "numPix = 64",
                "def _rebind_psf():\n    global PSF\n    PSF = None\n_rebind_psf()",
            ),
        ),
        (
            "mods[0].LensModel",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.LensModel.lens_model import LensModel",
                "import lenstronomy.LensModel.lens_model as _lm_mod\nmods = [_lm_mod]",
            ).replace(
                "lens_model_class=LensModel(",
                "lens_model_class=mods[0].LensModel(",
            ),
        ),
        (
            "from .lenstronomy import PSF",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.Data.psf import PSF",
                "from .lenstronomy.Data.psf import PSF",
            ),
        ),
        (
            "from lenstronomy_ext import PSF",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.Data.psf import PSF",
                "from lenstronomy_ext.Data.psf import PSF",
            ),
        ),
        (
            "another lenstronomy class imported as PSF",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.Data.psf import PSF",
                "from lenstronomy.Data.imaging_data import ImageData as PSF",
            ),
        ),
        (
            "nested shadowed builder call inside ImageData kwargs (_build)",
            _IMAGE_MODEL_PROGRAM.replace(
                "import lenstronomy.Util.simulation_util as sim_util",
                "class sim_util:\n"
                "    @staticmethod\n"
                "    def data_configure_simple(numPix, deltaPix, exposure_time=None, background_rms=None):\n"
                "        return {'numPix': numPix, 'deltaPix': deltaPix, "
                "'exposure_time': exposure_time, 'background_rms': background_rms}",
            ).replace(
                "kwargs_data = sim_util.data_configure_simple(numPix, deltaPix, "
                "exposure_time=5400.0, background_rms=0.01)\n"
                "data_class = ImageData(**kwargs_data)",
                "data_class = ImageData(**sim_util.data_configure_simple(numPix, deltaPix, "
                "exposure_time=5400.0, background_rms=0.01))",
            ),
        ),
        (
            "nested shadowed PSF call inside ImageModel args (_build)",
            _IMAGE_MODEL_PROGRAM.replace(
                "from lenstronomy.Data.psf import PSF",
                "def PSF(psf_type='NONE', fwhm=None, pixel_size=None):\n"
                "    return (psf_type, fwhm, pixel_size)",
            ).replace(
                "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)\n",
                "",
            ).replace(
                "image_model = ImageModel(data_class, psf_class,",
                "image_model = ImageModel(data_class, "
                "PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix),",
            ),
        ),
    ],
)
def test_699_unproven_builder_call_fails(label, prog):
    comp = compare_code_to_params(prog, _PARAMS)
    assert not comp.passed, f"{label} unexpectedly passed"


_PSF_LINE = "psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.15, pixel_size=deltaPix)"
_PSF_IMPORT = "from lenstronomy.Data.psf import PSF"
_IM_IMPORT = "from lenstronomy.ImSim.image_model import ImageModel"
_MODEL = _IMAGE_MODEL_PROGRAM[
    _IMAGE_MODEL_PROGRAM.index("image_model = ImageModel(") : _IMAGE_MODEL_PROGRAM.index(_RENDER)
]
_LENS_AND_SOURCE = (
    "lens_model = LensModel(lens_model_list=lens_model_list)\n"
    "source_model = LightModel(light_model_list=source_model_list)\n"
)


@pytest.mark.parametrize(
    ("replacements", "render"),
    [
        # A foreign builder must not leave the script's correct, unused lenstronomy objects as "the only ones".
        ([(_IM_IMPORT, "from mylib import ImageModel"), (_MODEL, _LENS_AND_SOURCE)],
         "image_model = ImageModel('HST')\nimage = image_model.simulate()"),
        ([(_IM_IMPORT + "\n", "import mylib\n"), (_MODEL, _LENS_AND_SOURCE)],
         "other = mylib.PSF(psf_type='GAUSSIAN', fwhm=0.6)\nimage = mylib.render(other)"),
        ([(_IM_IMPORT, "from mylib import render"), (_MODEL, _LENS_AND_SOURCE.split("\n")[1] + "\n"),
          ("from lenstronomy.LensModel.lens_model import LensModel", "from mylib import LensModel")],
         "image = render(LensModel(['SIS']))"),
        # A foreign builder in a default argument.
        ([(_PSF_IMPORT, "from mylib import PSF"), (_PSF_LINE + "\n", ""), (_MODEL, "")],
         "def render(psf_class=" + _PSF_LINE[len("psf_class = "):] + "):\n"
         + "".join("    " + line + "\n" for line in _MODEL.splitlines())
         + "    return " + _RENDER[len("image = "):] + "\nimage = render()"),
        # A builder name that only another module's star import can bind.
        ([("import sys\n", "import sys\nfrom mylib import *\n"), (_PSF_IMPORT + "\n", "")], _RENDER),
    ],
    ids=[
        "own-image-model", "own-psf-unused-real-one", "own-lens-model-no-image-model", "own-psf-as-default",
        "own-psf-from-star-import",
    ],
)
def test_699_foreign_builder_leaves_the_component_unresolved(replacements, render):
    prog = _IMAGE_MODEL_PROGRAM.replace(_RENDER, render)
    for old, new in replacements:
        assert old in prog
        prog = prog.replace(old, new)
    assert not compare_code_to_params(prog, _PARAMS).passed


def _recursion(at_the_end: str, again: str = "r(n - 1)", declare: str = "") -> str:
    """``def r(n)``, which reaches ``at_the_end`` by calling itself: the check stops following it before that."""
    return (
        f"def r(n):\n{declare}"
        "    if n == 0:\n" + "".join(f"        {line}\n" for line in at_the_end.splitlines()) + f"    else:\n        {again}\n"
    )


def _call_chain(at_the_end: str) -> str:
    """``f0()`` reaches ``at_the_end`` after more calls than the check follows."""
    calls = "".join(f"def f{i}():\n    f{i + 1}()\n" for i in range(22))
    return calls + "def f22():\n" + "".join(f"    {line}\n" for line in at_the_end.splitlines())


_EDIT_DEF = f"def edit():\n    {_CHANGE}\n"
_BIND_TWEAK = f"def tweak():\n    {_CHANGE}"


@pytest.mark.parametrize(
    "snippet",
    [
        # the function calls itself through a name the check doesn't follow as a direct call
        _recursion(_CHANGE, "h(n - 1)") + f"h = r\n{_FRESH}\nr(1)",
        "def apply(fn, *a):\n    return fn(*a)\n" + _recursion(_CHANGE, "apply(r, n - 1)") + "r(1)",
        _recursion(_CHANGE, "list(map(r, [n - 1]))") + "r(1)",
        _recursion(_CHANGE, "T['r'](n - 1)") + f"T = {{'r': r}}\n{_FRESH}\nr(1)",
        # each round hands the list on to the next one
        "x = y = None\ndef r(n):\n    global x, y\n    if n == 0:\n        y[0]['theta_E'] = 9.9\n"
        "    elif n == 1:\n        y = x\n        list(map(r, [0]))\n"
        "    else:\n        x = kwargs_lens\n        list(map(r, [1]))\n"
        "x = [{}]\ny = [{}]\nr(2)",
        # the skipped code leaves a function behind, which runs after kwargs_lens is a new list
        "def tweak():\n    pass\n" + _recursion(_BIND_TWEAK, declare="    global tweak\n") + f"r(1)\n{_FRESH}\ntweak()",
        _call_chain(f"global tweak\n{_BIND_TWEAK}") + f"f0()\n{_FRESH}\ntweak()",
        f"hooks = []\n{_EDIT_DEF}" + _recursion("hooks.append(edit)") + f"r(1)\n{_FRESH}\nhooks[0]()",
        "hooks = []\n" + _recursion("hooks.append(lambda: kwargs_lens[0].update(theta_E=9.9))")
        + f"r(1)\n{_FRESH}\nhooks[0]()",
        # the skipped code calls a function that was stored earlier
        f"{_EDIT_DEF}T = {{'edit': edit}}\n" + _recursion("T['edit']()") + f"{_FRESH}\nr(1)",
        # it raises after replacing the list: the handler starts from the replaced one
        "def r(n):\n    global kwargs_lens\n    if n == 0:\n"
        f"        kwargs_lens = {_BAD_KL}\n        raise ValueError\n"
        f"    try:\n        r(n - 1)\n        {_FRESH}\n    except ValueError:\n        pass\nr(1)",
    ],
)
def test_969_edit_in_skipped_code_is_unresolved(snippet):
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
    assert comp.unresolved and all(field.startswith("kwargs_lens") for field in comp.unresolved), comp.unresolved


_BAD_RENDER_ARGS = f"(kwargs_lens={_BAD_KL}, kwargs_source=kwargs_source)"
_GLOBAL_IMAGE = "    global image\n"


@pytest.mark.parametrize(
    "after",
    [
        _recursion(f"image = {_BAD_IMAGE}", declare=_GLOBAL_IMAGE) + "r(1)",
        _call_chain(f"global image\nimage = {_BAD_IMAGE}") + "f0()",
        _recursion(f"image = getattr(image_model, 'image'){_BAD_RENDER_ARGS}", declare=_GLOBAL_IMAGE) + "r(1)",
        # the model is built in the skipped code, or handed to it
        _recursion(
            "model = ImageModel(data_class, psf_class, lens_model_class=LensModel(['SIE']),\n"
            "                   source_model_class=LightModel(['SERSIC_ELLIPSE']))\n"
            f"image = model.image{_BAD_RENDER_ARGS}",
            declare=_GLOBAL_IMAGE,
        )
        + "r(1)",
        # a function returns the model, so the check no longer knows that shared is one
        "def same(m):\n    return m\nshared = same(image_model)\n"
        + _recursion(f"draw = shared.image\nimage = draw{_BAD_RENDER_ARGS}", declare=_GLOBAL_IMAGE)
        + "r(1)",
        "def r(n, model):\n    global image\n    if n == 0:\n"
        f"        image = getattr(model, 'image'){_BAD_RENDER_ARGS}\n"
        "    else:\n        r(n - 1, model)\nr(1, image_model)",
    ],
)
def test_969_render_in_skipped_code_is_unresolved(after):
    comp = compare_code_to_params(_with_render(f"{_RENDER}\n{after}"), _PARAMS)
    assert not comp.passed
    assert not comp.diverged
    # nothing about the last render is known, not only the lens
    assert {"kwargs_lens", "kwargs_source", "numPix", "psf_type"} <= set(comp.unresolved), comp.unresolved


def test_969_correct_render_in_skipped_code_is_unresolved():
    # The image is right. But the check doesn't follow the second round of walk(), so it can't
    # prove that: unresolved is the intended answer.
    after = (
        "def walk(n):\n    global image\n    if n <= 0:\n"
        f"        image = image_model.image(kwargs_lens={_GOOD_KL}, kwargs_source=kwargs_source)\n"
        "    else:\n        [walk(k) for k in [n - 1]]\nwalk(4)"
    )
    comp = compare_code_to_params(_with_render(f"{_RENDER}\n{after}"), _PARAMS)
    assert not comp.passed
    assert not comp.diverged
    assert {"kwargs_lens", "kwargs_source"} <= set(comp.unresolved), comp.unresolved


@pytest.mark.parametrize(
    "render",
    [
        "def fact(n):\n    return 1 if n < 2 else n * fact(n - 1)\nprint(fact(5))\n" + _RENDER,
        _call_chain("return 3") + f"f0()\n{_RENDER}\nf0()",
        # recursion that reads kwargs_lens without a direct call to itself
        _recursion("print(kwargs_lens[0]['theta_E'])", "list(map(r, [n - 1]))") + f"r(2)\n{_RENDER}",
        _recursion("print(numPix)", "h(n - 1)") + f"h = r\nr(2)\n{_RENDER}",
        "log = []\n" + _recursion("log.append(n)", "T['r'](n - 1)") + f"T = {{'r': r}}\nr(2)\n{_RENDER}\nprint(log)",
        # recursion after the render that only reads the image
        f"{_RENDER}\n" + _recursion("print(image.shape)", "[r(k) for k in [n - 1]]") + "r(2)",
        "class Figure:\n    pass\n" + _recursion("Figure.image = 'lens.png'") + f"{_RENDER}\nr(1)",
        # the edit is on a list that a new one replaces before the render
        _recursion(_CHANGE, "list(map(r, [n - 1]))") + f"r(1)\n{_FRESH}\n{_RENDER}",
    ],
)
def test_969_ordinary_recursion_still_passes(render):
    comp = compare_code_to_params(_with_render(render), _PARAMS)
    assert comp.passed, comp.messages


_CUTS = {
    "recursion": _recursion("print(n)") + "r(2)\n",
    "map": _recursion("print(n)", "list(map(r, [n - 1]))") + "r(2)\n",
}


@pytest.mark.parametrize("cut", _CUTS.values(), ids=_CUTS)
def test_969_helper_that_renders_after_skipped_code_is_still_seen(cut):
    """A cut walks every stored function once. That must not hide what one of them renders later."""
    plot = (
        f"other = {_BAD_KL}\nclass Plot:\n    def draw(self):\n"
        "        return image_model.image(kwargs_lens=other, kwargs_source=kwargs_source)\nplot = Plot()\n"
    )
    code = _insert_before(_IMAGE_MODEL_PROGRAM, "image_model = ImageModel(", plot)
    code = _insert_before(code, _RENDER_LINE, cut) + "\nimage = plot.draw()\n"
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize(
    ("lens", "passes"), [(_BAD_KL, False), ("kwargs_lens", True)], ids=["wrong-lens", "right-lens"]
)
@pytest.mark.parametrize("again", ["r(n - 1)", "list(map(r, [n - 1]))"], ids=["recursion", "map"])
def test_969_function_left_behind_by_skipped_code_is_walked_at_each_use(again, lens, passes):
    """Only the skipped code stores draw, so its walk at json.dumps() doesn't count for the later call."""
    before = (
        f"def draw():\n    return image_model.image(kwargs_lens={lens}, kwargs_source=kwargs_source)\n"
        "hooks = []\n" + _recursion("hooks.append(draw)", again) + "r(1)\n"
    )
    code = _insert_before(_IMAGE_MODEL_PROGRAM, "numPix = 64", before)
    code = _insert_before(code, _RENDER_LINE, "import json\njson.dumps([1])\n") + "\nview = draw\nimage = view()\n"
    assert compare_code_to_params(code, _PARAMS).passed is passes


def test_969_function_left_behind_is_not_mistaken_for_an_older_one_with_its_name():
    """The first draw was stored before the cut. The second one, which renders, is still a new function."""
    before = (
        "def draw():\n    pass\nold = draw\n"
        f"def draw():\n    return image_model.image(kwargs_lens={_BAD_KL}, kwargs_source=kwargs_source)\n"
        "hooks = []\n" + _recursion("hooks.append(draw)") + "r(1)\n"
    )
    code = _insert_before(_IMAGE_MODEL_PROGRAM, "numPix = 64", before)
    code = _insert_before(code, _RENDER_LINE, "import json\njson.dumps([1])\n") + "\nview = draw\nimage = view()\n"
    assert not compare_code_to_params(code, _PARAMS).passed


@pytest.mark.parametrize(
    "use",
    [
        "def note():\n    cfg.update(seen=1)\nhooks = [note]\ncfg = {'debug': False}\n" + _CUTS["recursion"],
        _recursion("cfg.update(seen=1)", "list(map(r, [n - 1]))") + "r(1)\n",
        _recursion("cfg.update(seen=1)\nraise ValueError", "list(map(r, [n - 1]))")
        + "try:\n    r(1)\nexcept ValueError:\n    pass\n",
    ],
    ids=["stored-function", "last-round", "last-round-raises"],
)
def test_969_setting_made_unknown_by_skipped_code_keeps_the_helper(use):
    """A branch that never runs must not hide the helper that edits the lens."""
    snippet = (
        f"cfg = {{'debug': False}}\ndef tweak():\n    {_CHANGE}\n{use}"
        "if cfg['debug']:\n    def tweak():\n        pass\ntweak()"
    )
    comp = compare_code_to_params(_insert_before(_IMAGE_MODEL_PROGRAM, _RENDER_LINE, snippet), _PARAMS)
    assert not comp.passed
