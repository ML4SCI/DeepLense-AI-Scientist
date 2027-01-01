# agents/_two_stage_codegen.py
"""Two-stage simulation path: NL -> parameters -> validate -> code generation.

Michael/Lucca's proposed design (meeting 2026-08-01): validating generated
physics code is a trust problem, but validating the *parameters* against known
physical distributions is tractable and deterministic.

This module COMPOSES the existing pieces — ``ParamExtractionAgent`` (stage 1),
the deterministic ``validate_parameters`` tool, and the UNCHANGED
``SimulationCodegenAgent`` (stage 2) — so the direct NL->code path stays intact
and remains the default (the 168-run grounding ablation depends on its exact
behavior). Select this path explicitly (``TwoStageSimulationAgent`` /
``--two-stage`` in the demo script).
"""

from __future__ import annotations

from typing import Optional

from dlens.agents._param_extraction import ParamExtractionAgent
from dlens.agents._simulation_codegen import SimulationCodegenAgent
from dlens.schemas._codegen import SimSpec
from dlens.schemas._lens_params import (
    CodegenPassRecord,
    LensParameterSet,
    ParamValidationResult,
    TwoStageResult,
)
from dlens.schemas._simulation import SubstructureType
from dlens.tools._code_param_check import compare_code_to_params
from dlens.tools._param_validator import ValidationRanges, validate_parameters


def params_to_codegen_notes(params: LensParameterSet) -> str:
    """Render validated parameters as binding constraints for the codegen stage.

    This is the clean seam for Michael's ground-truth data: his NL->lenstronomy
    input dictionaries land as ``LensParameterSet`` fixtures and flow through
    here unchanged.
    """
    return (
        "Use EXACTLY this validated lenstronomy 1.9.2 parameter set — do not "
        "re-derive or alter any value:\n"
        + params.model_dump_json(indent=2, exclude_none=True)
    )


_MAX_NOTE_MESSAGE_CHARS = 300


def _caller_notes_section(caller_notes: str) -> str:
    if not caller_notes:
        return ""
    return (
        "\n\nAdditional caller notes (the validated parameter values above "
        "take precedence if these notes disagree):\n"
        + caller_notes
    )


def _limit_note_message(message: str) -> str:
    if len(message) <= _MAX_NOTE_MESSAGE_CHARS:
        return message
    overflow = len(message) - _MAX_NOTE_MESSAGE_CHARS
    return f"{message[:_MAX_NOTE_MESSAGE_CHARS]}... [truncated {overflow} characters]"


def _unsupported_reason(substructure: SubstructureType) -> str:
    return (
        f"The request asks for {substructure.value!r} substructure, which the two-stage path "
        "doesn't support yet. DataSimulationAgent and the direct path "
        "(SimulationCodegenAgent) can render it."
    )


class TwoStageSimulationAgent:
    """Extract -> validate (deterministic, bounded retries) -> generate code.

    A request for substructure stops before the code stage, with ``ok=False`` and
    the reason in ``unsupported_reason``.
    """

    def __init__(
        self,
        *,
        extractor: Optional[ParamExtractionAgent] = None,
        codegen: Optional[SimulationCodegenAgent] = None,
        ranges: Optional[ValidationRanges] = None,
        max_extraction_retries: int = 3,
        max_codegen_passes: int = 2,
    ) -> None:
        if (
            isinstance(max_extraction_retries, bool)
            or not isinstance(max_extraction_retries, int)
            or max_extraction_retries < 0
        ):
            raise ValueError(
                f"max_extraction_retries must be a non-negative integer, "
                f"got {max_extraction_retries!r}"
            )
        if (
            isinstance(max_codegen_passes, bool)
            or not isinstance(max_codegen_passes, int)
            or max_codegen_passes < 1
        ):
            raise ValueError(
                f"max_codegen_passes must be an integer >= 1, "
                f"got {max_codegen_passes!r}"
            )
        self.extractor = extractor or ParamExtractionAgent()
        self.codegen = codegen or SimulationCodegenAgent()
        self.ranges = ranges
        self.max_extraction_retries = max_extraction_retries
        # Outer passes: a pass whose script diverges from the validated
        # parameters (AST diff) is regenerated with the specific divergences.
        self.max_codegen_passes = max_codegen_passes

    async def run(self, spec: SimSpec) -> TwoStageResult:
        query = spec.description
        if spec.notes:
            query += f"\n\nConstraints: {spec.notes}"

        last_error: str | None = None
        reasoning = ""
        params: LensParameterSet | None = None
        validation = ParamValidationResult(passed=False, messages=["no attempt made"])
        for attempt in range(1, self.max_extraction_retries + 1):
            extracted = (await self.extractor.extract(query, last_error=last_error)).output
            params, reasoning = extracted.params, extracted.reasoning
            validation = validate_parameters(params, self.ranges)
            if extracted.substructure is not SubstructureType.NO_SUBSTRUCTURE:
                # The set has no place for the recipe's subhalos or vortex, so the code check
                # rejects a script that renders them (#1262). No retry: its feedback asks the
                # extractor for a fix, and the easiest one is to drop the substructure.
                return TwoStageResult(
                    reasoning=reasoning, spec=spec, params=params,
                    param_validation=validation, extraction_attempts=attempt,
                    codegen=None, ok=False,
                    unsupported_reason=_unsupported_reason(extracted.substructure),
                )
            if validation.passed:
                break
            last_error = "\n".join(validation.messages)
        else:
            return TwoStageResult(
                reasoning=reasoning, spec=spec, params=params,
                param_validation=validation, extraction_attempts=self.max_extraction_retries,
                codegen=None, ok=False,
            )

        # Codegen + verification loop: the sandbox proves the script runs; the
        # AST diff proves it used the validated parameters. Divergence triggers
        # a fresh pass carrying the exact per-field feedback (bounded).
        base_notes = params_to_codegen_notes(params)
        caller_notes = _caller_notes_section(spec.notes)
        # The AST diff only reads numPix from the script; the sandbox check must
        # confirm that the saved image actually has that size.
        num_pix = params.kwargs_data.numPix
        notes = base_notes + caller_notes
        codegen_result = None
        comparison = None
        # Every pass is recorded, accepted or not: a rejected program is the
        # evidence that L3 does something L1 does not, so it must survive the run.
        pass_log: list[CodegenPassRecord] = []
        for cpass in range(1, self.max_codegen_passes + 1):
            codegen_spec = SimSpec(description=spec.description, notes=notes)
            codegen_result = await self.codegen.generate_and_validate(
                codegen_spec, expected_shape=(num_pix, num_pix)
            )
            record = CodegenPassRecord(
                pass_index=cpass,
                code=codegen_result.code,
                sandbox_passed=codegen_result.validation.passed,
                sandbox_message=codegen_result.validation.message,
                image_shape=(list(codegen_result.validation.image_shape)
                             if codegen_result.validation.image_shape else None),
                codegen_attempts=codegen_result.attempts,
            )
            if not codegen_result.ok:
                # The final script did not reach L3; keep prior comparisons only in the pass log.
                comparison = None
                pass_log.append(record)
                break
            comparison = compare_code_to_params(codegen_result.code, params)
            record.comparison = comparison
            record.accepted = comparison.passed
            pass_log.append(record)
            if comparison.passed:
                break
            notes = (
                base_notes
                + "\n\nThe previous script did not verifiably use the validated "
                "parameters:\n- "
                + "\n- ".join(_limit_note_message(m) for m in comparison.messages)
                + "\nRewrite the script using the validated values as literals."
                + caller_notes
            )
        return TwoStageResult(
            reasoning=reasoning, spec=spec, params=params,
            param_validation=validation, extraction_attempts=attempt,
            codegen=codegen_result, code_param_comparison=comparison,
            codegen_passes=cpass, codegen_pass_log=pass_log,
            ok=bool(codegen_result.ok and comparison is not None and comparison.passed),
        )
