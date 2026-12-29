# agents/_simulation_codegen.py
"""SimulationCodegenAgent — the V2 dedicated data-simulation agent (code generation).

Turns a natural-language physics spec into a lenstronomy script, runs it in a
sandbox, validates that it produced a sane lensing image, and retries on failure.
This is the "describe the physics -> agent writes lens simulation code -> validate"
workflow agreed on 2026-07-11; the validated code is what gets handed to Michael.
"""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import asdict
from typing import Any, Optional

import numpy as np
from pydantic import Field

from dlens.agents._base import BaseAgentConfig, DLensBaseAgent, OutputSchema
from dlens.agents._models import OpenAIModel
from dlens.prompts._codegen import CODEGEN_SYSTEM_PROMPT, CODEGEN_SYSTEM_PROMPT_UNGROUNDED
from dlens.schemas._codegen import CodegenResult, SimSpec, ValidationResult
from dlens.tools._sandbox import ExecResult, Sandbox, _validate_timeout, get_sandbox

# Code generation needs a capable model; local Ollama models hallucinate here.
# gpt-5.2 matches the paper protocol and works on chat completions (the Responses
# API is only required for the gpt-5.6 family).
DEFAULT_CODEGEN_MODEL = "gpt-5.2"

_MAX_FEEDBACK_OUTPUT_CHARS = 2000
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\[[0-?]*+[ -/]*+(?:[@-~]|(?![\x40-\x7e]))"
    r"|\x1b\][^\x07\x1b\x9c\n]*+(?=\x07|\x1b\\|\x9c|\x1b|\n|\Z)"
    r"|\x1b[PX^_][^\x07\x1b\x9c\n]*+(?=\x1b\\|\x07|\x9c|\x1b|\n|\Z)"
    r"|\x9b[0-?]*+[ -/]*+(?:[@-~]|(?![\x40-\x7e]))"
    r"|\x9d[^\x07\x1b\x9c\n]*+(?=\x07|\x9c|\x1b|\n|\Z)"
    r"|\x1b[ -/]*+[0-~]"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _clean_program_output(text: str) -> str:
    return _CONTROL_CHARS_RE.sub("", _ANSI_ESCAPE_RE.sub("", text))


class GeneratedProgram(OutputSchema):
    """The agent's typed output: a runnable lenstronomy script."""

    code: str = Field(description="A self-contained, runnable lenstronomy script.")


def _provenance_dict(result: ExecResult) -> dict[str, object] | None:
    prov = result.provenance
    return asdict(prov) if prov else None


def _check_requested_size(
    arr: np.ndarray,
    expected_shape: tuple[int, int] | None,
    *,
    allow_stack: bool,
    expected_count: int | None,
) -> tuple[bool, str]:
    """Compare ``arr.shape`` against optional count and ``(H, W)`` constraints."""
    if not allow_stack:
        target = tuple(expected_shape)
        return tuple(arr.shape) == target, f"expected shape {target}"

    if expected_shape is not None and expected_count is not None:
        target = (expected_count, *expected_shape)
        return arr.ndim == 3 and arr.shape == target, f"expected shape {target}"
    if expected_shape is not None:
        hw = tuple(expected_shape)
        return arr.ndim == 3 and arr.shape[1:] == hw, f"expected shape (N, {hw[0]}, {hw[1]})"
    return arr.ndim == 3 and arr.shape[0] == expected_count, f"expected shape ({expected_count}, H, W)"


def validate_output(
    result: ExecResult,
    expected_shape: tuple[int, int] | None = None,
    *,
    allow_stack: bool = False,
    expected_count: int | None = None,
) -> ValidationResult:
    """Validate a sandbox run: did it produce a finite, non-trivial image (or stack)?

    By default (``allow_stack=False``), requires a 2-D array and checks
    ``checks["is_2d"]``. When ``allow_stack=True``, requires a 3-D
    ``(N, H, W)`` stack (``N >= 1``), checks ``checks["is_3d_stack"]``, and
    verifies every slice in the stack is non-trivial.

    When ``expected_shape`` is given, the produced image (or each slice in a
    stack) must match ``(H, W)`` exactly. When ``expected_count`` is given
    (only valid with ``allow_stack=True``), ``N`` must match it exactly.

    Carries ``result.provenance`` (sandbox image ID + baked-in version labels)
    into the returned ``ValidationResult`` so eval scripts can persist it.
    """
    if expected_count is not None:
        if not allow_stack:
            raise ValueError("expected_count requires allow_stack=True")
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 1:
            raise ValueError(
                f"expected_count must be a positive integer, got {expected_count!r}"
            )

    provenance = _provenance_dict(result)
    shape_check_key = "is_3d_stack" if allow_stack else "is_2d"
    check_size = expected_shape is not None or expected_count is not None
    checks = {
        "ran": result.ok,
        "produced_output": result.output is not None,
        shape_check_key: False,
        "finite": False,
        "non_trivial": False,
    }
    if check_size:
        checks["matches_requested_size"] = False
    if result.output is None:
        if result.ok:
            msg = result.error or "script ran (exit 0) but wrote no output to the DLENS_OUTPUT path"
        else:
            msg = result.error or "process failed before producing output"
        return ValidationResult(
            passed=False, checks=checks, message=msg, provenance=provenance,
        )
    try:
        arr = np.load(io.BytesIO(result.output), allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - report any load failure
        return ValidationResult(
            passed=False, checks=checks, message=f"output not loadable: {exc}",
            provenance=provenance,
        )

    if not isinstance(arr, np.ndarray):
        close = getattr(arr, "close", None)
        if callable(close):
            close()
        return ValidationResult(
            passed=False,
            checks=checks,
            message=f"output must be a single .npy array, got {type(arr).__name__}",
            provenance=provenance,
        )

    checks[shape_check_key] = (
        arr.ndim == 3 and all(dim >= 1 for dim in arr.shape)
        if allow_stack
        else arr.ndim == 2
    )
    image_shape = tuple(int(x) for x in arr.shape)
    # Check dtype kind before value checks: np.isfinite accepts bool/timedelta/complex,
    # and float() casts complex scalars with a warning instead of raising TypeError.
    if arr.dtype.kind not in ("i", "u", "f"):
        return ValidationResult(
            passed=False,
            checks=checks,
            image_shape=image_shape,
            message=f"unsupported output dtype {arr.dtype}: expected integer or floating array",
            provenance=provenance,
        )

    checks["finite"] = bool(np.all(np.isfinite(arr)))
    if allow_stack and arr.ndim == 3 and arr.size > 0:
        flat = arr.reshape(arr.shape[0], -1)
        checks["non_trivial"] = bool(np.all(flat.max(axis=1) > flat.min(axis=1)))
    else:
        checks["non_trivial"] = bool(arr.size > 0 and np.max(arr) > np.min(arr))
    size_feedback = ""
    if check_size:
        size_ok, size_feedback = _check_requested_size(
            arr, expected_shape, allow_stack=allow_stack, expected_count=expected_count
        )
        checks["matches_requested_size"] = size_ok
    passed = result.ok and all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    if "matches_requested_size" in failed:
        # The message is the retry feedback, so say which size was wanted.
        failed[failed.index("matches_requested_size")] = (
            f"matches_requested_size ({size_feedback}, got {image_shape})"
        )
    return ValidationResult(
        passed=passed,
        checks=checks,
        image_shape=image_shape,
        message="ok" if passed else "failed checks: " + ", ".join(failed),
        provenance=provenance,
    )


class SimulationCodegenAgent(DLensBaseAgent):
    """Generates and validates lenstronomy code from a natural-language spec."""

    def __init__(
        self,
        *,
        model: Any | None = None,
        sandbox: Optional[Sandbox] = None,
        config: BaseAgentConfig | None = None,
        max_retries: int = 3,
        timeout: float = 120.0,
        grounded: bool = True,
        debug: bool = False,
        retries: int = 2,
    ) -> None:
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 1
        ):
            raise ValueError(f"max_retries must be an integer >= 1, got {max_retries!r}")
        # Fail before any model call is paid for, not when the sandbox first runs.
        _validate_timeout(timeout)
        if config is None:
            config = BaseAgentConfig(
                name="SimulationCodegenAgent",
                description=(
                    "Generates and validates lenstronomy simulation code from a "
                    "natural-language physics specification."
                ),
                custom_system_prompt=(CODEGEN_SYSTEM_PROMPT if grounded
                                      else CODEGEN_SYSTEM_PROMPT_UNGROUNDED),
                model=model or OpenAIModel(model_name=DEFAULT_CODEGEN_MODEL),
                debug=debug,
            )
        elif model is not None:
            config = config.model_copy(update={"model": model})

        super().__init__(config=config, output_type=GeneratedProgram, retries=retries)
        # Default to the real (Docker) sandbox; tests inject LocalSandbox.
        self.sandbox = sandbox or get_sandbox("docker")
        self.max_retries = max_retries
        self.timeout = timeout

    async def generate(self, spec: SimSpec, *, last_error: str | None = None):
        """One generation pass (returns the raw run result; .output is GeneratedProgram)."""
        query = spec.description
        if spec.notes:
            query += f"\n\nConstraints: {spec.notes}"
        if last_error:
            query += f"\n\nThe previous attempt failed validation:\n{last_error}\nFix the code."
        return await self.arun(query)

    async def generate_and_validate(
        self, spec: SimSpec, *, expected_shape: tuple[int, int] | None = None
    ) -> CodegenResult:
        """Generate -> run in sandbox -> validate, retrying up to ``max_retries``.

        ``expected_shape`` (when the request pins an image size) is enforced by the
        validation harness and included in the retry feedback.

        The sandbox runs in a worker thread, which can't be stopped from outside: if
        the caller cancels, the script still runs until it ends or reaches the sandbox
        timeout, and ``asyncio.run()`` waits for it.
        """
        last_error: str | None = None
        code = ""
        reasoning = ""
        validation = ValidationResult(passed=False, message="no attempt made")
        for attempt in range(1, self.max_retries + 1):
            program = (await self.generate(spec, last_error=last_error)).output
            code, reasoning = program.code, program.reasoning
            exec_result = await asyncio.to_thread(
                self.sandbox.run, code, timeout=self.timeout
            )
            validation = validate_output(exec_result, expected_shape=expected_shape)
            if validation.passed:
                return CodegenResult(
                    reasoning=reasoning, spec=spec, code=code, ok=True,
                    attempts=attempt, validation=validation,
                    provenance=validation.provenance,
                )
            raw_output = exec_result.stderr or exec_result.error or ""
            cleaned_output = _clean_program_output(raw_output)
            message = _clean_program_output(validation.message)
            if cleaned_output:
                label = "program stderr" if exec_result.stderr else "program error"
                tail = cleaned_output[-_MAX_FEEDBACK_OUTPUT_CHARS:]
                if len(cleaned_output) > _MAX_FEEDBACK_OUTPUT_CHARS:
                    header = f"--- {label} (last {_MAX_FEEDBACK_OUTPUT_CHARS} characters) ---"
                else:
                    header = f"--- {label} ---"
                separator = "" if tail.endswith("\n") else "\n"
                block = f"{header}\n{tail}{separator}--- end of {label} ---"
                last_error = f"{message}\n{block}"
            else:
                last_error = message
        return CodegenResult(
            reasoning=reasoning, spec=spec, code=code, ok=False,
            attempts=self.max_retries, validation=validation,
            provenance=validation.provenance,
        )
