"""Compare code-generation models on the V2 simulation agent's real workflow.

For each model and each synthetic prompt, drives the agent's own primitives —
generate (LLM) -> run (sandbox) -> validate — recording per-attempt metrics:
structured-output (schema) success, syntactic validity (ast.parse), clean
execution, image validation, retries, and latency. Real LLM calls + real
execution; nothing mocked.

Usage:
    OPENAI_API_KEY=... uv run python scripts/model_comparison_eval.py \
        --models gpt-5.2,gpt-5.6-luna --sandbox docker --out /tmp/model_comparison_results.json
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import math
import os
import time
from pathlib import Path

from dlens.agents._models import OpenAIModel, needs_responses_api
from dlens.agents._simulation_codegen import SimulationCodegenAgent, validate_output
from dlens.data import SYNTHETIC_PROMPTS
from dlens.schemas._codegen import SimSpec
from dlens.tools._param_validator import ValidationRanges
from dlens.tools._sandbox import get_sandbox


PUBLISHED_MODEL_COMPARISON_RESULTS = (
    Path(__file__).resolve().parent.parent / "docs" / "model_comparison_results.json"
)
APPROX_SIZE_TOLERANCE = 0.2


def _accepted_size_bounds(
    approx_shape: tuple[int, int] | None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return inclusive (min, max) bounds for each image side."""
    if approx_shape is None:
        ranges = ValidationRanges()
        limit = (ranges.numpix_min, ranges.numpix_max)
        return limit, limit
    return tuple(
        (
            math.ceil(side * (1 - APPROX_SIZE_TOLERANCE)),
            math.floor(side * (1 + APPROX_SIZE_TOLERANCE)),
        )
        for side in approx_shape
    )


def _size_error(
    image_shape: tuple[int, ...],
    approx_shape: tuple[int, int] | None,
) -> str | None:
    """Return why an output image is the wrong size, or None when accepted."""
    bounds = _accepted_size_bounds(approx_shape)
    if all(low <= actual <= high for actual, (low, high) in zip(image_shape, bounds, strict=True)):
        return None
    if bounds[0] == bounds[1]:
        accepted = f"{bounds[0][0]}-{bounds[0][1]}"
    else:
        accepted = (
            f"{bounds[0][0]}-{bounds[0][1]} x {bounds[1][0]}-{bounds[1][1]}"
        )
    return f"image shape {tuple(image_shape)} outside accepted range {accepted}"


def build_model(model_id: str):
    """Build the pydantic-ai model for an id.

    Prefix with ``responses:`` to use OpenAI's /v1/responses API — required by some
    newer models (e.g. gpt-5.6-*) which reject function tools on /v1/chat/completions
    unless reasoning is disabled.
    """
    if model_id.startswith("responses:"):
        from pydantic_ai.models.openai import OpenAIResponsesModel

        return OpenAIResponsesModel(model_id.removeprefix("responses:"))
    if needs_responses_api(model_id):
        from pydantic_ai.models.openai import OpenAIResponsesModel

        return OpenAIResponsesModel(model_id)
    return OpenAIModel(model_name=model_id)


async def eval_prompt(
    agent: SimulationCodegenAgent,
    spec: SimSpec,
    max_retries: int,
    timeout: float,
    approx_shape: tuple[int, int] | None = None,
) -> dict:
    rec: dict = {"attempts": [], "ok": False}
    last_error = None
    for n in range(1, max_retries + 1):
        att: dict = {"n": n}
        t0 = time.monotonic()
        try:
            program = (await agent.generate(spec, last_error=last_error)).output
            att["schema_ok"] = True
        except Exception as exc:  # structured output failed even after pydantic-ai retries
            att["schema_ok"] = False
            att["error"] = f"schema: {type(exc).__name__}: {exc}"[:300]
            att["gen_s"] = round(time.monotonic() - t0, 1)
            rec["attempts"].append(att)
            last_error = "Your previous response was not valid structured output. Return the schema exactly."
            continue
        att["gen_s"] = round(time.monotonic() - t0, 1)

        try:
            ast.parse(program.code)
            att["parses"] = True
        except SyntaxError as exc:
            att["parses"] = False
            att["error"] = f"syntax: {exc}"[:300]

        t1 = time.monotonic()
        exec_result = agent.sandbox.run(program.code, timeout=timeout)
        att["exec_s"] = round(time.monotonic() - t1, 1)
        att["ran"] = exec_result.ok
        validation = validate_output(exec_result)
        size_error = (
            _size_error(validation.image_shape, approx_shape)
            if validation.passed
            else None
        )
        att["validated"] = validation.passed and size_error is None
        if size_error is not None:
            att["image_shape"] = validation.image_shape
            att["error"] = size_error
        elif not validation.passed:
            lines = (exec_result.stderr or exec_result.error or "").strip().splitlines()
            detail = lines[-1] if lines else ""
            att["error"] = (validation.message + (f" | {detail}" if detail else ""))[:300]
        rec["attempts"].append(att)
        if att["validated"]:
            rec["ok"] = True
            rec["image_shape"] = validation.image_shape
            break
        last_error = (
            size_error
            if size_error is not None
            else f"{validation.message}\n{exec_result.stderr or exec_result.error or ''}"[:2000]
        )
    rec["n_attempts"] = len(rec["attempts"])
    return rec


async def main() -> int:
    p = argparse.ArgumentParser(description="V2 code-gen model comparison")
    p.add_argument("--models", required=True, help="Comma-separated OpenAI model ids.")
    p.add_argument(
        "--sandbox",
        default="docker",
        choices=["docker"],
        help="Select where generated programs run; Docker is the only choice (default: %(default)s).",
    )

    p.add_argument(
        "--out",
        type=os.path.expanduser,
        required=True,
        help="JSON file for evaluation results, saved after each model; an existing file is replaced.",
    )

    p.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum attempts per prompt, including program execution; 1 means no retry (default: %(default)s).",
    )

    p.add_argument(
        "--timeout",
        type=float,
        default=240.0,
        help="Maximum execution time in seconds for a generated program, not its model response (default: %(default)s).",
    )
    args = p.parse_args()

    if args.max_retries < 1:
        p.error(f"argument --max-retries: must be at least 1 (got {args.max_retries})")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error(
            f"argument --timeout: must be a finite positive number (got {args.timeout})"
        )
    if os.path.isdir(args.out):
        p.error(
            f"argument --out: {args.out} is a directory; "
            f"pass a file path such as {os.path.join(args.out, 'results.json')}"
        )

    published_out = os.path.realpath(PUBLISHED_MODEL_COMPARISON_RESULTS)

    if os.path.realpath(args.out) == published_out or (
        os.path.exists(args.out)
        and os.path.exists(published_out)
        and os.path.samefile(args.out, published_out)
    ):
        p.error(
            "argument --out: refusing to overwrite the published model comparison "
            f"artifact {published_out}; pass a separate output path"
        )

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]

    if not model_ids:
        p.error("argument --models: must contain at least one non-empty model ID")

    if len(model_ids) != len(set(model_ids)):
        p.error("argument --models: duplicate model IDs are not allowed")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    sandbox = get_sandbox(args.sandbox)
    ranges = ValidationRanges()
    results: dict = {
        "sandbox": args.sandbox,
        "max_retries": args.max_retries,
        "size_check": {
            "approx_tolerance": APPROX_SIZE_TOLERANCE,
            "numpix_min": ranges.numpix_min,
            "numpix_max": ranges.numpix_max,
        },
        "models": {},
    }

    for model_id in model_ids:
        print(f"\n===== MODEL: {model_id} =====", flush=True)
        agent = SimulationCodegenAgent(
            model=build_model(model_id), sandbox=sandbox, max_retries=args.max_retries
        )
        per_prompt: dict = {}
        for prompt in SYNTHETIC_PROMPTS:
            t0 = time.monotonic()
            rec = await eval_prompt(
                agent,
                SimSpec(description=prompt["description"]),
                args.max_retries,
                args.timeout,
                approx_shape=prompt["approx_shape"],
            )
            rec["wall_s"] = round(time.monotonic() - t0, 1)
            per_prompt[prompt["name"]] = rec
            status = "PASS" if rec["ok"] else "FAIL"
            print(f"  {prompt['name']:<22} {status}  attempts={rec['n_attempts']}  wall={rec['wall_s']}s", flush=True)
        results["models"][model_id] = per_prompt
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)

    print(f"\nresults -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
