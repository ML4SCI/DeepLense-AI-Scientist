# tools/_simulation.py
"""The ``run_simulation`` agent tool and its dependency object.

Registered with ``requires_approval=True`` so a model's call to it pauses the run
for human sign-off (the plan-approval HITL gate) before any images are generated.
The work is delegated to the LLM-agnostic :func:`dlens.tools._sim_runner.execute_simulation`.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import Agent, RunContext

from dlens.schemas import DatasetManifest, DatasetPlan, SimConfig, SimOutput
from dlens.tools._dataset_plan import execute_dataset_plan
from dlens.tools._sim_backends import SimBackend
from dlens.tools._sim_runner import execute_simulation

# Set by DataSimulationAgent while it resumes an approved plan, to collect the
# results the tools write during that resume. ``completed_tool_calls`` can't tell
# whose result an entry is: it's shared by every session using the same deps and
# keyed by tool-call ID alone, which another session's call can reuse.
own_tool_results: ContextVar[dict[str, dict[str, Any]] | None] = ContextVar(
    "own_tool_results", default=None
)


@dataclass
class SimDeps:
    """Runtime dependencies injected into the simulation agent (and its tool)."""

    backend: SimBackend
    output_root: str = "simulations"
    make_preview: bool = True
    # Populated by the tool so the agent wrapper can surface the authoritative
    # result instead of trusting the model to echo it.
    last_output: SimOutput | None = None
    # Populated when the opt-in ``run_dataset_plan`` tool completes.
    last_dataset_manifest: DatasetManifest | None = None

    # Successfully completed tool results, indexed by tool-call ID.
    completed_tool_calls: dict[str, dict[str, Any]] = field(default_factory=dict)


def _store_result(ctx: RunContext[SimDeps], result: dict[str, Any]) -> None:
    if ctx.tool_call_id is None:
        return
    ctx.deps.completed_tool_calls[ctx.tool_call_id] = result
    own = own_tool_results.get()
    if own is not None:
        own[ctx.tool_call_id] = result


def register_simulation_tool(
    agent: Agent, *, enable_dataset_plan: bool = False
) -> None:
    """Register ``run_simulation`` (and optionally ``run_dataset_plan``) onto ``agent``."""

    @agent.tool(requires_approval=True)
    def run_simulation(ctx: RunContext[SimDeps], config: SimConfig) -> dict:
        """Generate strong gravitational-lensing images with DeepLenseSim.

        Call this once you have a complete, physically valid configuration. The
        run pauses for human approval before this executes, so pass your best
        parameters directly rather than confirming in text first.

        Substructure types: ``no_sub`` (smooth), ``cdm`` (cold-dark-matter
        subhalos), ``vortex`` (axion vortex — ``axion_mass`` in eV is required,
        typically 1e-24 to 1e-22). Model_I -> 150x150 simple PSF; Model_II ->
        64x64 Euclid-realistic; Model_III -> 64x64 HST-realistic. Model_IV is
        NOT supported (it needs real galaxy source images outside this
        pipeline). The source must sit behind the lens
        (``z_source`` > ``z_halo``).

        Args:
            config: The full, validated simulation specification.

        Returns:
            A compact summary of the completed run (run_id, image count, shape,
            pixel range, output directory, backend). Images, ``metadata.json`` and
            a ``preview.png`` are written under the output directory.
        """
        output = execute_simulation(
            config,
            backend=ctx.deps.backend,
            output_root=ctx.deps.output_root,
            make_preview=ctx.deps.make_preview,
        )
        ctx.deps.last_output = output
        result = {
            "run_id": output.run_id,
            "num_generated": output.num_generated,
            "image_shape": list(output.image_shape),
            "pixel_value_range": list(output.pixel_value_range),
            "output_dir": output.output_dir,
            "backend": output.backend,
        }

        _store_result(ctx, result)

        return result

    if not enable_dataset_plan:
        return

    @agent.tool(requires_approval=True)
    def run_dataset_plan(ctx: RunContext[SimDeps], plan: DatasetPlan) -> dict[str, Any]:
        """Generate a full multi-class dataset in one directory from one human approval.

        Supports classes larger than 100 images by splitting into <=100-image
        chunks with unique ``<class>_NNNNN.npy`` filenames and a ``manifest.json``
        compatible with ``DatasetRef`` and both classification loaders.

        Args:
            plan: Complete, validated multi-class dataset specification.

        Returns:
            A compact summary of the completed dataset directory and manifest.
        """
        manifest = execute_dataset_plan(
            plan,
            backend=ctx.deps.backend,
            output_root=ctx.deps.output_root,
        )
        ctx.deps.last_dataset_manifest = manifest
        result = {
            "plan_id": manifest.plan_id,
            "status": manifest.status.value,
            "class_names": list(manifest.class_names),
            "class_mapping": dict(manifest.class_mapping),
            "total_generated": manifest.total_generated,
            "per_class_generated": dict(manifest.per_class_generated),
            "image_shape": list(manifest.image_shape) if manifest.image_shape else None,
            "num_chunks": len(manifest.chunks),
            "output_dir": manifest.output_dir,
            "backend": manifest.backend,
            "seed": manifest.seed,
        }

        _store_result(ctx, result)

        return result
