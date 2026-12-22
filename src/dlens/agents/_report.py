# agents/_report.py
"""ReportAgent — agent #7 of the DLens pipeline (see docs/WORKFLOW_DESIGN.md).

Turns the full ``ExperimentState`` into a concise, structured ``ReportDocument``:
what was tried, the best result and the architecture that produced it, and a short
conclusion. A thin LLM agent with structured output; no tools.
"""

from __future__ import annotations

import json
from typing import Any

from dlens.agents._base import BaseAgentConfig, DLensBaseAgent
from dlens.agents._experiment_loop import compact_state
from dlens.config import build_model_from_env
from dlens.prompts._planner import REPORT_SYSTEM_PROMPT
from dlens.schemas._experiment import ExperimentState
from dlens.schemas._report import ReportDocument
from dlens.tools._report_verifier import (
    ReportVerification,
    build_report_evidence,
    verify_report_document,
)


class ReportAgent(DLensBaseAgent):
    """Writes the final report for an experiment campaign."""

    def __init__(
        self,
        *,
        model: Any | None = None,
        config: BaseAgentConfig | None = None,
        debug: bool = False,
        retries: int = 2,
    ) -> None:
        if config is None:
            config = BaseAgentConfig(
                name="ReportAgent",
                description="Summarizes an experiment campaign into a final structured report.",
                custom_system_prompt=REPORT_SYSTEM_PROMPT,
                model=model or build_model_from_env(),
                debug=debug,
            )
        elif model is not None:
            config = config.model_copy(update={"model": model})

        super().__init__(config=config, output_type=ReportDocument, retries=retries)

    async def write(self, state: ExperimentState):
        """Convenience: run the report agent on the compact final experiment state."""
        return await self.arun(json.dumps(compact_state(state)))

    async def write_with_verification(
        self, state: ExperimentState
    ) -> tuple[ReportDocument, ReportVerification]:
        """Opt-in: ``write`` the report, then check its structured fields.

        The report is returned unchanged whatever the verification finds.
        """
        report = (await self.write(state)).output
        return report, verify_report_document(report, build_report_evidence(state))
