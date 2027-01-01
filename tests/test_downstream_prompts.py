import pytest
from pydantic_ai.models.function import FunctionModel

from dlens.agents._analysis import AnalysisAgent
from dlens.prompts._downstream import (
    ANALYSIS_SYSTEM_PROMPT,
    TRAIN_SYSTEM_PROMPT,
    INFER_SYSTEM_PROMPT
)


@pytest.mark.parametrize(
    ("prompt", "tool_name"),
    [
        (ANALYSIS_SYSTEM_PROMPT, "analyze_predictions"),
        (TRAIN_SYSTEM_PROMPT, "train_model"),
        (INFER_SYSTEM_PROMPT, "run_inference")
    ]
)
def test_downstream_prompts_without_arguments(
    prompt: str, tool_name: str
    ) -> None:
    normalized_prompt = " ".join(prompt.split())
    
    assert tool_name in normalized_prompt
    assert "without arguments" in normalized_prompt



def test_downstream_tools_take_no_arguments() -> None:
    agent = AnalysisAgent(
        model=FunctionModel(lambda message, info:None)
    )

    tool = next(
        tool
        for tool in agent._agent._function_toolset.tools.values()
        if tool.name == "analyze_predictions"
    )

    assert tool.function_schema.json_schema["properties"] == {}
