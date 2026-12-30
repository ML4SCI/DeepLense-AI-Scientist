"""Model Design Agent (#2) + deterministic recommender, fully offline."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.function import FunctionModel

from dlens.agents._model_design import ModelDesignAgent, ModelDesignReport
from dlens.agents._scripted_model_design import make_scripted_model_design_model
from dlens.schemas._model_design import (
    ArchFamily,
    DatasetCharacteristics,
    TaskType,
    characteristics_from_sim_outputs,
)
from dlens.schemas._simulation import SimConfig, SimOutput, SubstructureType
from dlens.tools._model_design import recommend_baseline


def _sim_output(sub: SubstructureType, n: int = 10, image_shape: tuple[int, int] = (64, 64)) -> SimOutput:
    return SimOutput(
        run_id=f"r_{sub.value}",
        config=SimConfig(substructure_type=sub, axion_mass=1e-23 if sub == SubstructureType.VORTEX else None,
                         z_source=1.5),
        num_generated=n,
        image_shape=image_shape,
        pixel_value_range=(0.0, 4.0),
        timestamp="2026-06-06T00:00:00+00:00",
        output_dir=f"sim/{sub.value}",
        filenames=[f"{sub.value}_{i:04d}.npy" for i in range(n)],
        backend="mock",
    )


def test_recommend_baseline_small_images_classification():
    ch = DatasetCharacteristics(task=TaskType.CLASSIFICATION, image_shape=(64, 64), num_classes=3)
    rec = recommend_baseline(ch)
    assert rec["architecture"]["name"] == "resnet18"
    assert rec["architecture"]["family"] == ArchFamily.RESNET.value
    assert rec["architecture"]["num_classes"] == 3
    assert rec["training_config"]["loss"] == "cross_entropy"


def test_recommend_baseline_large_images_regression():
    ch = DatasetCharacteristics(task=TaskType.REGRESSION, image_shape=(150, 150), channels=1)
    rec = recommend_baseline(ch)
    assert rec["architecture"]["name"] == "resnet34"
    assert rec["training_config"]["loss"] == "mse"


def test_characteristics_bridge_from_sim_outputs():
    outs = [_sim_output(SubstructureType.NO_SUBSTRUCTURE),
            _sim_output(SubstructureType.CDM),
            _sim_output(SubstructureType.VORTEX)]
    ch = characteristics_from_sim_outputs(outs)
    assert ch.image_shape == (64, 64)
    assert ch.num_classes == 3
    assert ch.num_samples == 30


def test_characteristics_from_sim_outputs_equal_shapes() -> None:
    b1 = _sim_output(SubstructureType.NO_SUBSTRUCTURE, n=4, image_shape=(150, 150))
    b2 = _sim_output(SubstructureType.CDM, n=6, image_shape=(150, 150))

    ch = characteristics_from_sim_outputs([b1, b2])

    assert ch.image_shape == (150, 150)
    assert ch.num_classes == 2
    assert ch.num_samples == 10
    assert "classes=['cdm', 'no_sub']" in ch.notes


@pytest.mark.parametrize(
    "first_shape, second_shape",
    [
        ((64, 64), (150, 150)),
        ((150, 150), (64, 64)),
    ],
)
def test_characteristics_from_sim_outputs_mismatched_shapes_both_orders(
    first_shape: tuple[int, int],
    second_shape: tuple[int, int],
) -> None:
    b1 = _sim_output(SubstructureType.NO_SUBSTRUCTURE, n=2, image_shape=first_shape)
    b2 = _sim_output(SubstructureType.CDM, n=2, image_shape=second_shape)

    with pytest.raises(ValueError) as exc_info:
        characteristics_from_sim_outputs([b1, b2])

    msg = str(exc_info.value)
    assert "(64, 64)" in msg
    assert "(150, 150)" in msg


def _error_locs(exc: ValidationError) -> set[str]:
    return {".".join(str(p) for p in e["loc"]) for e in exc.errors()}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image_shape": (1, 1)},
        {"image_shape": (4096, 4096)},
        {"image_shape": (1, 4096)},
        {"image_shape": (64, 64), "channels": 1},
        {"image_shape": (64, 64), "channels": 64},
        {"image_shape": (64, 64), "num_classes": 1},
        {"image_shape": (64, 64), "num_classes": 1000},
        {"image_shape": (64, 64), "num_classes": None},
        {"image_shape": (64, 64), "num_samples": 0},
        {"image_shape": (64, 64), "num_samples": None},
    ],
)
def test_dataset_characteristics_accepts_range_ends(kwargs: dict) -> None:
    ch = DatasetCharacteristics(**kwargs)
    # Anything the input schema accepts must be turnable into an ArchitectureSpec.
    rec = recommend_baseline(ch)
    assert rec["architecture"]["input_shape"] == list(ch.image_shape)


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"image_shape": (0, 64)}, "image_shape"),
        ({"image_shape": (64, 0)}, "image_shape"),
        ({"image_shape": (4097, 64)}, "image_shape"),
        ({"image_shape": (64, 4097)}, "image_shape"),
        ({"image_shape": (-1, -1)}, "image_shape"),
        ({"image_shape": (64, 64), "channels": 0}, "channels"),
        ({"image_shape": (64, 64), "channels": 65}, "channels"),
        ({"image_shape": (64, 64), "channels": 128}, "channels"),
        ({"image_shape": (64, 64), "num_classes": 0}, "num_classes"),
        ({"image_shape": (64, 64), "num_classes": 1001}, "num_classes"),
        ({"image_shape": (64, 64), "num_samples": -1}, "num_samples"),
        ({"image_shape": (64, 64), "num_samples": -10}, "num_samples"),
    ],
)
def test_dataset_characteristics_rejects_out_of_range(kwargs: dict, field: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        DatasetCharacteristics(**kwargs)

    locs = _error_locs(exc_info.value)
    # The error names the field the caller set, never ArchitectureSpec's input_shape.
    assert any(loc.split(".")[0] == field for loc in locs)
    assert not any(loc.startswith("input_shape") for loc in locs)


def test_recommend_baseline_corner_cases() -> None:
    tiny = recommend_baseline(DatasetCharacteristics(image_shape=(1, 1)))
    assert tiny["architecture"]["name"] == "resnet18"

    big = recommend_baseline(
        DatasetCharacteristics(image_shape=(4096, 4096), channels=64, num_classes=1000)
    )
    assert big["architecture"]["name"] == "resnet34"
    assert big["architecture"]["channels"] == 64
    assert big["architecture"]["num_classes"] == 1000


def test_agent_designs_model_offline():
    async def run():
        ch = DatasetCharacteristics(task=TaskType.CLASSIFICATION, image_shape=(64, 64),
                                    num_classes=3, num_samples=30)
        model = make_scripted_model_design_model(ch.model_dump(mode="json"))
        agent = ModelDesignAgent(model=model)
        result = await agent.design(ch)
        assert isinstance(result.output, ModelDesignReport)
        assert result.output.architecture.name == "resnet18"
        assert result.output.architecture.num_classes == 3
        assert result.output.training_config.loss == "cross_entropy"

    asyncio.run(run())


def _fake_llm_saying(*names, **arch_fields):
    """A fake LLM that answers with each name in turn (the last one repeats).

    ``arch_fields`` (e.g. ``depths``/``widths``) are also set on every answer.
    """
    ch = DatasetCharacteristics(image_shape=(150, 150), num_classes=3, num_samples=30)
    calls = []

    def respond(messages, info):
        base = recommend_baseline(ch)
        name = names[min(len(calls), len(names) - 1)]
        calls.append(name)
        base["architecture"]["name"] = name
        base["architecture"].update(arch_fields)
        out = {"message": "m", "reasoning": "r", **base}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])

    return ch, FunctionModel(respond), calls


def _fake_llm_answering(*arch_updates):
    """A fake LLM whose answers update the baseline architecture in turn."""
    ch = DatasetCharacteristics(image_shape=(150, 150), num_classes=3, num_samples=30)
    calls = []

    def respond(messages, info):
        base = recommend_baseline(ch)
        update = arch_updates[min(len(calls), len(arch_updates) - 1)]
        calls.append(update["name"])
        base["architecture"].update(update)
        out = {"message": "m", "reasoning": "r", **base}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])

    return ch, FunctionModel(respond), calls


def test_unknown_preset_name_gets_a_retry():
    ch, model, calls = _fake_llm_saying("resnet50", "resnet34")
    result = asyncio.run(ModelDesignAgent(model=model).design(ch))
    assert result.output.architecture.name == "resnet34"
    assert calls == ["resnet50", "resnet34"]


def test_unknown_preset_name_fails_after_retries():
    ch, model, calls = _fake_llm_saying("resnet50")

    with pytest.raises(UnexpectedModelBehavior, match="retries"):
        asyncio.run(ModelDesignAgent(model=model).design(ch))

    assert len(calls) == 3


@pytest.mark.parametrize(
    "family", [ArchFamily.VIT, ArchFamily.EQUIVARIANT, ArchFamily.MLPMIXER, ArchFamily.HYBRID]
)
def test_unsized_non_preset_family_gets_a_retry(family):
    # Without depths/widths the default size would train under this name;
    # the same name with explicit sizes is then accepted.
    name = f"{family.value}_large"
    ch, model, calls = _fake_llm_answering(
        {"name": name, "family": family.value, "depths": None, "widths": None},
        {"name": name, "family": family.value, "depths": [2, 2], "widths": [64, 128]},
    )
    result = asyncio.run(ModelDesignAgent(model=model).design(ch))
    assert result.output.architecture.name == name
    assert result.output.architecture.depths == [2, 2]
    assert calls == [name, name]


def test_unsized_family_only_change_gets_a_retry():
    # name stays a preset, family switches to vit with no sizes.
    ch, model, calls = _fake_llm_answering(
        {"name": "resnet34", "family": "vit", "depths": None, "widths": None},
        {"name": "vit_large", "family": "vit", "depths": [2, 2], "widths": [64, 128]},
    )
    result = asyncio.run(ModelDesignAgent(model=model).design(ch))
    assert result.output.architecture.name == "vit_large"
    assert calls == ["resnet34", "vit_large"]


def test_baseline_preset_is_accepted_on_first_call():
    ch, model, calls = _fake_llm_saying("resnet34")
    result = asyncio.run(ModelDesignAgent(model=model).design(ch))
    assert result.output.architecture.name == "resnet34"
    assert calls == ["resnet34"]


def test_sized_vit_is_accepted_on_first_call():
    ch, model, calls = _fake_llm_saying(
        "vit_large", family="vit", depths=[2, 2], widths=[64, 128]
    )
    result = asyncio.run(ModelDesignAgent(model=model).design(ch))
    assert result.output.architecture.name == "vit_large"
    assert calls == ["vit_large"]


def test_custom_name_with_explicit_depths_is_accepted():
    # With depths/widths, build_model ignores the name, so any name is fine.
    ch, model, calls = _fake_llm_saying("my_custom_net", depths=[1, 1], widths=[16, 32])
    result = asyncio.run(ModelDesignAgent(model=model).design(ch))
    assert result.output.architecture.name == "my_custom_net"
    assert result.output.architecture.depths == [1, 1]
    assert calls == ["my_custom_net"]


def test_reply_with_misspelled_depths_and_widths_is_asked_again():
    # ``depth``/``width`` would otherwise be dropped and the preset sizes used (#1009).
    ch = DatasetCharacteristics(image_shape=(64, 64), num_classes=3, num_samples=30)
    calls = []

    def respond(messages, info):
        calls.append(1)
        base = recommend_baseline(ch)
        arch = dict(base["architecture"])
        if len(calls) == 1:
            arch.update(depth=[2, 2], width=[16, 32])
        else:
            arch.update(depths=[2, 2], widths=[16, 32])
        out = {"message": "m", "reasoning": "r", "architecture": arch,
               "training_config": base["training_config"]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])

    result = asyncio.run(ModelDesignAgent(model=FunctionModel(respond)).design(ch))
    assert len(calls) == 2
    assert result.output.architecture.depths == [2, 2]
    assert result.output.architecture.widths == [16, 32]


def test_recommend_architecture_call_with_misspelled_channels_is_asked_again():
    # ``chanels`` would otherwise be dropped and the default ``channels=1`` used (#1009).
    ch = DatasetCharacteristics(image_shape=(64, 64), num_classes=3, num_samples=30)
    tool_calls = []

    def respond(messages, info):
        returned = [
            p for m in messages for p in m.parts
            if getattr(p, "part_kind", "") == "tool-return"
            and getattr(p, "tool_name", "") == "recommend_architecture"
        ]
        if not returned:
            tool_calls.append(1)
            characteristics = {"image_shape": [64, 64], "num_classes": 3}
            characteristics["chanels" if len(tool_calls) == 1 else "channels"] = 3
            return ModelResponse(parts=[ToolCallPart(
                "recommend_architecture", {"characteristics": characteristics}
            )])
        rec = returned[-1].content
        if isinstance(rec, str):
            import json

            rec = json.loads(rec)
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name, {"message": "m", "reasoning": "r", **rec}
        )])

    result = asyncio.run(ModelDesignAgent(model=FunctionModel(respond)).design(ch))
    assert len(tool_calls) == 2
    assert result.output.architecture.channels == 3
