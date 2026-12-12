"""Model Design Agent (#2) + deterministic recommender, fully offline."""

from __future__ import annotations

import asyncio

import pytest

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
