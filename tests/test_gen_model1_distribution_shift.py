import json
from hashlib import sha256

import numpy as np
import pytest

from scripts import gen_model1_distribution_shift as g


def test_plan():
    assert g.CLASSES == ("no_sub", "cdm", "axion")
    assert list(g.MASSES.values()) == [1, 0.95, 0.975, 1.025, 1.05]
    assert len(g.CONDITIONS) * len(g.CLASSES) * 100 == 2100
    assert len(set(g.CONDITIONS)) == 7
    streams = [s for i in range(100) for s in g.seeds(i).values()]
    assert len(set(streams)) == len(streams)
    assert not set(streams).intersection({990002, 20261213, 20261214, 20261215})


@pytest.mark.parametrize(
    "name", ["docs", "model1_test", "test", "_artifacts", "agent_reliability"]
)
def test_protected(tmp_path, name, symlink_support):
    protected = tmp_path / name
    protected.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(protected)
    for path in (
        protected / "run",
        alias / "run",
        tmp_path / "a" / ".." / name / "run",
    ):
        with pytest.raises(ValueError):
            g.destination(path)
    assert not list(protected.iterdir())


def test_existing_and_invalid(tmp_path):
    with pytest.raises(FileExistsError):
        g.destination(tmp_path)
    for n in (0, -1, 101):
        with pytest.raises(ValueError):
            g.generate(tmp_path / "new", n, True)
    assert not (tmp_path / "new").exists()


def test_match():
    points = [
        dict(center_x=0.2, center_y=0, theta_E=0.1),
        dict(center_x=2, center_y=0, theta_E=0.3),
    ]
    assert g.match_factor(1, points) == pytest.approx(0.99**2)
    assert g.match_factor(1, []) == 1
    for x in (1, float("nan")):
        with pytest.raises(ValueError):
            g.match_factor(1, [dict(center_x=x, center_y=0, theta_E=0.2)])


class Lens:
    def make_single_halo(self, mass):
        self.kwargs_lens_list = [dict(theta_E=(mass / g.HOST) ** 0.5), {}]

    def make_source_light(self):
        self.kwargs_source = [dict(x=np.random.random())]

    def simple_sim(self):
        exposure = 10 ** np.random.uniform(3, 3.5)
        self.image_model = np.full(
            (150, 150),
            self.kwargs_lens_list[0]["theta_E"]
            + self.kwargs_source[0]["x"]
            + self.offset,
        )
        self.image_real = fake_noise(self.image_model, exposure)


def fake_noise(model, exposure):
    return np.random.poisson(model * exposure)


def test_redraw(monkeypatch):
    monkeypatch.setattr(g, "noisy_counts", fake_noise)
    lens = Lens()
    lens.make_single_halo(g.HOST)
    lens.make_source_light()
    lens.offset = 0
    streams = g.seeds(0)
    np.random.seed(streams["observation"])
    lens.simple_sim()
    streams["exposure"] = 10 ** np.random.RandomState(streams["observation"]).uniform(
        3, 3.5
    )
    before = lens.image_model.copy()
    a = g.redraw(lens, streams)
    np.testing.assert_array_equal(a, g.redraw(lens, streams))
    assert not np.array_equal(a, g.redraw(lens, dict(streams, redraw=42)))
    np.testing.assert_array_equal(before, lens.image_model)
    with pytest.raises(ValueError, match="replay"):
        g.redraw(lens, dict(streams, exposure=1))


def test_smoke(tmp_path, monkeypatch):
    def setup(lens, i):
        lens.offset = i
        if i:
            lens.kwargs_lens_list.append(dict(center_x=0, center_y=0, theta_E=i * 0.1))

    monkeypatch.setattr(
        g,
        "backend",
        lambda: (
            lambda label: Lens(),
            {c: lambda lens, i=i: setup(lens, i) for i, c in enumerate(g.CLASSES)},
            {},
        ),
    )
    monkeypatch.setattr(
        g, "host_radius", lambda lens: lens.kwargs_lens_list[0]["theta_E"]
    )
    monkeypatch.setattr(g, "noisy_counts", fake_noise)
    runs = []
    for name in ("a", "b"):
        root = tmp_path / name
        g.generate(root, 2, True)
        rows = json.loads((root / "manifest.json").read_text())["images"]
        assert len(rows) == 42
        for row in rows:
            assert (
                sha256((root / row["path"]).read_bytes()).hexdigest() == row["sha256"]
            )
        runs.append(rows)
    assert runs[0] == runs[1]
    monkeypatch.setattr(
        Lens, "simple_sim", lambda self: setattr(self, "image_real", np.zeros(2))
    )
    with pytest.raises(ValueError, match="image"):
        g.generate(tmp_path / "bad", 1, True)
    assert (tmp_path / "bad" / "INCOMPLETE").exists()


def test_nested_run(tmp_path):
    (tmp_path / "manifest.json").touch()
    with pytest.raises(ValueError, match="nest"):
        g.destination(tmp_path / "another")


def test_impossible_mass():
    with pytest.raises(ValueError, match="Nonphysical"):
        g.match_factor(1, [dict(center_x=0, center_y=0, theta_E=2)])


def test_simulator_equivalence(tmp_path):
    pytest.importorskip("deeplense.lens")
    g.generate(tmp_path / "real", 1, False)
    manifest = json.loads((tmp_path / "real/manifest.json").read_text())
    assert len(manifest["images"]) == 21
