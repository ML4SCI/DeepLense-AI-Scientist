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
    assert g.EXTENDED_CONDITIONS[:7] == g.CONDITIONS
    assert len(set(g.EXTENDED_CONDITIONS)) == 11
    assert g.NOISE_SHIFTS == {"bkg_002": 0.02, "bkg_003": 0.03}
    assert g.PSF_SHIFTS == {"psf_012": 0.12, "psf_016": 0.16}
    assert len(g.EXTENDED_CONDITIONS) * len(g.CLASSES) * 100 == 3300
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


def fake_noise(model, exposure, *, background_rms=0.01):
    z_pois = np.random.randn(*model.shape)
    z_bkg = np.random.randn(*model.shape)
    expected = exposure * (
        model + z_pois * np.sqrt(np.abs(model) / exposure) + z_bkg * background_rms
    )
    return np.random.poisson(expected.clip(min=0))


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


def test_holdout_seed_namespace(tmp_path, monkeypatch):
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
    monkeypatch.setattr(
        g,
        "render_image_model",
        lambda lens, *, fwhm=g.NOMINAL_PSF_FWHM, background_rms=0.01: np.full(
            (150, 150),
            lens.kwargs_lens_list[0]["theta_E"]
            + lens.kwargs_source[0]["x"]
            + lens.offset
            + float(fwhm),
        ),
    )
    monkeypatch.setattr(g, "noisy_counts", fake_noise)

    out = tmp_path / "holdout"
    g.generate(out, 2, False, include_observational=True, seed_namespace=(731, 1))
    m = json.loads((out / "manifest.json").read_text())
    assert m["campaign"] == "holdout"
    assert m["namespace"] == [731, 1]
    assert len(m["images"]) == 66

    # Confirm generate() actually used the [731, 1] seed streams and distinct images.
    expected_streams = [g.seeds(i, 1, seed_root=731) for i in range(2)]
    actual_streams = [
        {k: v for k, v in s.items() if k != "exposure"} for s in m["streams"]
    ]
    assert actual_streams == expected_streams
    hold_hashes = {r["sha256"] for r in m["images"]}
    for name, is_smoke in (("default", False), ("smoke", True)):
        ref_out = tmp_path / name
        g.generate(ref_out, 2, is_smoke, include_observational=True)
        ref_hashes = {
            r["sha256"] for r in json.loads((ref_out / "manifest.json").read_text())["images"]
        }
        assert hold_hashes.isdisjoint(ref_hashes)

    # Confirm streams are disjoint from reserved #360 namespaces.
    hold_streams = {
        s
        for i in range(100)
        for s in g.seeds(i, 1, seed_root=731).values()
    }
    for ns in (1, 2):
        ref_streams = {s for i in range(100) for s in g.seeds(i, ns).values()}
        assert not hold_streams.intersection(ref_streams)

    # Reject combining --smoke with --seed-namespace, reserved #360, negatives, floats, and >= 2**32.
    for bad_smoke, bad_ns in (
        (True, (731, 1)),
        (False, (360, 1)),
        (False, (360, 2)),
        (False, (-1, 1)),
        (False, (731, -1)),
        (False, (True, 1)),
        (False, (731.5, 1)),
        (False, (360, 4294967298)),
        (False, (360, 4294967297)),
        (False, (4294967656, 1)),
    ):
        bad_out = tmp_path / "bad_ns"
        with pytest.raises(ValueError):
            g.generate(bad_out, 1, bad_smoke, seed_namespace=bad_ns)
        assert not bad_out.exists()


def test_simulator_equivalence(tmp_path):
    pytest.importorskip("deeplense.lens")
    base_dir = tmp_path / "real_base"
    ext_dir = tmp_path / "real_ext"
    g.generate(base_dir, 1, False, include_observational=False)
    g.generate(ext_dir, 1, False, include_observational=True)

    m_base = json.loads((base_dir / "manifest.json").read_text())
    m_ext = json.loads((ext_dir / "manifest.json").read_text())
    assert m_base["version"] == 2
    assert m_ext["version"] == 2
    assert m_base["conditions"] == list(g.CONDITIONS)
    assert m_ext["conditions"] == list(g.EXTENDED_CONDITIONS)
    assert len(m_base["images"]) == 21
    assert len(m_ext["images"]) == 33

    base_by_id = {r["path"]: r["sha256"] for r in m_base["images"]}
    ext_by_id = {r["path"]: r for r in m_ext["images"]}
    for rel, digest in base_by_id.items():
        assert ext_by_id[rel]["sha256"] == digest

    # Direct simple_sim equivalence for render_image_model + simulate_observation at nominal settings.
    from deeplense.lens import DeepLens

    streams = m_ext["streams"][0]
    np.random.seed(streams["lens"])
    lens = DeepLens()
    lens.make_single_halo(g.HOST)
    lens.make_no_sub()
    np.random.seed(streams["source"])
    lens.make_source_light()
    np.random.seed(streams["observation"])
    lens.simple_sim()

    rendered_nom = g.render_image_model(lens, fwhm=g.NOMINAL_PSF_FWHM)
    np.testing.assert_allclose(rendered_nom, lens.image_model, rtol=1e-12, atol=1e-12)
    counts_replay = g.simulate_observation(
        rendered_nom, streams, background_rms=g.NOMINAL_BACKGROUND_RMS
    )
    np.testing.assert_array_equal(counts_replay, lens.image_real)

    # Broader PSF softens peak intensity before noise and preserves bounded domain flux.
    rendered_016 = g.render_image_model(lens, fwhm=0.16)
    assert rendered_016.max() < rendered_nom.max()
    assert rendered_016.sum() == pytest.approx(rendered_nom.sum(), rel=1e-3)


def _convolve_2d_zero_pad(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Finite-domain separable zero-padded Gaussian convolution (mode='same')."""
    k_half = 4
    offsets = np.arange(-k_half, k_half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (offsets / sigma_px) ** 2)
    k /= k.sum()
    padded = np.pad(img.astype(np.float64), k_half, mode="constant", constant_values=0.0)
    out = np.zeros_like(img, dtype=np.float64)
    # Apply separable 1D passes on zero-padded finite grid.
    horiz = np.zeros((img.shape[0] + 2 * k_half, img.shape[1]), dtype=np.float64)
    for dy, w in enumerate(k):
        horiz += w * padded[:, dy : dy + img.shape[1]]
    for dx, w in enumerate(k):
        out += w * horiz[dx : dx + img.shape[0], :]
    return out


def test_observational_coupling_psf_order_and_finite_domain(tmp_path, monkeypatch):
    yy, xx = np.indices((150, 150), dtype=np.float64)

    class ObsLens:
        def make_single_halo(self, mass):
            self.kwargs_lens_list = [dict(theta_E=(mass / g.HOST) ** 0.5), {}]

        def make_source_light(self):
            self.kwargs_source = [dict(x=np.random.random())]

        def simple_sim(self):
            exposure = 10 ** np.random.uniform(3, 3.5)
            self.image_model = render_fake(self, fwhm=g.NOMINAL_PSF_FWHM)
            self.image_real = fake_noise(
                self.image_model, exposure, background_rms=g.NOMINAL_BACKGROUND_RMS
            )

    def setup(lens, idx):
        lens.offset = idx
        if idx:
            lens.kwargs_lens_list.append(dict(center_x=0, center_y=0, theta_E=idx * 0.1))

    call_log = []

    def render_fake(lens, *, fwhm=g.NOMINAL_PSF_FWHM, background_rms=0.01):
        call_log.append(("render", round(float(fwhm), 4)))
        base = 0.05 + 0.5 * np.exp(-((yy - 74.5) ** 2 + (xx - 74.5) ** 2) / 18.0)
        base = base * (lens.kwargs_lens_list[0]["theta_E"] + 0.1 * lens.offset)
        sigma_px = float(fwhm) / (0.05 * 2.3548200450309493)
        return _convolve_2d_zero_pad(base, sigma_px=sigma_px)

    monkeypatch.setattr(
        g,
        "backend",
        lambda: (
            lambda label: ObsLens(),
            {c: lambda lens, idx=i: setup(lens, idx) for i, c in enumerate(g.CLASSES)},
            {},
        ),
    )
    monkeypatch.setattr(g, "host_radius", lambda lens: lens.kwargs_lens_list[0]["theta_E"])
    monkeypatch.setattr(g, "render_image_model", render_fake)
    monkeypatch.setattr(g, "noisy_counts", fake_noise)

    base_dir = tmp_path / "base"
    ext_dir = tmp_path / "ext"
    g.generate(base_dir, 2, True, include_observational=False)
    call_log.clear()
    g.generate(ext_dir, 2, True, include_observational=True)

    m_base = json.loads((base_dir / "manifest.json").read_text())
    m_ext = json.loads((ext_dir / "manifest.json").read_text())
    assert m_ext["version"] == 2
    assert m_ext["conditions"] == list(g.EXTENDED_CONDITIONS)
    assert len(m_ext["images"]) == 66

    # All 42 Phase 1 images are preserved SHA-256 byte-for-byte.
    base_hashes = {r["path"]: r["sha256"] for r in m_base["images"]}
    ext_rows = {r["path"]: r for r in m_ext["images"]}
    for path_key, sha in base_hashes.items():
        assert ext_rows[path_key]["sha256"] == sha

    # Verify per-row metadata on new observational conditions.
    assert ext_rows["000_no_sub_bkg_002.npy"]["background_rms"] == 0.02
    assert ext_rows["000_no_sub_bkg_002.npy"]["psf_fwhm"] == g.NOMINAL_PSF_FWHM
    assert ext_rows["000_no_sub_psf_016.npy"]["psf_fwhm"] == 0.16
    assert ext_rows["000_no_sub_psf_016.npy"]["background_rms"] == g.NOMINAL_BACKGROUND_RMS

    # Independent pixel-level checks for bkg_002, bkg_003, psf_012, and psf_016 (no_sub + cdm).
    def _independent_expected_pixels(cls_idx: int, *, fwhm: float, sigma_bkd: float) -> np.ndarray:
        base = (0.05 + 0.5 * np.exp(-((yy - 74.5) ** 2 + (xx - 74.5) ** 2) / 18.0)) * (
            1.0 + 0.1 * cls_idx
        )
        model = _convolve_2d_zero_pad(base, sigma_px=fwhm / (0.05 * 2.3548200450309493))
        streams0 = m_ext["streams"][0]
        np.random.seed(streams0["observation"])
        exp_draw = 10 ** np.random.uniform(3, 3.5)
        assert exp_draw == streams0["exposure"]
        z_pois = np.random.randn(*model.shape)
        z_bkg = np.random.randn(*model.shape)
        expected = exp_draw * (
            model + z_pois * np.sqrt(np.abs(model) / exp_draw) + z_bkg * sigma_bkd
        )
        return np.random.poisson(expected.clip(min=0)).astype(np.float32)

    for cls_idx, cls_name in enumerate(g.CLASSES):
        for cond, bkg_rms in (("bkg_002", 0.02), ("bkg_003", 0.03)):
            actual = np.load(ext_dir / f"000_{cls_name}_{cond}.npy")
            expected = _independent_expected_pixels(cls_idx, fwhm=g.NOMINAL_PSF_FWHM, sigma_bkd=bkg_rms)
            np.testing.assert_array_equal(actual, expected)
        for cond, fwhm in (("psf_012", 0.12), ("psf_016", 0.16)):
            actual = np.load(ext_dir / f"000_{cls_name}_{cond}.npy")
            expected = _independent_expected_pixels(cls_idx, fwhm=fwhm, sigma_bkd=g.NOMINAL_BACKGROUND_RMS)
            np.testing.assert_array_equal(actual, expected)

    # PSF rendering happens BEFORE noise addition (render_fake called for nominal + 0.12 + 0.16),
    # and post-noise blurring differs from pre-noise PSF convolution.
    psf_calls = [f for kind, f in call_log if kind == "render" and f in (0.12, 0.16)]
    assert psf_calls == [0.12, 0.16] * 6
    nom_img = np.load(ext_dir / "000_no_sub_nominal.npy")
    psf016_img = np.load(ext_dir / "000_no_sub_psf_016.npy")
    post_blur = _convolve_2d_zero_pad(
        nom_img.astype(np.float64), sigma_px=0.16 / (0.05 * 2.3548200450309493)
    )
    assert not np.allclose(psf016_img, post_blur, atol=1e-2)

    # Observation coupling vs redraw: changing streams['redraw'] alters noise_redraw only.
    orig_seeds = g.seeds
    monkeypatch.setattr(
        g,
        "seeds",
        lambda grp, ns=2: dict(orig_seeds(grp, ns), redraw=999111 + grp),
    )
    ext_redraw_dir = tmp_path / "ext_redraw_changed"
    g.generate(ext_redraw_dir, 2, True, include_observational=True)
    m_ext2 = json.loads((ext_redraw_dir / "manifest.json").read_text())
    ext2_rows = {r["path"]: r for r in m_ext2["images"]}
    for path_key, row in ext_rows.items():
        if row["condition"] == "noise_redraw":
            assert ext2_rows[path_key]["sha256"] != row["sha256"]
        else:
            assert ext2_rows[path_key]["sha256"] == row["sha256"]

    # Finite-domain convolution boundary effect: centered flux stays ~conserved,
    # while edge-adjacent flux leaks outside the 150x150 boundary.
    centered = np.exp(-((yy - 74.5) ** 2 + (xx - 74.5) ** 2) / 8.0)
    edge = np.exp(-((yy - 1.0) ** 2 + (xx - 1.0) ** 2) / 8.0)
    conv_center = _convolve_2d_zero_pad(centered, sigma_px=0.16 / (0.05 * 2.3548))
    conv_edge = _convolve_2d_zero_pad(edge, sigma_px=0.16 / (0.05 * 2.3548))
    assert conv_center.sum() / centered.sum() == pytest.approx(1.0, abs=1e-6)
    assert conv_edge.sum() / edge.sum() < 0.90

    # Negative check: PSF lens source mismatch must raise "Unpaired realization".
    monkeypatch.setattr(g, "seeds", orig_seeds)
    orig_make_source = ObsLens.make_source_light
    source_calls = {"n": 0}

    def mismatched_psf_source(self):
        orig_make_source(self)
        source_calls["n"] += 1
        # First 6 calls belong to the legacy conditions for 000_no_sub; 7th enters psf_012.
        if source_calls["n"] == 7:
            self.kwargs_source = [dict(x=999.0)]

    monkeypatch.setattr(ObsLens, "make_source_light", mismatched_psf_source)
    with pytest.raises(ValueError, match="Unpaired realization"):
        g.generate(tmp_path / "ext_psf_unpaired", 1, True, include_observational=True)


def test_additive_preservation_and_nominal_replay_invariant(tmp_path, monkeypatch):
    def fake_backend():
        def make(label):
            return Lens()

        def setup_for(idx):
            def _setup(lens):
                lens.offset = idx
                if idx:
                    lens.kwargs_lens_list.append(
                        dict(center_x=0, center_y=0, theta_E=idx * 0.1)
                    )

            return _setup

        return make, {c: setup_for(i) for i, c in enumerate(g.CLASSES)}, {}

    monkeypatch.setattr(g, "backend", fake_backend)
    monkeypatch.setattr(g, "host_radius", lambda lens: lens.kwargs_lens_list[0]["theta_E"])
    monkeypatch.setattr(g, "render_image_model", lambda lens, *, fwhm=0.087, background_rms=0.01: np.full((150, 150), fwhm + lens.offset))
    monkeypatch.setattr(g, "noisy_counts", fake_noise)

    base_dir = tmp_path / "base_7"
    g.generate(base_dir, 2, True, include_observational=False)
    base_snapshot = {p.name: p.read_bytes() for p in sorted(base_dir.iterdir())}

    # Refuses overwriting an existing 7-condition directory and leaves every file untouched.
    with pytest.raises(FileExistsError):
        g.generate(base_dir, 2, True, include_observational=True)
    assert {p.name: p.read_bytes() for p in sorted(base_dir.iterdir())} == base_snapshot

    # Generating 11 conditions into a fresh dir preserves exact legacy order, rows, and image bytes.
    ext_dir = tmp_path / "ext_11"
    g.generate(ext_dir, 2, True, include_observational=True)
    m_base = json.loads((base_dir / "manifest.json").read_text())
    m_ext = json.loads((ext_dir / "manifest.json").read_text())
    assert m_ext["streams"] == m_base["streams"]

    legacy_rows_in_ext = []
    for r in m_ext["images"]:
        if r["condition"] in g.CONDITIONS:
            assert r["background_rms"] == g.NOMINAL_BACKGROUND_RMS
            assert r["psf_fwhm"] == g.NOMINAL_PSF_FWHM
            legacy_rows_in_ext.append(
                {k: v for k, v in r.items() if k not in ("background_rms", "psf_fwhm")}
            )
    assert legacy_rows_in_ext == m_base["images"]
    for p_name, content in base_snapshot.items():
        if p_name.endswith(".npy"):
            assert (ext_dir / p_name).read_bytes() == content

    # Breaking nominal noise replay triggers the explicit invariant error.
    orig_sim_obs = g.simulate_observation

    def bad_replay(model, streams, *, background_rms=g.NOMINAL_BACKGROUND_RMS):
        return orig_sim_obs(model, streams, background_rms=background_rms) + 1

    monkeypatch.setattr(g, "simulate_observation", bad_replay)
    with pytest.raises(ValueError, match="Nominal noise replay mismatch"):
        g.generate(tmp_path / "bad_replay", 1, True, include_observational=True)
