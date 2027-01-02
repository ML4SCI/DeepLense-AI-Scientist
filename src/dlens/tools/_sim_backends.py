# tools/_sim_backends.py
"""Simulation backends for the Data Simulation Agent.

Two interchangeable implementations of one small protocol:

* ``DeepLensBackend`` — wraps the real ``deeplense.lens.DeepLens`` class from
  DeepLenseSim (https://github.com/mwt5345/DeepLenseSim). Heavy, version-pinned
  scientific deps (lenstronomy==1.9.2, pyHalo, colossus); imported lazily so the
  framework works without them.
* ``MockBackend`` — deterministic synthetic arrays of the correct shape per model
  config. Lets the agent + pipeline run with no GPU, no LLM, and no DeepLenseSim
  install (offline-first, in keeping with the framework's local-first principle).

``get_backend()`` selects one ("auto" prefers the real backend, falling back to
the mock when DeepLenseSim isn't importable).
"""

from __future__ import annotations

import io
import json
import math
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Protocol, runtime_checkable

import numpy as np

from dlens.schemas import SimConfig, SimModelConfig, SubstructureType
from dlens.tools._sandbox import _MAX_OUTPUT_BYTES, DockerSandbox, _validate_timeout

# Pixel grid size per model configuration (matches simple_sim / simple_sim_2).
_SHAPE_BY_MODEL: dict[SimModelConfig, int] = {
    SimModelConfig.MODEL_I: 150,
    SimModelConfig.MODEL_II: 64,
    SimModelConfig.MODEL_III: 64,
}
_CONTAINER_RENDER_SCRIPT = "/opt/dlens/render_deeplense.py"
_MAX_BYTES_PER_PIXEL = 8
_NPY_HEADER_ALLOWANCE = 4096


@runtime_checkable
class SimBackend(Protocol):
    """A simulation backend turns a validated config into a list of image arrays."""

    name: str

    def generate(
        self,
        config: SimConfig,
        *,
        seed: int | None = None,
        axion_masses: Sequence[float] | None = None,
    ) -> list[np.ndarray]:
        """Return ``config.num_images`` 2-D image arrays.

        ``seed`` is optional (#422). When it is set, image ``i`` is drawn from
        ``image_seed(seed, i)``. When it is ``None``, the backend behaves
        exactly as it did before seeding existed.

        ``axion_masses`` (#1109) is passed only for a vortex config with
        ``axion_mass_range``: image ``i`` is rendered with ``axion_masses[i]``.
        The runners draw it with :func:`axion_masses_for`.
        """
        ...


# Each image seed is 4 x 32 = 128 bits. With one 32-bit word, two images among
# 50,000 share a seed with about a 25% chance (birthday bound); with 128 bits
# that chance is negligible.
_IMAGE_SEED_WORDS = 4

# How image seeds are derived, written to seed.json so a run can be regenerated.
IMAGE_SEED_RULE = (
    f"numpy.random.SeedSequence([seed, index]).generate_state({_IMAGE_SEED_WORDS})"
)

# NumPy's global random state is shared by every thread in the process.
_GLOBAL_STATE_LOCK = threading.Lock()


def image_seed(base_seed: int, index: int) -> np.ndarray:
    """Return the seed for image ``index`` of a run seeded with ``base_seed``.

    The seed is ``SeedSequence([base_seed, index]).generate_state(4)``: four
    32-bit words (128 bits). ``SeedSequence([base_seed, index])`` gives every
    image its own independent stream (with ``base_seed + index``, runs with
    neighbouring base seeds would share most of their images), and image ``i``
    can be regenerated from the base seed and its index alone.
    ``np.random.seed`` rejects a single integer above ``2**32 - 1`` but accepts
    an array of 32-bit words and uses all of them, and so does
    ``np.random.default_rng``.

    To regenerate image ``i`` of a seeded run, read ``seed`` from its
    ``seed.json`` and either:

    * call ``backend.generate(config, seed=seed)`` with ``num_images = i + 1``
      and keep the last image (image ``i`` depends only on the seed and ``i``,
      so the earlier images do not change it), or
    * render one image directly: ``DeepLensBackend`` seeds the global state
      with ``np.random.seed(image_seed(seed, i))`` and runs the DeepLenseSim
      call sequence once; ``MockBackend`` draws image ``i`` from
      ``np.random.default_rng(image_seed(seed, i))``.

    Use the same ``SimConfig`` (from ``metadata.json``) and backend, and the
    same DeepLenseSim, lenstronomy and pyHalo versions.
    """
    return np.random.SeedSequence([base_seed, index]).generate_state(_IMAGE_SEED_WORDS)


@contextmanager
def _seeded_global_state(seed: np.ndarray) -> Iterator[None]:
    """Seed NumPy's global random state for the block, then restore it.

    DeepLenseSim and pyHalo draw from ``np.random.*`` (the global state), so
    seeding it is what makes a render reproducible. The saved state is put back
    in ``finally``, even when the render raises, so code that runs afterwards
    sees the same state as before.

    The module-level lock is held for the whole block, so two seeded renders in
    different threads run one after the other instead of reseeding each
    other's state. It does not stop other code from drawing from ``np.random``
    in another thread during the block: such draws would change the render and
    use up some of its seeded numbers. The lock is not re-entrant, so the block
    must not be nested.
    """
    with _GLOBAL_STATE_LOCK:
        saved = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(saved)


# How per-image axion masses are drawn (#1109), written to seed.json and the
# dataset manifest when a seeded run uses ``axion_mass_range``.
AXION_MASS_SEED_RULE = (
    "axion_mass = 10 ** numpy.random.default_rng("
    "numpy.random.SeedSequence([seed, index], spawn_key=(1,))"
    ").uniform(log10(lo), log10(hi))"
)


def draw_axion_masses(
    axion_mass_range: tuple[float, float], num_images: int, seed: int | None
) -> list[float]:
    """Draw one log-uniform axion mass per image from ``axion_mass_range`` (#1109).

    With a seed, mass ``i`` comes from its own stream,
    ``SeedSequence([seed, i], spawn_key=(1,))``: a sibling of the
    ``image_seed(seed, i)`` stream, so it depends only on ``(seed, i)`` and
    never touches NumPy's global state, which the render uses. Without a seed,
    the masses come from a fresh generator, like unseeded images.
    """
    lo, hi = math.log10(axion_mass_range[0]), math.log10(axion_mass_range[1])
    if seed is None:
        rng = np.random.default_rng()
        return [float(10 ** rng.uniform(lo, hi)) for _ in range(num_images)]
    return [
        float(
            10
            ** np.random.default_rng(
                np.random.SeedSequence([seed, i], spawn_key=(1,))
            ).uniform(lo, hi)
        )
        for i in range(num_images)
    ]


def axion_masses_for(config: SimConfig, seed: int | None) -> list[float] | None:
    """The per-image masses to render ``config`` with, or ``None`` (#1109).

    Only a vortex with ``axion_mass_range`` gets masses. ``no_sub`` and ``cdm``
    ignore the range, as they ignore ``axion_mass``.
    """
    if (
        config.substructure_type != SubstructureType.VORTEX
        or config.axion_mass_range is None
    ):
        return None
    return draw_axion_masses(config.axion_mass_range, config.num_images, seed)


def _check_axion_masses(
    config: SimConfig, axion_masses: Sequence[float] | None
) -> list[float] | None:
    """Validate ``axion_masses`` against ``config`` before anything is rendered."""
    if axion_masses is None:
        if (
            config.substructure_type == SubstructureType.VORTEX
            and config.axion_mass_range is not None
        ):
            raise ValueError(
                "config.axion_mass_range is set: pass axion_masses, one per image "
                "(draw them with axion_masses_for)."
            )
        return None
    if config.axion_mass is not None:
        raise ValueError("axion_masses can't be combined with a fixed config.axion_mass.")
    masses = list(axion_masses)
    if len(masses) != config.num_images:
        raise ValueError(
            f"axion_masses has {len(masses)} values for {config.num_images} images."
        )
    for mass in masses:
        if (
            isinstance(mass, bool)
            or not isinstance(mass, (int, float))
            or not math.isfinite(mass)
            or mass <= 0
        ):
            raise ValueError(f"axion_masses must be finite and > 0, got {mass!r}.")
    return [float(mass) for mass in masses]


def deeplense_available() -> bool:
    """True if the real ``deeplense`` package can be imported."""
    import importlib.util

    return importlib.util.find_spec("deeplense") is not None


def _validate_source_redshift(config: SimConfig) -> None:
    """Reject Model_II/III sources behind z=1.0 before rendering (#558, #740).

    simple_sim_2() fixes the lens model's source redshift at 1.0, and
    lenstronomy rejects any source behind it. Shared by the in-process and
    Docker backends so both fail the same way; keep the message in sync
    with sandbox/render_deeplense.py.
    """
    if (
        config.model_config_name in (SimModelConfig.MODEL_II, SimModelConfig.MODEL_III)
        and config.z_source > 1.0
    ):
        raise ValueError(
            f"{config.model_config_name.value} supports z_source <= 1.0 only "
            "(DeepLenseSim's simple_sim_2 fixes the lens model's source redshift "
            f"at 1.0); got z_source={config.z_source}"
        )


def _validate_render_limits(config: SimConfig) -> None:
    """Reject a source behind z=4.0 or an Om0 above 1.0 before rendering (#1291).

    DeepLenseSim builds a pyHalo realization for every image, and pyHalo's
    redshift tables stop at z = 4, so a larger z_source fails inside scipy. A
    lens above 4 is covered too, since the source is always behind it. With
    Om0 > 1 the Einstein radius comes out complex and lenstronomy fails.
    Shared by the in-process and Docker backends; keep the messages in sync
    with sandbox/render_deeplense.py.
    """
    if config.z_source > 4.0:
        raise ValueError(
            "z_source must be <= 4.0 (pyHalo, used by DeepLenseSim, has redshift "
            f"tables up to z = 4); got z_source={config.z_source}"
        )
    if config.cosmology.Om0 > 1.0:
        raise ValueError(
            "cosmology.Om0 must be <= 1.0 (DeepLenseSim's Einstein radius is "
            f"complex above it); got Om0={config.cosmology.Om0}"
        )


class DeepLensBackend:
    """Wraps DeepLenseSim's ``DeepLens`` class (verified call sequence per image):

    * ``DeepLens(H0=, Om0=, Ob0=, z_halo=, z_gal=, [axion_mass=])``
    * ``make_single_halo(halo_mass)``
    * substructure: ``make_no_sub()`` / ``make_old_cdm()`` / ``make_vortex(vortex_mass)``
    * Model_I:   ``make_source_light()``     then ``simple_sim()``      -> 150x150
    * Model_II:  ``set_instrument('Euclid')``, ``make_source_light_mag()``, ``simple_sim_2()`` -> 64x64
    * Model_III: HST band config (see below), ``make_source_light_mag()``, ``simple_sim_2()`` -> 64x64
    * read ``lens.image_real``

    Model_III note: upstream's ``set_instrument('hst')`` is a silent no-op in the
    published DeepLenseSim (only 'euclid' is implemented), so we set
    ``kwargs_single_band`` directly from lenstronomy's HST ObservationConfig —
    which is what the Model_III README describes ("HST observation
    characteristics as done by default in lenstronomy").
    """

    name = "deeplense"

    def generate(
        self,
        config: SimConfig,
        *,
        seed: int | None = None,
        axion_masses: Sequence[float] | None = None,
    ) -> list[np.ndarray]:
        _validate_source_redshift(config)
        _validate_render_limits(config)
        masses = _check_axion_masses(config, axion_masses)

        from deeplense.lens import DeepLens  # lazy: heavy scientific deps

        images: list[np.ndarray] = []
        for i in range(config.num_images):
            mass = None if masses is None else masses[i]
            if seed is None:
                images.append(self._render_one(config, DeepLens, axion_mass=mass))
            else:
                with _seeded_global_state(image_seed(seed, i)):
                    images.append(self._render_one(config, DeepLens, axion_mass=mass))
        return images

    @staticmethod
    def _render_one(
        config: SimConfig, DeepLens: type, *, axion_mass: float | None = None
    ) -> np.ndarray:
        """Render one image with the call sequence in the class docstring.

        ``axion_mass`` is this image's mass in ``axion_mass_range`` mode (#1109);
        otherwise ``config.axion_mass`` is used.
        """
        kwargs = {
            "H0": config.cosmology.H0,
            "Om0": config.cosmology.Om0,
            "Ob0": config.cosmology.Ob0,
            "z_halo": config.z_halo,
            "z_gal": config.z_source,
        }
        if axion_mass is None:
            axion_mass = config.axion_mass
        if axion_mass is not None:
            kwargs["axion_mass"] = axion_mass

        lens = DeepLens(**kwargs)
        lens.make_single_halo(config.halo_mass)

        if config.substructure_type == SubstructureType.NO_SUBSTRUCTURE:
            lens.make_no_sub()
        elif config.substructure_type == SubstructureType.CDM:
            lens.make_old_cdm()
        elif config.substructure_type == SubstructureType.VORTEX:
            lens.make_vortex(config.vortex_mass)

        if config.model_config_name == SimModelConfig.MODEL_I:
            lens.make_source_light()
            lens.simple_sim()
        elif config.model_config_name == SimModelConfig.MODEL_II:
            lens.set_instrument("Euclid")
            lens.make_source_light_mag()
            lens.simple_sim_2()
        elif config.model_config_name == SimModelConfig.MODEL_III:
            # set_instrument('hst') no-ops upstream; configure the band
            # directly (F160W + Gaussian PSF, mirroring the euclid branch).
            from lenstronomy.SimulationAPI.ObservationConfig.HST import HST

            lens.kwargs_single_band = HST(
                band="WFC3_F160W", psf_type="GAUSSIAN"
            ).kwargs_single_band()
            lens.make_source_light_mag()
            lens.simple_sim_2()

        return np.asarray(lens.image_real)


class MockBackend:
    """Synthetic, deterministic stand-in for DeepLenseSim.

    Produces an Einstein-ring-like field whose shape/dtype mimic the real backend
    (Model_I -> 150x150 int counts via Poisson; Model_II/Model_III -> 64x64
    float), with substructure-dependent perturbations so the three classes look
    different.
    """

    name = "mock"

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed

    def generate(
        self,
        config: SimConfig,
        *,
        seed: int | None = None,
        axion_masses: Sequence[float] | None = None,
    ) -> list[np.ndarray]:
        # axion_masses is accepted and ignored, as the mock ignores axion_mass.
        n = _SHAPE_BY_MODEL[config.model_config_name]
        if seed is None:
            # Unseeded: one stream from the constructor seed, as before #422.
            rng = np.random.default_rng(self._seed)
            return [self._one(config, n, rng) for _ in range(config.num_images)]
        # Seeded: each image gets its own stream, so image i depends only on (seed, i).
        # The mock uses its own Generator, never the global state, so nothing to restore.
        return [
            self._one(config, n, np.random.default_rng(image_seed(seed, i)))
            for i in range(config.num_images)
        ]

    def _one(self, config: SimConfig, n: int, rng: np.random.Generator) -> np.ndarray:
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        jitter_x, jitter_y = rng.normal(0, n * 0.01, size=2)
        cx = (n - 1) / 2.0 + jitter_x
        cy = (n - 1) / 2.0 + jitter_y
        r = np.hypot(xx - cx, yy - cy)

        r0 = n * 0.30
        ring = np.exp(-((r - r0) ** 2) / (2 * (n * 0.04) ** 2))
        core = np.exp(-(r**2) / (2 * (n * 0.06) ** 2))
        field = ring + 0.4 * core

        if config.substructure_type == SubstructureType.CDM:
            for _ in range(8):
                px, py = rng.uniform(0, n, size=2)
                field += 0.15 * np.exp(
                    -(((xx - px) ** 2 + (yy - py) ** 2)) / (2 * (n * 0.02) ** 2)
                )
        elif config.substructure_type == SubstructureType.VORTEX:
            ang = rng.uniform(0, np.pi)
            line = np.abs((xx - cx) * np.sin(ang) - (yy - cy) * np.cos(ang))
            field += 0.25 * np.exp(-(line**2) / (2 * (n * 0.02) ** 2)) * (r < r0 * 1.3)

        field = np.clip(field, 0, None)

        if config.model_config_name == SimModelConfig.MODEL_I:
            return rng.poisson(field * 200.0).astype(np.int64)
        return (field * 4.0 + rng.normal(0, 1e-3, size=field.shape)).clip(min=0).astype(np.float64)


def _unpack_stack(
    raw: bytes, *, expected_count: int, expected_size: int
) -> list[np.ndarray]:
    """Decode and validate an ``(N, H, W)`` NumPy stack returned by the sandbox."""
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    if not isinstance(arr, np.ndarray):
        close = getattr(arr, "close", None)
        if callable(close):
            close()
        raise TypeError(
            f"deeplense-docker output must be a single .npy array, got {type(arr).__name__}"
        )
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"unsupported deeplense-docker output dtype {arr.dtype}: expected integer or floating array"
        )
    expected_shape = (expected_count, expected_size, expected_size)
    if arr.ndim != 3 or arr.shape != expected_shape:
        raise ValueError(
            f"deeplense-docker output shape mismatch: expected {expected_shape}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("deeplense-docker output contains non-finite values")
    return [arr[i] for i in range(expected_count)]


class DeepLensDockerBackend:
    """Run ``DeepLenseSim`` inside the isolated ``dlens-lenstronomy`` container.

    Uses a fixed, root-owned renderer script (``/opt/dlens/render_deeplense.py``)
    and never executes caller-supplied Python inside the container.
    """

    name = "deeplense-docker"

    def __init__(
        self,
        *,
        sandbox: DockerSandbox | None = None,
        image: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        _validate_timeout(timeout)
        self._sandbox = sandbox if sandbox is not None else DockerSandbox(image=image)
        self._timeout = timeout

    def generate(
        self,
        config: SimConfig,
        *,
        seed: int | None = None,
        axion_masses: Sequence[float] | None = None,
    ) -> list[np.ndarray]:
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

        _validate_source_redshift(config)
        _validate_render_limits(config)
        masses = _check_axion_masses(config, axion_masses)

        n_px = _SHAPE_BY_MODEL[config.model_config_name]
        estimated_bytes = (
            config.num_images * n_px * n_px * _MAX_BYTES_PER_PIXEL
            + _NPY_HEADER_ALLOWANCE
        )
        if estimated_bytes > _MAX_OUTPUT_BYTES:
            raise ValueError(
                f"requested stack ({config.num_images}x{n_px}x{n_px}, ~{estimated_bytes} bytes) "
                f"exceeds sandbox {_MAX_OUTPUT_BYTES}-byte limit; request fewer images per call"
            )

        payload = config.model_dump(mode="json")
        if seed is not None:
            payload["seed"] = seed
        if masses is not None:
            # axion_mass stays null, so a renderer built before #1109 stops
            # with an error instead of rendering one mass for every image.
            payload["axion_masses"] = masses

        result = self._sandbox.run_script(
            _CONTAINER_RENDER_SCRIPT,
            input_json=json.dumps(payload),
            timeout=self._timeout,
        )
        if not result.ok or result.output is None:
            detail = result.error or "no output produced"
            stderr_tail = result.stderr.strip()[-2000:]
            if stderr_tail:
                detail = f"{detail}\n{stderr_tail}"
            raise RuntimeError(f"deeplense-docker render failed: {detail}")

        return _unpack_stack(
            result.output, expected_count=config.num_images, expected_size=n_px
        )


def get_backend(name: str = "auto", *, seed: int = 0) -> SimBackend:
    """Return a backend by name.

    * ``"deeplense"`` — the real backend (raises if DeepLenseSim isn't importable).
    * ``"deeplense-docker"`` — the real backend running inside Docker.
    * ``"mock"`` — the synthetic backend.
    * ``"auto"`` — the real backend if available, else the mock.
    """
    name = (name or "auto").lower()
    if name == "mock":
        return MockBackend(seed=seed)
    if name == "deeplense":
        if not deeplense_available():
            raise RuntimeError(
                "DeepLensBackend requested but 'deeplense' is not importable. "
                "Install the real backend (see README: pyHalo + lenstronomy==1.9.2) "
                "or use the mock backend."
            )
        return DeepLensBackend()
    if name == "deeplense-docker":
        return DeepLensDockerBackend()
    if name == "auto":
        return DeepLensBackend() if deeplense_available() else MockBackend(seed=seed)
    raise ValueError(
        f"Unknown backend: {name!r} (expected auto | deeplense | deeplense-docker | mock)"
    )
