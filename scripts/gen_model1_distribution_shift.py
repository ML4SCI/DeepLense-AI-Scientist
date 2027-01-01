"""Generate paired Model I benchmark images for #360."""

import argparse
import json
import subprocess
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

HOST = 1e12
NOMINAL_BACKGROUND_RMS = 0.01
NOMINAL_PSF_FWHM = 0.087
CLASSES = ("no_sub", "cdm", "axion")
MASSES = {
    "nominal": 1,
    "mass_095": 0.95,
    "mass_0975": 0.975,
    "mass_1025": 1.025,
    "mass_105": 1.05,
}
NOISE_SHIFTS = {
    "bkg_002": 0.02,
    "bkg_003": 0.03,
}
PSF_SHIFTS = {
    "psf_012": 0.12,
    "psf_016": 0.16,
}
CONDITIONS = (*MASSES, "ring_matched", "noise_redraw")
EXTENDED_CONDITIONS = (*CONDITIONS, *NOISE_SHIFTS, *PSF_SHIFTS)
ROOT = Path(__file__).resolve().parents[1]


def backend():
    import deeplense.lens as sim

    if __package__:
        from .gen_model1_dataset import CLASS_SETUP, make_lens
    else:
        from gen_model1_dataset import CLASS_SETUP, make_lens

    info = {
        p: version(p)
        for p in ("deeplensesim", "numpy", "lenstronomy", "astropy", "pyHalo")
    }
    info["lens_sha256"] = sha256(Path(sim.__file__).read_bytes()).hexdigest()
    if (
        info["lens_sha256"]
        != "ef006070f99f57615601b9ff0bf87a659e8bc67b2b82ba7557b969019c4efc74"
    ):
        raise ValueError("Unverified Model I exposure and lens recipe")
    return make_lens, CLASS_SETUP, info


def destination(path):
    path = Path(path).expanduser()
    resolved = path.resolve()
    protected = {
        "docs",
        "model1_test",
        "test",
        "_artifacts",
        "agent_reliability",
        "deeplense_data",
        "results",
        "experiments",
    }
    if protected.intersection(
        s.casefold() for s in resolved.parts
    ) or resolved.is_relative_to(ROOT):
        raise ValueError(
            "Use a dedicated directory outside the repository and protected data"
        )
    if path.is_symlink() or resolved.exists():
        raise FileExistsError(path)
    if any(
        (p / name).exists()
        for p in resolved.parents
        for name in ("manifest.json", "INCOMPLETE")
    ):
        raise ValueError("Cannot nest runs")
    return resolved


def seeds(group, namespace=2, *, seed_root=360):
    # Each group can be regenerated independently.
    return dict(
        zip(
            ("lens", "source", "observation", "redraw"),
            map(
                int,
                np.random.SeedSequence([seed_root, namespace, group]).generate_state(4),
            ),
        )
    )


def host_radius(lens):
    """Circular mean radial deflection of the scale-free SIE + shear, in arcsec."""
    from lenstronomy.LensModel.lens_model import LensModel

    angle = np.arange(512) * (2 * np.pi / 512)
    x, y = np.cos(angle), np.sin(angle)
    ax, ay = LensModel(["SIE", "SHEAR"]).alpha(x, y, lens.kwargs_lens_list[:2])
    return float(np.mean(x * ax + y * ay))


def enclosed(radius, points):
    total = 0.0
    for p in points:
        d = np.hypot(p["center_x"], p["center_y"])
        theta = p["theta_E"]
        if not np.isfinite(d + theta) or theta <= 0 or abs(d - radius) < 1e-8:
            raise ValueError("Invalid point mass or ambiguous aperture boundary")
        if d < radius:
            total += theta**2
    return total


def match_factor(target, points):
    # At target R, the point masses contribute sum(theta_i**2)/R.
    scale = 1 - enclosed(target, points) / target**2
    if not 0 < scale <= 1:
        raise ValueError("Nonphysical host scale")
    return scale**2


def render_image_model(
    lens,
    *,
    fwhm: float = NOMINAL_PSF_FWHM,
    background_rms: float = NOMINAL_BACKGROUND_RMS,
):
    """Render the noiseless convolved Model I ``image_model`` at a given Gaussian PSF FWHM."""
    from lenstronomy.Data.imaging_data import ImageData
    from lenstronomy.Data.psf import PSF
    from lenstronomy.ImSim.image_model import ImageModel
    from lenstronomy.Util import util

    num_pix = 150
    delta_pix = 0.05
    _, _, ra0, dec0, _, _, m_pix2coord, _ = util.make_grid_with_coordtransform(
        numPix=num_pix,
        deltapix=delta_pix,
        center_ra=0,
        center_dec=0,
        subgrid_res=1,
        inverse=False,
    )
    kwargs_data = {
        "background_rms": background_rms,
        "exposure_time": 1.0,
        "ra_at_xy_0": ra0,
        "dec_at_xy_0": dec0,
        "transform_pix2angle": m_pix2coord,
        "image_data": np.zeros((num_pix, num_pix)),
    }
    data_class = ImageData(**kwargs_data)
    psf_class = PSF(
        psf_type="GAUSSIAN",
        fwhm=fwhm,
        pixel_size=delta_pix,
        truncation=3,
    )
    image_model = ImageModel(
        data_class,
        psf_class,
        lens_model_class=lens.lens_model_class,
        source_model_class=lens.source_model_class,
        kwargs_numerics={"supersampling_factor": 1, "supersampling_convolution": False},
        lens_light_model_class=None,
    )
    return image_model.image(
        lens.kwargs_lens_list,
        lens.kwargs_source,
        kwargs_lens_light=None,
        kwargs_ps=None,
    )


def noisy_counts(model, exposure, *, background_rms: float = NOMINAL_BACKGROUND_RMS):
    """The noise-only tail of the pinned simple_sim, in native precision."""
    from lenstronomy.Util import image_util

    poisson = image_util.add_poisson(model, exp_time=exposure)
    background = image_util.add_background(model, sigma_bkd=background_rms)
    expected = exposure * (model + poisson + background)
    return np.random.poisson(expected.clip(min=0))


def simulate_observation(
    model,
    streams,
    *,
    background_rms: float = NOMINAL_BACKGROUND_RMS,
):
    """Replay the observation exposure draw and sample noise with a coupled RNG stream."""
    np.random.seed(streams["observation"])
    exposure = 10 ** np.random.uniform(3, 3.5)
    if exposure != streams["exposure"]:
        raise ValueError("Observation exposure replay mismatch")
    return noisy_counts(model, exposure, background_rms=background_rms)


def redraw(lens, streams):
    model = lens.image_model
    # Replay the exposure draw to align the RNG with simple_sim's first noise draw.
    replay = simulate_observation(model, streams, background_rms=NOMINAL_BACKGROUND_RMS)
    if replay.dtype != lens.image_real.dtype or not np.array_equal(
        replay, lens.image_real
    ):
        raise ValueError("Nominal noise replay mismatch")
    np.random.seed(streams["redraw"])
    return noisy_counts(model, streams["exposure"], background_rms=NOMINAL_BACKGROUND_RMS)


def generate(
    path,
    groups,
    smoke,
    *,
    include_observational: bool = False,
    seed_namespace: tuple[int, int] | None = None,
):
    if not 1 <= groups <= 100:
        raise ValueError("Expected 1–100 groups")
    if seed_namespace is not None:
        if smoke:
            raise ValueError("Cannot combine --smoke with --seed-namespace")
        ns_root, ns_sub = seed_namespace
        if (
            not isinstance(ns_root, int)
            or not isinstance(ns_sub, int)
            or isinstance(ns_root, bool)
            or isinstance(ns_sub, bool)
            or not (0 <= ns_root < 2**32)
            or not (0 <= ns_sub < 2**32)
        ):
            raise ValueError(
                f"Seed namespace must be integers in [0, 2**32): {seed_namespace!r}"
            )
        if [ns_root, ns_sub] in ([360, 1], [360, 2]):
            raise ValueError(
                f"Holdout seed namespace {[ns_root, ns_sub]} collides with reserved #360 namespace"
            )
        campaign = "holdout"
        namespace_pair = [int(ns_root), int(ns_sub)]
    else:
        ns_root, ns_sub = 360, (1 if smoke else 2)
        campaign = "development" if smoke else "benchmark"
        namespace_pair = [360, ns_sub]
    active_conditions = EXTENDED_CONDITIONS if include_observational else CONDITIONS
    root = destination(path)
    make, setup, info = backend()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    root.mkdir(parents=True, exist_ok=False)
    marker = root / "INCOMPLETE"
    marker.touch()
    rows, seen, metadata = [], {}, []

    def save(
        image,
        condition,
        factor,
        ring,
        *,
        background_rms: float = NOMINAL_BACKGROUND_RMS,
        psf_fwhm: float = NOMINAL_PSF_FWHM,
    ):
        image = np.asarray(image, dtype=np.float32)
        if image.shape != (150, 150) or not np.isfinite(image).all():
            raise ValueError("Invalid image")
        name = f"{group:03}_{label}_{condition}.npy"
        np.save(root / name, image)
        digest = sha256((root / name).read_bytes()).hexdigest()
        identity = label == "no_sub" and condition == "ring_matched"
        if identity:
            if seen.get(digest) != (group, label, "nominal"):
                raise ValueError("Identity mismatch")
        elif digest in seen:
            raise ValueError("Duplicate image")
        seen[digest] = (group, label, condition)
        row = dict(
            group=group,
            label=label,
            condition=condition,
            factor=factor,
            host_mass=HOST * factor,
            path=name,
            sha256=digest,
            **ring,
        )
        if include_observational:
            row["background_rms"] = float(background_rms)
            row["psf_fwhm"] = float(psf_fwhm)
        rows.append(row)

    previous = np.random.get_state()
    try:
        for group in range(groups):
            streams = (
                seeds(group, ns_sub, seed_root=ns_root)
                if seed_namespace is not None
                else seeds(group, ns_sub)
            )
            # In the pinned simple_sim the first observation draw sets exposure.
            streams["exposure"] = 10 ** np.random.RandomState(
                streams["observation"]
            ).uniform(3, 3.5)
            metadata.append(streams)
            target = source = None
            for label in CLASSES:
                factors = MASSES.copy()
                nominal_model = None
                for condition in CONDITIONS[:-1]:
                    factor = factors[condition]
                    np.random.seed(streams["lens"])
                    lens = make(label)
                    lens.make_single_halo(HOST * factor)
                    setup[label](lens)
                    np.random.seed(streams["source"])
                    lens.make_source_light()
                    if source is None:
                        source = lens.kwargs_source
                    params = lens.kwargs_lens_list
                    if condition == "nominal":
                        baseline = params[1:]
                        if target is None:
                            target = host_radius(lens)
                            if not np.isfinite(target) or target <= 0:
                                raise ValueError("Invalid target radius")
                        factors["ring_matched"] = match_factor(target, params[2:])
                    if source != lens.kwargs_source or params[1:] != baseline:
                        raise ValueError("Unpaired realization")
                    ring = {}
                    if condition == "ring_matched":
                        h = host_radius(lens)
                        achieved = (
                            h + np.sqrt(h * h + 4 * enclosed(target, params[2:]))
                        ) / 2
                        if not abs(achieved - target) < 1e-6 or enclosed(
                            achieved, params[2:]
                        ) != enclosed(target, params[2:]):
                            raise ValueError("Ring match failed")
                        ring = dict(
                            target=target, achieved=achieved, residual=achieved - target
                        )
                    np.random.seed(streams["observation"])
                    lens.simple_sim()
                    save(lens.image_real, condition, factor, ring)
                    if condition == "nominal":
                        nominal_model = lens.image_model
                        counts = redraw(lens, streams)
                        if np.array_equal(counts, lens.image_real):
                            raise ValueError("Unchanged noise realization")
                        save(counts, "noise_redraw", factor, {})
                if include_observational:
                    for bkg_cond, bkg_rms in NOISE_SHIFTS.items():
                        counts = simulate_observation(
                            nominal_model, streams, background_rms=bkg_rms
                        )
                        save(counts, bkg_cond, 1, {}, background_rms=bkg_rms)
                    for psf_cond, psf_fwhm in PSF_SHIFTS.items():
                        np.random.seed(streams["lens"])
                        psf_lens = make(label)
                        psf_lens.make_single_halo(HOST)
                        setup[label](psf_lens)
                        np.random.seed(streams["source"])
                        psf_lens.make_source_light()
                        if (
                            source != psf_lens.kwargs_source
                            or psf_lens.kwargs_lens_list[1:] != baseline
                        ):
                            raise ValueError("Unpaired realization")
                        psf_model = render_image_model(psf_lens, fwhm=psf_fwhm)
                        counts = simulate_observation(
                            psf_model, streams, background_rms=NOMINAL_BACKGROUND_RMS
                        )
                        save(counts, psf_cond, 1, {}, psf_fwhm=psf_fwhm)
    finally:
        np.random.set_state(previous)
    manifest = dict(
        version=2,
        campaign=campaign,
        namespace=namespace_pair,
        commit=commit,
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        packages=info,
        shape=[150, 150],
        dtype="float32",
        nominal_host=HOST,
        nominal_background_rms=NOMINAL_BACKGROUND_RMS,
        nominal_psf_fwhm=NOMINAL_PSF_FWHM,
        conditions=list(active_conditions),
        streams=metadata,
        images=rows,
    )
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    marker.unlink()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=lambda v: Path(v).expanduser())
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument(
        "--smoke", action="store_true", help="Use the development seed namespace"
    )
    parser.add_argument(
        "--include-observational",
        action="store_true",
        help="Include bkg_002, bkg_003, psf_012, and psf_016 conditions (11 total).",
    )
    parser.add_argument(
        "--seed-namespace",
        nargs=2,
        type=int,
        metavar=("ROOT", "SUB"),
        default=None,
        help="Generate a disjoint holdout campaign using SeedSequence([ROOT, SUB, group]).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    generate(
        args.output,
        args.groups,
        args.smoke,
        include_observational=args.include_observational,
        seed_namespace=tuple(args.seed_namespace) if args.seed_namespace is not None else None,
    )
