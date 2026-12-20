# Real-CPython sandbox image for executing agent-generated lenstronomy code (V2).
#
# Agreed 2026-07-11: self-hosted Docker image with lenstronomy pre-installed is the
# execution/validation backend (Pydantic's Monty can't import native libs). The agent
# writes generated code to /work/prog.py and the sandbox runs it isolated; the script
# saves its image to $DLENS_OUTPUT (/work/output.npy), which is read back for validation.
#
# NOTE: lenstronomy==1.9.2 is old and dependency-heavy. The pins below are VERIFIED
# working on Python 3.10 (numpy<2, scipy<1.14, astropy<6 -> scipy 1.13.x, astropy
# 5.3.x): newer astropy removes `isiterable`, which lenstronomy 1.9.2 imports, and
# newer scipy drops APIs it uses. Keep these pins in sync if the lenstronomy pin moves.

FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d

# Install git only for the pinned source checkouts below. The base image is
# deliberately not upgraded here: security updates arrive with a reviewed digest bump.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
    && rm -rf /var/lib/apt/lists/*

ARG COLOSSUS_VERSION=1.4.2
ARG PYHALO_COMMIT=64582dbd2342c31f6f40c5b4657955ad483e78e7
ARG DEEPLENSESIM_COMMIT=a0c01910820a1c30593c56e728c7fdb3ac3701b4
ARG LENSTRONOMY_VERSION=1.9.2
ARG NUMPY_VERSION=1.26.4
ARG SCIPY_VERSION=1.13.1
ARG ASTROPY_VERSION=5.3.4

# Core scientific stack + lenstronomy (exact versions verified against the baseline render).
RUN pip install --no-cache-dir \
        --timeout 120 --retries 5 \
        "numpy==${NUMPY_VERSION}" "scipy==${SCIPY_VERSION}" "astropy==${ASTROPY_VERSION}" "pyerfa==2.0.1.5" \
        "colossus==${COLOSSUS_VERSION}" "lenstronomy==${LENSTRONOMY_VERSION}"

# Substructure realizations (pyHalo) + the DeepLenseSim convenience wrapper (`deeplense`).
# pyHalo is pinned to a 2022-era commit and installed editable: DeepLenseSim's
# lens.py does `from pyHalo.preset_models import CDM`, which current pyHalo no
# longer exports, later 2022 commits need a newer lenstronomy (gnfw profile), and
# a non-editable install of this vintage drops subpackages (pyHalo.Cosmology).
RUN git init /opt/pyHalo \
    && cd /opt/pyHalo \
    && git remote add origin https://github.com/dangilman/pyHalo.git \
    && git fetch --depth=1 origin "${PYHALO_COMMIT}" \
    && git checkout --detach FETCH_HEAD \
    && pip install --no-cache-dir --timeout 120 --retries 5 -e /opt/pyHalo
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
    "git+https://github.com/mwt5345/DeepLenseSim.git@${DEEPLENSESIM_COMMIT}"

# Fixed, trusted DeepLenseSim renderer (outside /work, root-owned, read-only to sandbox).
COPY render_deeplense.py /opt/dlens/render_deeplense.py
RUN chmod 0644 /opt/dlens/render_deeplense.py
COPY smoke_test.py /opt/dlens/smoke_test.py

# Untrusted generated code runs as a non-root user.
RUN useradd -m -u 10001 sandbox
USER sandbox
WORKDIR /work

# Provenance labels: versions baked into the image so `docker image inspect`
# can report the exact stack that produced any sandbox result.
LABEL org.dlens.lenstronomy.version="${LENSTRONOMY_VERSION}" \
      org.dlens.colossus.version="${COLOSSUS_VERSION}" \
      org.dlens.numpy.version="${NUMPY_VERSION}" \
      org.dlens.scipy.version="${SCIPY_VERSION}" \
      org.dlens.astropy.version="${ASTROPY_VERSION}" \
      org.dlens.pyhalo.commit="${PYHALO_COMMIT}" \
      org.dlens.deeplensesim.commit="${DEEPLENSESIM_COMMIT}"

# Sanity check: the stack imports.
CMD ["python", "-c", "import lenstronomy, numpy, scipy, astropy; print('lenstronomy sandbox OK')"]
