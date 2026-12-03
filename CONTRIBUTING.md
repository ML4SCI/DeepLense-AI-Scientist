# Contributing to DeepLense AI Scientist

Thanks for helping. This page covers how to pick up work and what a pull request needs before it can be merged.

## Picking up an issue

- Comment on the issue first and wait to be assigned before you start.
- One assigned issue per person at a time.
- An assigned issue with no activity for 2 weeks may be reassigned.

## Before you start

- Search open issues and pull requests first; someone may already be working on it.
- If two pull requests fix the same thing, the earlier one gets priority.
- Open an issue to discuss first before changing behavior, the methodology or dependencies.

## Setup and checks

Run what CI runs (CI uses Python 3.12):

```bash
uv sync                          # install everything
uv run pytest                    # full offline test suite
uv run ruff check <your files>   # lint the files you changed
```

CI lints a fixed list of modules (see `.github/workflows/`), and those must pass. A whole-repo `ruff check` also reports a few warnings in older scripts; you don't need to fix those in an unrelated pull request.

## Pull requests

- Keep each pull request small and focused: one issue per pull request.
- Bug fixes need a regression test that fails without the fix.
- Use a conventional title, e.g. `fix(agents): stop the experiment loop cleanly on invalid planner params`, `docs: ...` or `test: ...`.
- Put `Fixes #N` in the description, so the issue closes when the pull request is merged.

## CI and review

- CI for first-time contributors needs a maintainer to approve it, so it may take a few days to run.
- Pull requests with no response to review comments for 30 days may be closed.
