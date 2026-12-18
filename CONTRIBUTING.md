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

## Getting the code

1. Fork the repository on GitHub, then clone your fork:

   ```bash
   git clone https://github.com/<your-username>/DeepLense-AI-Scientist.git
   cd DeepLense-AI-Scientist
   ```

2. Add the original repository as `upstream`:

   ```bash
   git remote add upstream https://github.com/ML4SCI/DeepLense-AI-Scientist.git
   ```

3. Create a branch from an up-to-date `main`:

   ```bash
   git checkout main
   git pull upstream main
   git checkout -b <your-branch-name>
   ```

4. Install `uv` and the dependencies with the README's [Quick start](README.md#quick-start), skipping its `git clone` step.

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
- Once CI runs, a **pr-checks** comment on your pull request shows the lint and test results, including the names of any failed tests. It updates after every push.
- When a maintainer is waiting for you to reply or push, they add the `waiting on author` label. After 14 days with no reply or push from you, a bot posts a reminder; after 30 days the issue or pull request is closed. Replying or pushing stops the clock. A closed item can be reopened when you pick it up again.

## Community

- For questions about this repository, use GitHub issues and pull requests: comment on the issue or pull request you're working on, or open a new issue.
- The [ML4SCI Gitter channel](https://matrix.to/#/#ML4SCI_general:gitter.im) is where students chat with each other.
- To reach the mentors, email [ml4-sci@cern.ch](mailto:ml4-sci@cern.ch).
