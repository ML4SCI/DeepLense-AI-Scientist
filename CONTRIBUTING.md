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

- Fork the repo to your profile
- Copy link of your fork repo and clone on your terminal using command in whichever folder you want:

```bash
git clone <Your link>
cd <repo-name>
```

- Add the original repo as `upstream`:

```bash
git remote add upstream https://github.com/ML4SCI/DeepLense-AI-Scientist.git
```

- Create a branch from an up-to-date main:

```bash
git checkout main
git pull upstream main
git checkout -b <your-branch-name>
```

- Install `uv` and the dependencies by following the install steps in the [README](README.md#quick-start). Skip its `git clone` command, since you already cloned your fork.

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
