# Code check corpus

`cases.json` holds programs for the lenstronomy code check
(`dlens.tools._code_param_check.compare_code_to_params`), collected from the
reviews of the code check pull requests since December 2026. An
`issue_<N>.json` file next to it adds the cases for issue #N. All files
together are the corpus.

- `expect: "fail"`: the check must not pass the program. Either it
  changes a parameter at run time, or it does something the check can't prove
  harmless, which the check should report as unresolved.
- `expect: "pass"`: ordinary code that should pass.

Every case is built from `program` (the same image model program as
`tests/test_code_param_check.py`) and checked against `params`:

| `kind` | Program |
|---|---|
| `insert` | `code` inserted on its own lines before the `anchor` line (`image = image_model.image(`) |
| `replace` | the first occurrence of `old` replaced by `new` |
| `program` | `code` on its own |

Code is stored as a list of lines.

## Running it

```bash
uv run python scripts/code_check_corpus.py run                 # the installed code check
uv run python scripts/code_check_corpus.py run --src path/to/src --out base.json
uv run python scripts/code_check_corpus.py compare base.json head.json
```

`run` prints the number of false passes, false failures and crashes. `compare`
exits with 1 when a case that must not pass, and that the base run does not
pass, passes in the head run: a new false pass. It also exits with 1 when a
case is missing from either run. Fixed false passes, new false failures and new
crashes are listed too but don't fail it. With `--base-corpus` (the base
branch's `cases.json`), `compare` also fails when a base case was removed or
changed, when `program`, `params` or `anchor` changed, or when that file
doesn't exist. Both `--corpus` and `--base-corpus` take the path of a
`cases.json` and read the issue files next to it, too.

The `CI (code check corpus)` workflow runs both commands on every pull request
that touches the code check, with the base branch as the base run and the base
branch's corpus as `--base-corpus`. It uses the base branch's copy of
`scripts/code_check_corpus.py` for every step, on the pull request's cases, so
a change to the runner only takes effect in this check after it merges (its
tests in `tests/test_code_check_corpus.py` run on the pull request as usual).
New crashes and new false failures show up as warnings on the pull request.

The corpus is not a pass rate: most `fail` cases were written to break the
check, and some of them still pass today. Those are known gaps, so the
gate only blocks new ones.

## Adding cases

Existing cases can only be added to: removing or changing one (including its
`expect` label) fails the check, so a change can't hide a regression by editing
the corpus. If an existing case really is mislabelled, a maintainer reviews
that change by hand.

New cases go into `issue_<N>.json`, where N is the number of the issue that the
pull request is for. Create the file if it isn't there yet:

```json
{
 "cases": [
  {
   "id": "1213-01",
   "label": "a short description of what the program does",
   "kind": "insert",
   "expect": "fail",
   "code": [
    "kwargs_lens[0]['theta_E'] = 9.9"
   ]
  }
 ]
}
```

The `id` is the issue number and a counter (`1213-01`, `1213-02`, ...), so two
pull requests for different issues never need the same id or change the same
file. `program`, `params` and `anchor` stay in `cases.json`. A pull request that
closes a false pass should add the case it fixes, so the fix stays fixed.

A pull request that already adds its cases to `cases.json` (`c1183`, ...) can
leave them there. Both ways are checked the same.
