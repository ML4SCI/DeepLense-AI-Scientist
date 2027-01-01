# Security policy

## Reporting a vulnerability

Please don't report security problems in public issues, pull requests or discussions.

Report them privately instead:

- **Preferred:** open the repository's **Security** tab and choose **Report a vulnerability**. Only the maintainers can see the report.
- **If that option isn't available:** email aatmajsalunke@yahoo.com.

Please include:

- the affected file or files, and the commit you tested;
- the smallest steps that reproduce the problem;
- what an attacker could do, and what they would need first (for example, write access to a dataset folder, or control of the model's output);
- a suggested fix, if you have one.

Use fake values for any API keys, tokens or personal data in your report.

## What happens next

- We aim to acknowledge your report within 7 days and to agree on a fix and a timeline with you.
- Fixes go to `main`. The release tags `dlens-aaai-fss-2026` and `agent-reliability-e1` are frozen records of published results and won't be patched, so use `main` if a fix affects you.
- If you'd like, we'll credit you in the fix or the advisory.
- Please wait until a fix is merged, or 90 days have passed, before disclosing details publicly.

## Scope

DeepLense AI Scientist is a research tool that runs on your own machine. To judge impact, it helps to know what we treat as untrusted and what we trust.

**Untrusted:**

- anything a language model produces: generated code, tool-call arguments and plans;
- data files, datasets and checkpoints that came from someone else.

**Trusted:** what you configure yourself, such as command-line flags, environment variables, dataset paths you pass in, and Slurm job settings. A problem that needs one of these to be malicious is usually hardening, not a vulnerability. Hardening reports are still welcome as ordinary issues.

Reports are most useful for:

- **Running model-generated code.** `DockerSandbox` isolation covers network, memory and process limits, the job directory, reading output, and timeouts. `LocalSandbox` runs code directly on the host and is meant only for tests.
- **Loading files:** `.npy` images, dataset folders and model checkpoints.
- **Model tool calls** that reach files or settings they shouldn't.
- **API keys:** where they can end up, such as logs, error messages, child processes and saved results.
- **CI workflows:** secrets, and code from pull requests.

Usually out of scope:

- problems that need an attacker who already controls your machine or account;
- vulnerabilities in a dependency with no impact specific to this project (please report those upstream).
