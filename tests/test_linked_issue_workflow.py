"""Regression test for fork pull requests in the linked-issue workflow."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


# Run the workflow script against two fork PRs and track their real reminder path.
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required")
def test_fork_reminders_are_created_once_and_updated_after_linking():
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/linked-issue.yml"
    script = yaml.safe_load(workflow.read_text())["jobs"]["remind"]["steps"][0]["with"]["script"]
    harness = f"const script = {json.dumps(script)};\n" + """
      const calls = { listed: [], fetched: [], created: [], updated: [] };
      const bodies = { 3: 'No issue yet', 4: 'No issue yet' };
      const comments = { 3: [], 4: [] };
      const github = {
        rest: {
          pulls: {
            list: () => {},
            get: async ({ pull_number }) => {
              calls.fetched.push(pull_number);
              return { data: {
                number: pull_number, body: bodies[pull_number],
                user: { type: 'User', login: 'contributor' },
              } };
            },
          },
          issues: {
            listComments: () => {},
            createComment: async ({ issue_number, body }) => {
              calls.created.push(issue_number);
              comments[issue_number].push({
                id: issue_number, body, user: { login: 'github-actions[bot]' },
              });
            },
            updateComment: async ({ comment_id, body }) => {
              calls.updated.push(comment_id);
              comments[comment_id][0].body = body;
            },
          },
        },
        paginate: async (method, options) => {
          if (method === github.rest.pulls.list) {
            calls.listed.push(options.head);
            return [
              { number: 1, head: { sha: 'old', repo: { full_name: 'contributor/fork' } } },
              { number: 2, head: { sha: 'current', repo: { full_name: 'other/fork' } } },
              { number: 3, head: { sha: 'current', repo: { full_name: 'contributor/fork' } } },
              { number: 4, head: { sha: 'current', repo: { full_name: 'contributor/fork' } } },
            ];
          }
          return comments[options.issue_number];
        },
        graphql: async () => ({
          repository: { pullRequest: { closingIssuesReferences: { totalCount: 0 } } },
        }),
      };
      const context = {
        repo: { owner: 'ML4SCI', repo: 'DeepLense-AI-Scientist' },
        payload: {
          repository: { default_branch: 'main' },
          workflow_run: {
            pull_requests: [], head_sha: 'current', head_branch: 'fix',
            head_repository: { full_name: 'contributor/fork', owner: { login: 'contributor' } },
          },
        },
      };
      const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;
      const run = new AsyncFunction('github', 'context', 'core', script);
      (async () => {
        await run(github, context, { info: () => {}, warning: () => {} });
        await run(github, context, { info: () => {}, warning: () => {} });
        bodies[3] = 'Fixes #619';
        await run(github, context, { info: () => {}, warning: () => {} });
        console.log(JSON.stringify({ calls, comments }));
      })().catch((error) => { console.error(error); process.exitCode = 1; });
    """
    result = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=True)
    observed = json.loads(result.stdout)

    assert observed["calls"] == {
        "listed": ["contributor:fix"] * 3,
        "fetched": [3, 4] * 3,
        "created": [3, 4],
        "updated": [3],
    }
    assert "now links an issue" in observed["comments"]["3"][0]["body"]
    assert "doesn't link an issue yet" in observed["comments"]["4"][0]["body"]
