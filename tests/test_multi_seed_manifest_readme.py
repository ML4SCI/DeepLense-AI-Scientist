"""Regression coverage for the multi-seed artifact README encoding."""

import ast
from pathlib import Path


def test_multi_seed_artifact_readme_is_written_as_utf8() -> None:
    script = Path(__file__).parents[1] / "scripts" / "run_multi_seed.py"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    writes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "open"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "w"
        and "README.md" in ast.unparse(node.args[0])
    ]

    assert len(writes) == 1
    encoding = next(
        (keyword.value for keyword in writes[0].keywords if keyword.arg == "encoding"),
        None,
    )
    assert isinstance(encoding, ast.Constant)
    assert encoding.value == "utf-8"
