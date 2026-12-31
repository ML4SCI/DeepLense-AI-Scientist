"""Scripts must publish result JSON through the atomic text writer."""

import ast
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _json_dump_calls(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "dump"
            and isinstance(func.value, ast.Name)
            and func.value.id == "json"
        ):
            lines.append(node.lineno)
    return lines


def test_scripts_write_json_atomically():
    offenders = []
    for path in sorted(SCRIPTS_DIR.glob("*.py")):
        for lineno in _json_dump_calls(path):
            offenders.append(f"{path.name}:{lineno}")
    assert not offenders, (
        "Scripts must use _write_text_atomic with json.dumps instead of json.dump: "
        + ", ".join(offenders)
    )
