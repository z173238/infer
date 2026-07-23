import ast
from pathlib import Path


ROMA_ROOT = Path(__file__).resolve().parents[1] / "model" / "third_party" / "ROMA"


def test_roma_python_sources_do_not_import_external_top_level_package():
    offenders = []

    for path in ROMA_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name == "roma" for alias in node.names):
                    offenders.append(f"{path.relative_to(ROMA_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                if node.module == "roma" or (node.module or "").startswith("roma."):
                    offenders.append(f"{path.relative_to(ROMA_ROOT)}:{node.lineno}")

    assert offenders == []
