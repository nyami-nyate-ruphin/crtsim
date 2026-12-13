"""Dependency rules (spec, section 3.4), read from the import statements.

The key rule: agents import nothing from crtsim except `interfaces`, so they
cannot reach the ground truth.
"""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "crtsim"

# layer -> crtsim layers it must never import
FORBIDDEN = {
    "agents": {"world", "env", "evaluation", "experiments", "audit", "profiles", "config",
               "seeding", "viz"},
    "world": {"env", "agents", "evaluation", "experiments", "audit", "viz"},
    "profiles": {"env", "agents", "evaluation", "experiments", "audit", "viz"},
    "env": {"agents", "evaluation", "experiments", "audit", "viz"},
    "evaluation": {"world", "env", "agents", "experiments", "viz"},
    "audit": {"world", "agents", "experiments", "viz"},
    "interfaces": {"world", "env", "agents", "evaluation", "experiments", "audit", "profiles", "viz"},
    "viz": {"world", "env", "agents", "evaluation", "experiments", "audit", "profiles"},
}


def crtsim_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for name in names:
            parts = name.split(".")
            if parts[0] == "crtsim" and len(parts) > 1:
                found.add(parts[1])
    return found


def layer_of(path: Path) -> str:
    rel = path.relative_to(PACKAGE)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def test_dependency_rules():
    violations = []
    for path in PACKAGE.rglob("*.py"):
        layer = layer_of(path)
        bad = crtsim_imports(path) & FORBIDDEN.get(layer, set())
        if bad:
            violations.append(f"{path.relative_to(PACKAGE)} imports {sorted(bad)}")
    assert not violations, "\n".join(violations)


def test_agents_only_see_interfaces():
    for path in (PACKAGE / "agents").rglob("*.py"):
        assert crtsim_imports(path) <= {"interfaces", "agents"}, path.name


def test_registry_does_not_see_the_world():
    """Operator records hold only what customs knows (spec v2.0, 3.2)."""
    path = PACKAGE / "env" / "registry.py"
    assert not crtsim_imports(path) & {"world", "profiles"}
    for name in ("customs_env.py", "capacities.py", "legal_rules.py", "label_queue.py"):
        assert "world" not in crtsim_imports(PACKAGE / "env" / name), name
