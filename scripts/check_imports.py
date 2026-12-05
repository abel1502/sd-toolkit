import ast
import sys
import pathlib

GROUP_NAMES = ["stdlib", "third-party", "own"]


def module_group(name: str, level: int) -> int:
    if level > 0 or name.split(".")[0] in ("sd_toolkit", "tests"):
        return 2
    if name.split(".")[0] in sys.stdlib_module_names or name == "__future__":
        return 0
    return 1


def stmt_groups(stmt: ast.stmt) -> set[int]:
    result = set()
    for node in ast.walk(stmt):
        if isinstance(node, ast.Import):
            result |= {module_group(a.name, 0) for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            result.add(module_group(node.module or "", node.level))
    return result


def is_import_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(stmt, (ast.If, ast.Try)):
        body = [s for s in ast.walk(stmt) if isinstance(s, ast.stmt) and s is not stmt]
        return bool(body) and all(isinstance(s, (ast.Import, ast.ImportFrom, ast.Pass)) or
                                  (isinstance(s, ast.Expr)) for s in body) and bool(stmt_groups(stmt))
    return False


def check(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    stmts = list(tree.body)
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(getattr(stmts[0], "value", None), ast.Constant):
        stmts = stmts[1:]
    header = []
    for s in stmts:
        if not is_import_stmt(s):
            break
        header.append(s)

    problems = []
    seen: list[int] = []
    prev = None
    for s in header:
        groups = stmt_groups(s)
        if len(groups) > 1:
            problems.append(f"{s.lineno}: mixes groups {[GROUP_NAMES[g] for g in sorted(groups)]}")
            continue
        (g,) = groups
        if prev is not None:
            between = lines[prev.end_lineno:s.lineno - 1]
            blanks = sum(1 for l in between if not l.strip())
            pg = seen[-1]
            if g == pg and blanks:
                problems.append(f"{s.lineno}: blank line inside the {GROUP_NAMES[g]} group")
            elif g != pg:
                if g < pg or g in seen:
                    problems.append(f"{s.lineno}: {GROUP_NAMES[g]} import after {GROUP_NAMES[pg]} imports")
                elif blanks != 1:
                    problems.append(f"{s.lineno}: {blanks} blank lines between {GROUP_NAMES[pg]} and {GROUP_NAMES[g]} groups")
        seen.append(g)
        prev = s
    return problems


root = pathlib.Path(sys.argv[1])
for path in sorted(root.rglob("*.py")):
    if any(part in (".venv", "old", "node_modules", "__pycache__", "widget_svelte") for part in path.parts):
        continue
    for p in check(path):
        print(f"{path.relative_to(root)}:{p}")
