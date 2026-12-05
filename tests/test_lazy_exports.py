import ast
import importlib
import pathlib

import sd_toolkit


def _type_checking_imports() -> dict[str, tuple[str, ...]]:
    tree = ast.parse(pathlib.Path(sd_toolkit.__file__).read_text(encoding="utf-8"))
    result: dict[str, tuple[str, ...]] = {}
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "typing.TYPE_CHECKING":
            for stmt in node.body:
                assert isinstance(stmt, ast.ImportFrom) and stmt.module is not None
                result[stmt.module] = tuple(alias.name for alias in stmt.names)
    return result


def test_type_checking_imports_match_lazy_table() -> None:
    assert _type_checking_imports() == sd_toolkit._LAZY_MODULES


def test_lazy_names_resolve() -> None:
    for module_name, names in sd_toolkit._LAZY_MODULES.items():
        module = importlib.import_module(module_name)
        for name in names:
            assert getattr(sd_toolkit, name) is getattr(module, name)


def test_all_names_resolve() -> None:
    for name in sd_toolkit.__all__:
        assert getattr(sd_toolkit, name, None) is not None, name
        assert name in dir(sd_toolkit)


def test_lazy_submodule_attribute() -> None:
    assert sd_toolkit.widgets is importlib.import_module("sd_toolkit.widgets")
