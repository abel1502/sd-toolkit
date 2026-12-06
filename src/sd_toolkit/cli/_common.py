import typing
import sys

from rich.console import Console
from rich.markup import escape


console = Console()
err_console = Console(stderr=True)


def error(message: str) -> typing.NoReturn:
    err_console.print(f"[red]Error:[/] {escape(message)}")
    sys.exit(1)


def warn(message: str) -> None:
    err_console.print(f"[bold yellow]Warning:[/] {escape(message)}")


__all__ = [
    "console",
    "err_console",
    "error",
    "warn",
]
