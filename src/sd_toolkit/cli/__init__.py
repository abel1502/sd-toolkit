import cyclopts

from sd_toolkit.cli import lora


app = cyclopts.App(name="sdt", help="SD-Toolkit command line utilities.")
app.command(lora.app)


def main() -> None:
    app()


__all__ = [
    "app",
    "main",
]
