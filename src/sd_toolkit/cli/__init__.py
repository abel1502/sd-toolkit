import cyclopts


app = cyclopts.App(name="sdt", help="SD-Toolkit command line utilities.")
# Subcommands are imported lazily, see `sd_toolkit.cli.lora`
app.command("sd_toolkit.cli.lora:app", name="lora", help="LoRA file utilities.")


def main() -> None:
    app()


__all__ = [
    "app",
    "main",
]
