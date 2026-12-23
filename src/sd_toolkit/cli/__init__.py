import cyclopts


app = cyclopts.App(name="sdt", help="SD-Toolkit command line utilities.")
# Subcommands are imported lazily, see `sd_toolkit.cli.lora`
app.command("sd_toolkit.cli.lora:app", name="lora", help="LoRA file utilities.")
app.command(
    "sd_toolkit.cli.init:init",
    name="init",
    help="Create a LoRA workspace from the template, or add the missing parts to an existing one.",
)


def main() -> None:
    app()


__all__ = [
    "app",
    "main",
]
