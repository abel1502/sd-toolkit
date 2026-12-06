import cyclopts


app = cyclopts.App(name="lora", help="LoRA file utilities.")

# Commands are imported only when invoked, to keep the CLI fast. Their help is given here so that listing them
# doesn't import them either
app.command(
    "sd_toolkit.cli.lora.prune_tags:prune_tags",
    name="prune-tags",
    alias="prune_tags",
    help="Copy a .safetensors LoRA with its training tag data stripped.",
)
app.command(
    "sd_toolkit.cli.lora.publish_hf:publish_hf",
    name="publish-hf",
    alias="publish_hf",
    help="Upload a LoRA with its metadata, preview and gallery to a Hugging Face repository.",
)


__all__ = [
    "app",
]
