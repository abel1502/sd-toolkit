import typing
import pathlib
import sys
import re

import cyclopts
from cyclopts import Parameter, Group, validators
from rich.console import Console
from rich.markup import escape

from sd_toolkit.tags import Tags
from sd_toolkit.config import Config
from sd_toolkit.training.lora_file import (
    PatternMode,
    TagFilter,
    TagPruneResult,
    RedactionMessage,
    default_redaction_message,
    prune_tags_in_file,
)


app = cyclopts.App(name="lora", help="LoRA file utilities.")

_console = Console()
_err_console = Console(stderr=True)

_selection_group = Group("Tag selection", validator=validators.MutuallyExclusive())
_mode_group = Group("Pattern mode", validator=validators.MutuallyExclusive())


def _error(message: str) -> typing.NoReturn:
    _err_console.print(f"[red]Error:[/] {escape(message)}")
    sys.exit(1)


def _split_patterns(patterns: list[str], mode: PatternMode) -> list[str]:
    """Each pattern may hold several tags, in any format `Tags.cast` accepts (e.g. "a, b, c")"""

    # Commas and braces mean something else in regular expressions
    if mode == PatternMode.REGEX:
        return patterns
    return list(dict.fromkeys(str(tag) for pattern in patterns for tag in Tags.cast(pattern)))


def _print_tags(title: str, style: str, tags: dict[str, int]) -> None:
    _console.print(f"[bold {style}]{title} ({len(tags)}):[/]", end=" ")
    if not tags:
        _console.print("[dim]none[/]")
        return
    _console.print(", ".join(f"[{style}]{escape(tag)}[/] [dim]({count})[/]" for tag, count in tags.items()))


def _print_report(result: TagPruneResult) -> None:
    _print_tags("Dropped", "red", result.dropped)
    _print_tags("Kept", "green", result.kept)
    _print_tags("Added", "cyan", result.added)


def _print_leftovers(result: TagPruneResult) -> None:
    if not result.leftovers:
        return
    _err_console.print("[bold yellow]Warning:[/] dropped tags still appear elsewhere in the metadata:")
    for occurrence in result.leftovers:
        _err_console.print(f"  [red]{escape(occurrence.tag)}[/] in [cyan]{escape(occurrence.location)}[/]")


@app.command(alias="prune_tags")
def prune_tags(
    input: typing.Annotated[pathlib.Path, Parameter(validator=validators.Path(exists=True, dir_okay=False))],
    output: typing.Annotated[pathlib.Path | None, Parameter(alias="-o")] = None,
    *,
    keep: typing.Annotated[list[str] | None, Parameter(group=_selection_group, consume_multiple=True, negative="")] = None,
    drop: typing.Annotated[list[str] | None, Parameter(group=_selection_group, consume_multiple=True, negative="")] = None,
    keep_all: typing.Annotated[bool, Parameter(group=_selection_group, negative="")] = False,
    drop_all: typing.Annotated[bool, Parameter(group=_selection_group, negative="")] = False,
    mode: typing.Annotated[PatternMode | None, Parameter(group=_mode_group)] = None,
    glob: typing.Annotated[bool, Parameter(alias="-g", group=_mode_group, negative="")] = False,
    regex: typing.Annotated[bool, Parameter(alias="-r", group=_mode_group, negative="")] = False,
    message: typing.Annotated[str | None, Parameter(alias="-m", negative_none="no-")] = "auto",
    overwrite: typing.Annotated[bool, Parameter(negative="")] = False,
    dry_run: typing.Annotated[bool, Parameter(negative="")] = False,
    quiet: typing.Annotated[int, Parameter(alias="-q", count=True)] = 0,
) -> None:
    """
    Copy a .safetensors LoRA with its training tag data stripped.

    If no tag selection is given, the one from the user configuration is used (``lora_prune_tags_filter``).

    Parameters
    ----------
    input
        The LoRA file.
    output
        Where to write the result. Defaults to the input with ``_pruned`` appended to the stem.
    keep
        Tags to keep, dropping all others. Except in regex mode, each argument may hold several (comma-separated or
        hierarchical) tags.
    drop
        Tags to drop, keeping all others. Except in regex mode, each argument may hold several (comma-separated or
        hierarchical) tags.
    keep_all
        Keep all tags.
    drop_all
        Drop all tags.
    mode
        How to interpret the tags in ``--keep`` / ``--drop``. Defaults to literal.
    glob
        Shorthand for ``--mode glob``.
    regex
        Shorthand for ``--mode regex``.
    message
        The tag added to say that tags were redacted, if any were. "auto" means "other tags redacted as a
        precaution", or "tags redacted as a precaution" if all of a dataset directory's tags were dropped.
    overwrite
        Allow overwriting an existing output file (including the input itself).
    dry_run
        Only report which tags would be dropped, kept and added.
    quiet
        Don't print the report. Twice to hide the warnings as well (errors are always shown).
    """

    if output is None:
        output = input.with_stem(input.stem + "_pruned")

    if not dry_run and not overwrite and output.exists():
        _error(f"{output} already exists, pass --overwrite to replace it")

    patterns = keep if keep is not None else drop
    pattern_mode = PatternMode.GLOB if glob else PatternMode.REGEX if regex else mode
    if pattern_mode is not None and patterns is None:
        _error("The pattern mode only applies to --keep and --drop")

    redaction_message: RedactionMessage | None = default_redaction_message if message == "auto" else message

    try:
        if patterns is not None:
            pattern_mode = pattern_mode or PatternMode.LITERAL
            tag_filter = TagFilter(_split_patterns(patterns, pattern_mode), mode=pattern_mode, keep=keep is not None)
        elif keep_all:
            tag_filter = TagFilter.keep_all()
        elif drop_all:
            tag_filter = TagFilter.drop_all()
        else:
            tag_filter = Config.get().lora_prune_tags_filter
        result = prune_tags_in_file(input, output, tag_filter, message=redaction_message, dry_run=dry_run)
    except (ValueError, re.PatternError) as e:
        _error(str(e))

    if quiet < 2:
        _print_leftovers(result)

    if quiet < 1:
        _print_report(result)
        if dry_run:
            _console.print("[yellow]Dry run, nothing written[/]")
        else:
            _console.print(f"Written to {escape(str(output))}")


__all__ = [
    "app",
]
