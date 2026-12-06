import typing
import pathlib
import glob
import re

import attrs
from cyclopts import Parameter, validators
from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete
from huggingface_hub.errors import HfHubHTTPError, HFValidationError
from rich.markup import escape

from sd_toolkit.config import Config
from sd_toolkit.cli._common import console, error


_existing_file = validators.Path(exists=True, dir_okay=False)


@attrs.frozen
class _Upload:
    local: pathlib.Path
    remote: str


def _natural_key(path: pathlib.Path) -> list[str | int]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(path))]


def _expand_gallery(patterns: list[str]) -> list[pathlib.Path]:
    """The files matched by the patterns, in the order of the patterns, each pattern's matches sorted naturally"""

    # Deduplicated by the resolved path, since the patterns may overlap
    result: dict[pathlib.Path, pathlib.Path] = {}
    for pattern in patterns:
        matches = [path for path in map(pathlib.Path, glob.glob(pattern, recursive=True)) if path.is_file()]
        if not matches:
            error(f"Gallery pattern {pattern!r} matches no files")
        for path in sorted(matches, key=_natural_key):
            result.setdefault(path.resolve(), path)
    return list(result.values())


def _normalize_directory(directory: str) -> str:
    parts = [part for part in re.split(r"[/\\]+", directory) if part]
    if any(part in (".", "..") for part in parts):
        error(f"Invalid directory within the repository: {directory!r}")
    return "/".join(parts)


def _default_file(
    explicit: pathlib.Path | None,
    skip: bool,
    default: pathlib.Path,
    what: str,
    skip_flag: str,
) -> pathlib.Path | None:
    if skip:
        if explicit is not None:
            error(f"{skip_flag} contradicts an explicit {what} path")
        return None
    if explicit is not None:
        return explicit
    if not default.is_file():
        error(f"{default} not found, give the {what} path explicitly or pass {skip_flag}")
    return default


def publish_hf(
    model: typing.Annotated[pathlib.Path, Parameter(validator=_existing_file)],
    directory: str,
    *,
    metadata: typing.Annotated[pathlib.Path | None, Parameter(validator=_existing_file)] = None,
    preview: typing.Annotated[pathlib.Path | None, Parameter(validator=_existing_file)] = None,
    no_metadata: typing.Annotated[bool, Parameter(negative="")] = False,
    no_preview: typing.Annotated[bool, Parameter(negative="")] = False,
    readme: typing.Annotated[pathlib.Path | None, Parameter(validator=_existing_file)] = None,
    gallery: typing.Annotated[list[str] | None, Parameter(alias="-g", consume_multiple=True, negative="")] = None,
    repo: typing.Annotated[str | None, Parameter(alias="--repo-id")] = None,
    name: typing.Annotated[str | None, Parameter(alias="-n")] = None,
    message: typing.Annotated[str | None, Parameter(alias="-m")] = None,
    overwrite: typing.Annotated[bool, Parameter(negative="")] = False,
    dry_run: typing.Annotated[bool, Parameter(negative="")] = False,
) -> None:
    """
    Upload a LoRA with its metadata, preview and gallery to a Hugging Face repository.

    The files are uploaded into ``directory`` in a single commit, named after the model: ``<name>.safetensors``,
    ``<name>.json``, ``<name>.preview.png``, plus ``README.md`` and ``gallery/01.png``, ``gallery/02.png``, ...
    (the preview and gallery images keep their own extensions). The Hugging Face token is taken from the user
    configuration (``huggingface_token``).

    Parameters
    ----------
    model
        The .safetensors LoRA file.
    directory
        The directory within the repository, e.g. ``anima/style/ArtistName``.
    metadata
        The JSON metadata file. Defaults to the model path with a ``.json`` extension.
    preview
        The preview image. Defaults to the model path with a ``.preview.png`` extension.
    no_metadata
        Don't upload a metadata file.
    no_preview
        Don't upload a preview image.
    readme
        A readme to upload as ``README.md`` in the directory.
    gallery
        Glob patterns (``**`` is supported) of example images, uploaded into ``<directory>/gallery`` and numbered in
        the order of the patterns (each pattern's matches sorted by name).
    repo
        The repository id, e.g. ``username/loras``. Defaults to ``huggingface_lora_repo`` from the user configuration.
    name
        The model name, used for the names of the uploaded files and the commit message. Defaults to the stem of
        the model file.
    message
        The commit message. Defaults to ``Upload <name>``.
    overwrite
        Allow replacing files that already exist in the repository. Gallery images left over from a previous
        upload (when the new gallery is smaller) are deleted.
    dry_run
        Only show what would be uploaded.
    """

    metadata = _default_file(metadata, no_metadata, model.with_suffix(".json"), "metadata", "--no-metadata")
    preview = _default_file(preview, no_preview, model.with_suffix(".preview.png"), "preview", "--no-preview")

    directory = _normalize_directory(directory)
    name = name if name is not None else model.stem
    if not name or "/" in name or "\\" in name:
        error(f"Invalid model name: {name!r}")
    message = message if message is not None else f"Upload {name}"
    gallery_files = _expand_gallery(gallery or [])

    try:
        config = Config.get()
        repo = repo if repo is not None else config.huggingface_lora_repo
        token = config.huggingface_token
    except ValueError as e:
        error(str(e))

    prefix = f"{directory}/" if directory else ""
    gallery_prefix = f"{prefix}gallery/"

    uploads = [_Upload(model, f"{prefix}{name}.safetensors")]
    if metadata is not None:
        uploads.append(_Upload(metadata, f"{prefix}{name}.json"))
    if preview is not None:
        uploads.append(_Upload(preview, f"{prefix}{name}.preview{preview.suffix.lower()}"))
    if readme is not None:
        uploads.append(_Upload(readme, f"{prefix}README.md"))
    width = max(2, len(str(len(gallery_files))))
    for i, path in enumerate(gallery_files, start=1):
        uploads.append(_Upload(path, f"{gallery_prefix}{i:0{width}}{path.suffix.lower()}"))

    api = HfApi(token=token)
    try:
        # The commit is based on this revision, so that it fails rather than overwrites whatever is pushed meanwhile
        revision = api.repo_info(repo).sha
        existing = set(api.list_repo_files(repo, revision=revision))
    except (HfHubHTTPError, HFValidationError) as e:
        error(str(e))

    targets = {upload.remote for upload in uploads}
    replaced = sorted(targets & existing)
    stale_gallery = sorted(path for path in existing if path.startswith(gallery_prefix) and path not in targets)

    if not overwrite and (replaced or stale_gallery):
        error(
            f"These files already exist in {repo}, pass --overwrite to replace them: "
            + ", ".join(replaced + stale_gallery)
        )

    console.print(f"[bold]{escape(message)}[/] [dim]→ {escape(repo)}[/]")
    for upload in uploads:
        status = " [yellow](replaced)[/]" if upload.remote in existing else ""
        console.print(f"  [green]+[/] {escape(upload.remote)}{status} [dim]← {escape(str(upload.local))}[/]")
    for path in stale_gallery:
        console.print(f"  [red]-[/] {escape(path)}")

    if dry_run:
        console.print("[yellow]Dry run, nothing uploaded[/]")
        return

    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(path_in_repo=upload.remote, path_or_fileobj=upload.local) for upload in uploads
    ]
    operations += [CommitOperationDelete(path_in_repo=path) for path in stale_gallery]

    try:
        commit = api.create_commit(repo, operations, commit_message=message, parent_commit=revision)
    except (HfHubHTTPError, HFValidationError) as e:
        error(str(e))

    console.print(f"Committed: {escape(commit.commit_url)}")


__all__ = [
    "publish_hf",
]
