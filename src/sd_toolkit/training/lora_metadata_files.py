import typing
import pathlib
import re
import json

from loguru import logger

from sd_toolkit.tags import Tag, Tags, TagsLike


MODEL_SUFFIXES = re.compile(r"\.safetensors|\.pt|\.ckpt")


type BaseModel = typing.Literal["sd", "sdxl", "anima", "Unknown"] | str


CIVITAI_INFO_SUFFIX: typing.Final[str] = ".civitai.info"
JSON_SUFFIX: typing.Final[str] = ".json"


def _split_triggers(triggers: TagsLike) -> list[str]:
    # Note: The order matters (e.g. the main trigger goes first), but `Tags` are always sorted
    if isinstance(triggers, str) and not re.search(r"::|{|}", triggers):
        return list(dict.fromkeys(filter(None, map(str.strip, triggers.split(",")))))
    if isinstance(triggers, (str, dict, Tag, Tags)):
        return [tag.tag for tag in Tags.cast(triggers)]
    return [tag if isinstance(tag, str) else Tag.cast(tag).tag for tag in triggers]


def make_metadata(name: str, triggers: TagsLike, base_model: BaseModel) -> dict[str, dict[str, typing.Any]]:
    """
    The contents of the metadata files of a LoRA, by their suffixes.
    
    :param triggers: The order is kept, unless they're given as `Tags`. The strings of a list are kept whole, so each
        may consist of several tags.
    """

    words = _split_triggers(triggers)

    return {
        CIVITAI_INFO_SUFFIX: dict(
            name=name,
            trainedWords=words,
            baseModel=base_model,
            abel_generated=True,
        ),
        JSON_SUFFIX: {
            "description": "",
            # Must be one of Forge's presets for its filter to work
            "sd version": "xl" if base_model == "sdxl" else base_model,
            "activation text": ", ".join(word.strip().rstrip(",") for word in words),
            "preferred weight": 0,
            "notes": ""
        },
    }


def write_metadata_for(
    lora_path: pathlib.Path | str,
    triggers: TagsLike,
    base_model: BaseModel,
    overwrite: bool = False,
) -> bool:
    """
    Writes the `.civitai.info` and `.json` files of a LoRA (see `make_metadata`).
    
    :param overwrite: Replace the existing files that are different. Otherwise, they're left alone with a warning.
    :returns: Whether both files are up to date now.
    """
    
    if isinstance(lora_path, str):
        lora_path = pathlib.Path(lora_path)
    
    if not MODEL_SUFFIXES.fullmatch(lora_path.suffix):
        raise ValueError(f"LoRA file has unknown suffix: {lora_path}")
    
    up_to_date = True
    for suffix, contents in make_metadata(lora_path.stem, triggers, base_model).items():
        path = lora_path.with_suffix(suffix)
        
        if path.exists():
            try:
                if json.loads(path.read_text(encoding="utf-8")) == contents:
                    continue
            except ValueError:
                pass
            
            if not overwrite:
                logger.warning(f"{path} already exists with different contents, and overwrite is not specified")
                up_to_date = False
                continue
            logger.info(f"{path} already exists, overwriting")
        
        with path.open("w", encoding="utf-8") as f:
            json.dump(contents, f, indent=4)
    
    return up_to_date


def write_metadata_for_all(
    lora_dir: pathlib.Path | str,
    triggers: TagsLike,
    base_model: BaseModel,
    overwrite: bool = False,
    pred: typing.Callable[[pathlib.Path], bool] = lambda path: True,
) -> int:
    processed: int = 0
    
    if isinstance(lora_dir, str):
        lora_dir = pathlib.Path(lora_dir)
    
    for lora_path in lora_dir.iterdir():
        if not MODEL_SUFFIXES.fullmatch(lora_path.suffix):
            continue
        
        if not pred(lora_path):
            continue
        
        if write_metadata_for(lora_path, triggers, base_model, overwrite=overwrite):
            processed += 1
    
    return processed


__all__ = [
    "CIVITAI_INFO_SUFFIX",
    "JSON_SUFFIX",
    "make_metadata",
    "write_metadata_for",
    "write_metadata_for_all",
]
