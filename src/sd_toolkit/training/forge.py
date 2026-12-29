"""
Generating images in Stable Diffusion WebUI Forge (Neo) through its API, primarily the previews of LoRAs.
"""

import typing
import pathlib
import base64
import contextlib
import copy
import hashlib
import io
import json
import re
import shutil
import threading

import attrs
from attrs import define, field
from loguru import logger
from PIL import Image

from sd_toolkit.config import Config
from sd_toolkit.servers import ServerConfig, ServerError, ServerUnavailableError, LocalServer
from sd_toolkit.training.prompt import PromptChunk, PromptChunks, escape_weighting, PromptChanges, Prompt
if typing.TYPE_CHECKING:
    from sd_toolkit.training.loras import LoraFile


LORA_PLACEHOLDER: typing.Final[str] = "{lora}"
"""
Stands for the name of the LoRA in a `ForgeTemplate`.
"""
WEIGHT_PLACEHOLDER: typing.Final[str] = "{weight}"
"""
Stands for `ForgeTemplate.lora_weight` in its prompt.
"""

_STAGING_SUBDIR: typing.Final[str] = "_sd_toolkit_tmp"

_LORA_TAG: typing.Final[re.Pattern] = re.compile(r"<lora:([^:>]+)")

# The same as in Forge (`modules/infotext_utils.py`)
_INFOTEXT_PARAM: typing.Final[re.Pattern] = re.compile(r'\s*([\w\s\-\/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)')

# These are expected to be different in the generated image
_UNCHECKED_PARAMS: typing.Final[frozenset[str]] = frozenset({"Lora hashes", "Version"})

# The API's names of the parameters that are fields of `Prompt`
_PROMPT_PARAMS: typing.Final[dict[str, str]] = {
    "width": "Size",
    "height": "Size",
    "seed": "Seed",
    "steps": "Steps",
    "cfg_scale": "CFG scale",
    "sampler_name": "Sampler",
}


def _parse_parameters(text: str) -> dict[str, str]:
    return {key.strip(): value.strip() for key, value in _INFOTEXT_PARAM.findall(text)}


def _prompt_params(parameters: str) -> dict[str, typing.Any]:
    """
    The parameters of an infotext that are fields of `Prompt`, by their names in the API.
    """

    params = _parse_parameters(parameters)
    result: dict[str, typing.Any] = {}
    if (size := re.fullmatch(r"(\d+)x(\d+)", params.get("Size", ""))) is not None:
        result.update(width=int(size[1]), height=int(size[2]))
    for name, convert in dict(seed=int, steps=int, cfg_scale=float, sampler_name=str).items():
        with contextlib.suppress(KeyError, ValueError):
            result[name] = convert(params[_PROMPT_PARAMS[name]])
    return result


def _same_value(a: typing.Any, b: typing.Any) -> bool:
    # E.g. "3" and "3.0"
    try:
        return a == b or float(a) == float(b)
    except (ValueError, TypeError):
        return False


def _split_infotext(infotext: str) -> tuple[str, str, str]:
    """
    :returns: The prompt, the negative prompt, and the line with the parameters.
    """

    text, _, parameters = infotext.strip().rpartition("\n")
    if len(_parse_parameters(parameters)) < 3:
        raise ValueError(f"No generation parameters in the infotext: {infotext!r}")
    prompt, _, negative_prompt = f"\n{text}".partition("\nNegative prompt:")
    return prompt.strip(), negative_prompt.strip(), parameters


def _read_infotext(path: pathlib.Path) -> str:
    with Image.open(path) as image:
        image.load()
        infotext = image.info.get("parameters")
        if infotext is None:
            # JPEG and WebP store it in the EXIF user comment, prefixed with the encoding
            comment = image.getexif().get_ifd(0x8769).get(0x9286)
            if isinstance(comment, bytes) and comment.startswith(b"UNICODE\0"):
                infotext = comment[8:].decode("utf-16-be", errors="replace")
    if not infotext:
        raise ValueError(f"{path} has no generation parameters")
    return infotext


@define()
class ForgeTemplate:
    """
    The parameters of an image to generate, with a placeholder for the LoRA. The easiest way to make one is to generate
    a good image in the UI, and then use `from_image`: the same image is then generated with each of the LoRAs.
    """

    prompt: Prompt = field(validator=attrs.validators.instance_of(Prompt))
    """
    The same as for the samples made during the training (e.g. one of `TrainingConfig.sample_prompts`). The LoRA is
    added to the end, unless it's already there as `<lora:{lora}:{weight}>` (or with a fixed weight).
    """
    parameters: str = ""
    """
    The other parameters, as written by Forge under the generated images (`Steps: 32, Sampler: ...`). They're only
    interpreted by Forge itself, so everything it (or its extensions) can paste into the UI is supported. The ones in
    `prompt` have priority.
    """
    lora_weight: float = 1.0
    """
    Only has effect if the LoRA isn't in `prompt` with a fixed weight.
    """
    options: dict[str, typing.Any] = field(factory=dict)
    """
    The parameters of the `/sdapi/v1/txt2img` API, e.g. `{"steps": 32, "sampler_name": "Euler", "enable_hr": True}`.
    Have priority over `parameters` and `prompt`.
    """
    scripts: dict[str, list[typing.Any]] = field(factory=dict)
    """
    The arguments of the built-in and extension scripts that are always active, by their titles, e.g.
    `{"MaHiRo": [True]}`. See `ForgeServer.script_info` for what's available. Have priority over `parameters`.
    """
    settings: dict[str, typing.Any] = field(factory=dict)
    """
    Overrides of Forge's settings, e.g. `{"sd_model_checkpoint": "anima"}`. Restored afterwards.
    """

    @classmethod
    def from_image(cls, path: pathlib.Path | str, *, lora: str | None = None, weight: float = 1.0) -> ForgeTemplate:
        """
        Takes the parameters from an image generated by Forge (see `from_infotext`).
        """

        return cls.from_infotext(_read_infotext(pathlib.Path(path)), lora=lora, weight=weight)

    @classmethod
    def from_infotext(cls, infotext: str, *, lora: str | None = None, weight: float = 1.0) -> ForgeTemplate:
        """
        Takes the parameters from the text Forge shows under the generated images.

        :param lora: The name of the LoRA in the prompt to replace with the ones being previewed. Can be omitted if
            there's only one. If there are none, the LoRA is added to the end of the prompt.
        :param weight: The weight of the LoRA. Only used if there's none in the prompt.
        """

        pos, neg, parameters = _split_infotext(infotext)
        names = list(dict.fromkeys(_LORA_TAG.findall(pos)))
        if lora is None and len(names) > 1:
            raise ValueError(f"There are several LoRAs in the prompt, pass the one to replace as `lora`: {names}")
        if lora is not None and lora not in names:
            raise ValueError(f"LoRA {lora!r} isn't in the prompt, only {names}")

        if names:
            name = re.escape(lora if lora is not None else names[0])
            tag = re.search(rf"<lora:{name}:(-?\d*\.?\d+)>", pos)
            if tag is not None:
                weight = float(tag[1])

            def insert_placeholders(text: str) -> str:
                if tag is not None:
                    text = text.replace(tag[0], f"<lora:{LORA_PLACEHOLDER}:{WEIGHT_PLACEHOLDER}>")
                # In case it's there several times with different weights, which are kept then
                return re.sub(rf"(?<=<lora:){name}(?=[:>])", lambda _: LORA_PLACEHOLDER, text)

            pos = insert_placeholders(pos)
            # There may be a separate prompt for the hires fix
            parameters = insert_placeholders(parameters)

        params = _prompt_params(parameters)
        return cls(
            prompt=Prompt(
                # Not with `add`, to keep the text exactly as it is
                pos=PromptChunks([PromptChunk("main", pos, raw=True)]),
                neg=PromptChunks([PromptChunk("main", neg, raw=True)]),
                sampler=params.pop("sampler_name", None),
                **params,
            ),
            parameters=parameters,
            lora_weight=weight,
        )

    def __attrs_post_init__(self) -> None:
        if self.prompt.kohya_extra:
            logger.warning(f"Ignoring the sd-scripts options in Forge's prompt: {self.prompt.kohya_extra}")

    def edit(
        self,
        *,
        lora_weight: float | None = None,
        options: typing.Mapping[str, typing.Any] | None = None,
        scripts: typing.Mapping[str, list[typing.Any] | None] | None = None,
        settings: typing.Mapping[str, typing.Any] | None = None,
        **changes: typing.Unpack[PromptChanges],
    ) -> ForgeTemplate:
        """
        Returns a changed copy, e.g. `template.edit(pos=dict(outfit="swimsuit"), seed=5, lora_weight=0.8)`.

        :param options: Added to the current ones, `None` values remove them. The same for `scripts` and `settings`.
        :param changes: The changes to the prompt, see `Prompt.edit`.
        """

        result = self.clone()
        result.prompt = self.prompt.edit(**changes)
        if lora_weight is not None:
            result.lora_weight = lora_weight
        for name, values in dict(options=options, scripts=scripts, settings=settings).items():
            merged = getattr(result, name) | dict(values or {})
            setattr(result, name, {key: value for key, value in merged.items() if value is not None})
        return result

    def clone(self) -> ForgeTemplate:
        return copy.deepcopy(self)

    def fingerprint(self) -> str:
        """
        Identifies the parameters, for telling whether an image needs to be generated again.
        """

        # Note: Not `attrs.asdict`, so that adding new fields doesn't have to change it
        data = [*self._texts(LORA_PLACEHOLDER), self._all_options(), self.scripts, self.settings]
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def _fill(self, text: str, lora: str) -> str:
        return text.replace(WEIGHT_PLACEHOLDER, f"{self.lora_weight:g}").replace(LORA_PLACEHOLDER, lora)

    def _texts(self, lora: str | None) -> tuple[str, str, str]:
        """
        The prompt and the negative prompt in Forge's syntax, and `parameters`.
        """

        prompt, negative_prompt = (chunks.to_str(escape_weighting) for chunks in (self.prompt.pos, self.prompt.neg))
        if lora is None:
            return prompt, negative_prompt, self.parameters
        if LORA_PLACEHOLDER not in prompt:
            prompt = f"{prompt} <lora:{LORA_PLACEHOLDER}:{WEIGHT_PLACEHOLDER}>".strip()
        return self._fill(prompt, lora), self._fill(negative_prompt, lora), self._fill(self.parameters, lora)

    def _all_options(self) -> dict[str, typing.Any]:
        params = dict(
            width=self.prompt.width,
            height=self.prompt.height,
            seed=self.prompt.seed,
            steps=self.prompt.steps,
            cfg_scale=self.prompt.cfg_scale,
            sampler_name=self.prompt.sampler,
        )
        # Only what isn't in the infotext already
        written = _prompt_params(self.parameters)
        return {
            key: value for key, value in params.items()
            if value is not None and not _same_value(value, written.get(key))
        } | self.options

    def to_request(self, lora: str | None) -> dict[str, typing.Any]:
        """
        The body of a request to `/sdapi/v1/txt2img`.
        """

        prompt, negative_prompt, parameters = self._texts(lora)
        options = {
            key: self._fill(value, lora) if lora is not None and isinstance(value, str) else value
            for key, value in self._all_options().items()
        }
        if options.get("enable_hr"):
            # Unlike the UI, the API fails without it
            options.setdefault("hr_additional_modules", ["Use same choices"])

        return dict(
            infotext=f"{prompt}\nNegative prompt: {negative_prompt}\n{parameters}" if parameters else None,
            prompt=prompt,
            negative_prompt=negative_prompt,
            # Forge fails to take these from the infotext. They aren't needed, since the prompt contains their text
            styles=[],
        ) | options | dict(
            batch_size=1,
            n_iter=1,
            alwayson_scripts={name: {"args": args} for name, args in self.scripts.items()},
            override_settings=self.settings,
            override_settings_restore_afterwards=True,
        )


class ForgeServer(LocalServer):
    """
    The API of a running Forge web UI. It must be started with `--api`, on the same machine.
    """

    NAME: typing.ClassVar[str] = "Forge"

    _checked: set[str]
    """
    The fingerprints of the templates whose differences were already reported (see `_check_parameters`).
    """

    def __init__(self, config: ServerConfig | None = None):
        """
        :param config: Defaults to `Config.forge_server`.
        """

        super().__init__(config if config is not None else Config.get().forge_server)
        self._checked = set()

    @typing.override
    def _ping(self) -> None:
        response = self._send("GET", "/sdapi/v1/progress", params={"skip_current_image": True}, timeout=10)
        if response.status_code == 404:
            raise ServerError(f"There's no API at {self.config.url}. Forge must be started with --api", 404)
        self._check_status(response)

    def script_info(self) -> dict[str, list[dict[str, typing.Any]]]:
        """
        The arguments of the scripts (their labels, default values etc.), in the order they go in
        `ForgeTemplate.scripts`.
        """

        return {
            item["name"]: item["args"] for item in self.request("GET", "/sdapi/v1/script-info")
            if item["is_alwayson"] and not item["is_img2img"]
        }

    def unload_model(self) -> None:
        """
        Frees the memory taken by the model, e.g. before training. It's loaded again when needed.
        """

        self.request("POST", "/sdapi/v1/unload-checkpoint")

    def _refresh_loras(self) -> dict[str, pathlib.Path]:
        """
        :returns: The LoRAs available in Forge, by their names.
        """

        self.request("POST", "/sdapi/v1/refresh-loras", timeout=300)
        return {
            item["name"]: pathlib.Path(item["path"])
            for item in self.request("GET", "/sdapi/v1/loras", timeout=300)
        }

    @contextlib.contextmanager
    def with_loras(
        self,
        loras: typing.Iterable[LoraFile],
        *,
        staging_dir: pathlib.Path | str | None = None,
    ) -> typing.Generator[None]:
        """
        Makes sure that Forge can find the LoRAs by their names. The ones it can't see yet are temporarily put into
        the staging directory: as hard links if it's on the same drive, or as copies otherwise.

        :param staging_dir: Defaults to `Config.forge_staging_dir` (which is only needed if there's something to put
            there).
        :raises FileExistsError: If Forge has a different LoRA with the same name.
        """

        from sd_toolkit.training.loras import LoraFile

        by_name: dict[str, LoraFile] = {}
        for lora in loras:
            if (other := by_name.setdefault(lora.name, lora)) != lora:
                raise ValueError(f"Forge can't tell apart LoRAs with the same name: {other.path} and {lora.path}")

        self.ensure_running()
        available = self._refresh_loras()

        missing: list[LoraFile] = []
        for lora in by_name.values():
            path = available.get(lora.name)
            if path is None or _STAGING_SUBDIR in path.parts or not path.exists():
                missing.append(lora)
            elif not path.samefile(lora.path) and LoraFile(path).weights_hash != lora.weights_hash:
                raise FileExistsError(f"Forge has a different LoRA named {lora.name!r}: {path}")

        if not missing:
            yield
            return

        root = pathlib.Path(staging_dir) if staging_dir is not None else Config.get().forge_staging_dir
        staging = root / _STAGING_SUBDIR
        # What's left from the previous times
        self._clean_staging(staging)
        try:
            for lora in missing:
                # Note: Forge doesn't reload a LoRA if only the contents of the file have changed, hence the hash
                target = staging / lora.weights_hash / lora.path.name
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.hardlink_to(lora.path)
                except OSError:
                    shutil.copyfile(lora.path, target)

            available = self._refresh_loras()
            for lora in missing:
                if lora.name not in available:
                    raise RuntimeError(
                        f"Forge doesn't look for LoRAs in {root}. It must be started with --lora-dirs set to it (or to "
                        "one of its parents)"
                    )
            yield
        finally:
            self._clean_staging(staging)
            with contextlib.suppress(ServerError, ServerUnavailableError):
                self._refresh_loras()

    @staticmethod
    def _clean_staging(staging: pathlib.Path) -> None:
        for directory in staging.glob("*"):
            # On Windows, the last LoRA may still be in use. It'll be removed the next time
            shutil.rmtree(directory, ignore_errors=True)
        with contextlib.suppress(OSError):
            staging.rmdir()

    def generate(self, template: ForgeTemplate, lora: str | None = None) -> tuple[Image.Image, str]:
        """
        Generates an image. Interrupting the kernel interrupts the generation too.

        :param lora: The name of the LoRA in Forge (see `with_loras`) to use in place of the placeholder.
        :returns: The image and its infotext.
        """

        self.ensure_running()
        payload = template.to_request(lora)

        response: dict[str, typing.Any] | None = None
        error: Exception | None = None

        def run() -> None:
            nonlocal response, error
            try:
                response = self.request("POST", "/sdapi/v1/txt2img", json=payload, timeout=(10, None))
            except Exception as e:
                error = e

        # In another thread, because on Windows waiting for a response can't be interrupted
        thread = threading.Thread(target=run, name="forge generation", daemon=True)
        thread.start()
        try:
            while thread.is_alive():
                thread.join(0.2)
        except KeyboardInterrupt:
            self.request("POST", "/sdapi/v1/interrupt")
            raise

        if error is not None:
            if isinstance(error, ServerError) and "object has no field" in str(error):
                error.add_note(
                    "This version of Forge can't read the parameters of scripts (e.g. MaHiRo) from an infotext. To fix "
                    "it, in `apply_infotext` in its modules/api/api.py, replace `if field.api in set_fields:` with "
                    "`if field.api in set_fields or field.api not in request.__fields__:`"
                )
            raise error
        assert response is not None
        info = json.loads(response["info"])
        infotext: str = info["infotexts"][0]

        if lora is not None:
            self._check_lora(lora, info)
        if (fingerprint := template.fingerprint()) not in self._checked:
            self._checked.add(fingerprint)
            self._check_parameters(payload, info, infotext)

        image = Image.open(io.BytesIO(base64.b64decode(response["images"][0])))
        image.load()
        return image, infotext

    def _check_lora(self, lora: str, info: dict[str, typing.Any]) -> None:
        # Forge generates the image anyway if the LoRA fails to load. The hashes are only of the loaded ones, but
        # writing them can be turned off
        hashes = info["extra_generation_params"].get("Lora hashes")
        if hashes is None and not self.request("GET", "/sdapi/v1/options").get("lora_add_hashes_to_infotext", True):
            logger.warning(
                f"Can't check that Forge has actually used {lora!r}, because \"Add Lora hashes to infotext\" is off in "
                "its settings"
            )
            return
        # Forge removes the commas
        if lora.replace(",", "") not in {item.rpartition(":")[0].strip() for item in (hashes or "").split(",")}:
            raise RuntimeError(f"Forge failed to load the LoRA {lora!r}, see its console for the details")

    @staticmethod
    def _check_parameters(payload: dict[str, typing.Any], info: dict[str, typing.Any], infotext: str) -> None:
        """
        Forge silently ignores the parameters it can't apply, e.g. of samplers, models or extensions it doesn't have.
        """

        differences = [
            f"{key}: {value!r} instead of {payload[key]!r}" for key, value in info.items()
            if key not in ("prompt", "negative_prompt", "styles")
            # -1 is a random seed
            and payload.get(key) not in (None, -1) and not _same_value(payload[key], value)
        ]
        if payload["infotext"] is not None:
            overridden = {param for key, param in _PROMPT_PARAMS.items() if key in payload}
            expected = _parse_parameters(_split_infotext(payload["infotext"])[2])
            actual = _parse_parameters(_split_infotext(infotext)[2])
            differences += [
                f"{key}: {actual.get(key, 'nothing')} instead of {value}" for key, value in expected.items()
                if key not in _UNCHECKED_PARAMS | overridden and not _same_value(actual.get(key), value)
            ]
        if differences:
            logger.warning(
                "The parameters of the generated image are different from the template's (which is only fine if you've "
                f"overridden them): {', '.join(differences)}"
            )


__all__ = [
    "LORA_PLACEHOLDER",
    "WEIGHT_PLACEHOLDER",
    "ForgeTemplate",
    "ForgeServer",
]
