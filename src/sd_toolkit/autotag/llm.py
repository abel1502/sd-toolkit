"""
Tagging tasks for a vision LLM served with an OpenAI-compatible API (e.g. `llama-server` from llama.cpp). Unlike the
autotaggers, an LLM is too slow and too unreliable to tag images from scratch, so it's used for narrower tasks: see
`LLMTagger`.
"""

import typing
import base64
import io
import json
import math

from attrs import define, field
from PIL import Image
from loguru import logger
if typing.TYPE_CHECKING:
    import requests

from sd_toolkit.dataset import TaggedImage
from sd_toolkit.tags import TagsLike, Tags, tag_confidence
from sd_toolkit.autotag.autotagger import Autotagger, AutotaggerConfig
if typing.TYPE_CHECKING:
    from sd_toolkit.tag_database import DanbooruTagDatabase


type Message = dict[str, typing.Any]


def image_to_data_url(image: Image.Image, *, max_size: int | None = None, quality: int = 92) -> str:
    """
    Encodes an RGB image as a JPEG data URL, as accepted by the chat completions API.
    
    :param max_size: The images with a larger side are downscaled to it.
    """
    
    if max_size is not None and max(image.size) > max_size:
        image = image.copy()
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode("ascii")}"


class OpenAIChatClient:
    """
    A minimal client for the chat completions endpoint of an OpenAI-compatible server.
    """
    
    base_url: str
    session: requests.Session
    timeout: float | tuple[float, float]
    
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        session: requests.Session | None = None,
        timeout: float | tuple[float, float] = 300.0,
    ) -> None:
        """
        :param base_url: The URL the API paths are relative to, e.g. `"http://127.0.0.1:8080/v1"`.
        """
        
        self.base_url = base_url.rstrip("/")
        import requests
        self.session = session or requests.Session()
        self.timeout = timeout
        if api_key is not None:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
    
    def close(self) -> None:
        self.session.close()
    
    def __enter__(self) -> typing.Self:
        return self
    
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
    
    def models(self) -> list[str]:
        response = self.session.get(f"{self.base_url}/models", timeout=self.timeout)
        response.raise_for_status()
        return [model["id"] for model in response.json()["data"]]
    
    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        schema: dict[str, typing.Any] | None = None,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        extra_body: typing.Mapping[str, typing.Any] | None = None,
    ) -> str:
        """
        :param model: Can be omitted for servers with a single model (like `llama-server`).
        :param schema: A JSON schema that the answer must follow (as a `json_schema` response format, which
            `llama-server` enforces with a grammar).
        :param extra_body: Other fields of the request, e.g. `{"chat_template_kwargs": {"enable_thinking": False}}`.
        :returns: The content of the answer.
        """
        
        body: dict[str, typing.Any] = dict(messages=messages)
        if model is not None:
            body["model"] = model
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if schema is not None:
            body["response_format"] = dict(
                type="json_schema",
                json_schema=dict(name="answer", schema=schema, strict=True),
            )
        if extra_body is not None:
            body.update(extra_body)
        
        choice = self._complete(body)
        if choice.get("finish_reason") == "length":
            raise RuntimeError("The answer of the LLM was cut (`max_tokens` reached)")
        return choice["message"]["content"]
    
    def first_token_probabilities(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        top: int = 20,
        extra_body: typing.Mapping[str, typing.Any] | None = None,
    ) -> dict[str, float]:
        """
        :returns: The probabilities of the `top` most likely first tokens of the answer (e.g. to score a yes/no
            question), by their text.
        """
        
        body: dict[str, typing.Any] = dict(messages=messages, max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=top)
        if model is not None:
            body["model"] = model
        if extra_body is not None:
            body.update(extra_body)
        
        choice = self._complete(body)
        result: dict[str, float] = {}
        for item in choice["logprobs"]["content"][0]["top_logprobs"]:
            result[item["token"]] = result.get(item["token"], 0.0) + math.exp(item["logprob"])
        return result
    
    def _complete(self, body: dict[str, typing.Any]) -> dict[str, typing.Any]:
        response = self.session.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
        if not response.ok:
            raise RuntimeError(f"The LLM server answered {response.status_code}: {response.text[:1000]}")
        return response.json()["choices"][0]


@define(kw_only=True)
class LLMTaggerConfig(AutotaggerConfig):
    base_url: str = "http://127.0.0.1:8080/v1"
    """
    See `OpenAIChatClient`. The default is `llama-server`'s.
    """
    
    model: str | None = None
    """
    Can be omitted for servers with a single model (like `llama-server`).
    """
    
    api_key: str | None = None
    
    temperature: float | None = 0.0
    
    max_tokens: int | None = 4096
    
    max_image_size: int | None = 1024
    """
    The images are downscaled to this size (of their larger side) before being sent.
    """
    
    extra_body: dict[str, typing.Any] = field(factory=dict)
    """
    Other fields of the requests, e.g. `{"chat_template_kwargs": {"enable_thinking": False}}` to disable the
    thinking of the Qwen models (with schemas, the thinking is skipped anyway).
    """
    
    system_prompt: str = (
        "You are an expert at tagging anime-style illustrations with Danbooru tags, following the Danbooru tagging "
        "guidelines precisely. You only describe what is actually visible in the image."
    )
    
    describe_tags: bool = True
    """
    Whether to explain the tags to the LLM with the introduction of their danbooru wiki page (see
    `DanbooruTagDatabase.describe`), which helps with the tags whose meaning isn't obvious from their name.
    """
    
    description_length: int = 300
    
    verification_mode: typing.Literal["probability", "batch"] = "probability"
    """
    How `LLMTagger.verify_tags` asks about the tags:
    
    - `"probability"`: A yes/no question per tag (see `question_prompt`), scored by the probability of "yes" (which
      requires the server to return the logprobs, as `llama-server` does). The requests share the image, which
      `llama-server` caches, so each takes well under a second.
    - `"batch"`: All the tags at once (by `max_tags_per_request`), with a true/false answer for each (see
      `verification_prompt`). In a trial with Qwen 3.8 27B on the uncertain tags of WD v3, the answers were close to
      chance, unlike the probabilities.
    """
    
    verification_threshold: float = 0.5
    """
    The probability of "yes" above which a tag is accepted (in the `"probability"` mode).
    """
    
    question_prompt: str = "Does the Danbooru tag `{tag}` apply to this image?{definition} Answer with yes or no only."
    """
    The question of the `"probability"` mode. `{definition}` is replaced with " Its definition: ..." when the tag has a
    description (see `describe_tags`), or else with nothing.
    """
    
    explain: bool = False
    """
    Whether the LLM writes a short reason before each answer (in the `"batch"` mode, and for `assign_to_characters`),
    which can help as a chain of thought, and to review its answers. Slower.
    """
    
    max_tags_per_request: int = 24
    """
    In the `"batch"` mode, the verification of more tags is split into several requests.
    """
    
    verification_prompt: str = (
        "For each of the following Danbooru tags, decide whether it applies to this image, according to the "
        "tag's definition on Danbooru. Answer true only if the tag clearly applies.\n\n"
    )
    """
    The prompt of the `"batch"` mode, followed by the list of tags (with their descriptions).
    """


@define(frozen=True)
class TagVerdict:
    tag: str
    present: bool
    probability: float | None = None
    """
    The probability of "yes" (in the `"probability"` verification mode).
    """
    reason: str | None = None
    """
    The LLM's reason (in the `"batch"` verification mode, with `LLMTaggerConfig.explain`).
    """


@define(frozen=True)
class TextItem:
    text: str
    """
    The text as written in the image.
    """
    language: str
    translation: str | None = None
    location: str | None = None
    """
    Where the text is, described in a few words (e.g. "speech bubble, top left").
    """


class LLMTagger:
    """
    Tagging tasks for a vision LLM (see the module documentation):
    
    - `verify_tags`: Whether each tag applies to the image, e.g. to check the uncertain predictions of an autotagger
      (see `verify_image`).
    - `assign_to_characters`: Which character each tag describes, in images with several characters.
    - `transcribe_text`: The text in the image, with its translation.
    
    The server isn't managed here: it must be started separately. As with the autotaggers, the configuration is passed
    to each call.
    
    Note: Unload the other models from the GPU before (e.g. `TimmModel.unload_all()`, or the autotagger's
    `unload_models`): a large LLM fills the VRAM, and on Windows the driver then falls back to the (much slower) system
    memory. With Qwen 3.8 27B (Q6_K) on a 32GB GPU, the WD v3 tagger loaded on the side made the verification 7x slower.
    """
    
    def __init__(self, database: DanbooruTagDatabase | None = None) -> None:
        """
        :param database: For the descriptions of the tags (see `LLMTaggerConfig.describe_tags`). Defaults to
            `Config.get().danbooru_tag_database` (when first needed).
        """
        
        self._database = database
        self._clients: dict[tuple[str, str | None], OpenAIChatClient] = {}
    
    @property
    def database(self) -> DanbooruTagDatabase:
        if self._database is None:
            from sd_toolkit.config import Config
            
            self._database = Config.get().danbooru_tag_database
        return self._database
    
    def _client(self, config: LLMTaggerConfig) -> OpenAIChatClient:
        key = (config.base_url, config.api_key)
        client = self._clients.get(key)
        if client is None:
            client = self._clients[key] = OpenAIChatClient(config.base_url, api_key=config.api_key)
        return client
    
    def close(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()
    
    def ask(
        self,
        image: TaggedImage | Image.Image | str,
        prompt: str,
        config: LLMTaggerConfig,
        *,
        schema: dict[str, typing.Any] | None = None,
    ) -> typing.Any:
        """
        Asks anything about the image.
        
        :param image: Also a data URL (see `image_to_data_url`), to send the same image several times.
        
        :returns: The decoded JSON answer if `schema` is specified, the text of the answer otherwise.
        """
        
        answer = self._client(config).chat(
            self._messages(self._image_url(image, config), prompt, config),
            model=config.model,
            schema=schema,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            extra_body=config.extra_body,
        )
        if schema is None:
            return answer
        try:
            return json.loads(answer)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"The LLM's answer isn't valid JSON: {answer[:1000]!r}") from e
    
    @staticmethod
    def _image_url(image: TaggedImage | Image.Image | str, config: LLMTaggerConfig) -> str:
        if isinstance(image, str):
            return image
        pixels = image if isinstance(image, Image.Image) else Autotagger.load_rgb_image(image.path)
        return image_to_data_url(pixels, max_size=config.max_image_size)
    
    @staticmethod
    def _messages(image_url: str, prompt: str, config: LLMTaggerConfig) -> list[Message]:
        # Note: The image first, so that the server can reuse its cached prefix between the questions about it. Also in a
        #  message of its own: for the hybrid models (e.g. Qwen 3.5+, whose recurrent state can't be rolled back),
        #  `llama-server` only keeps checkpoints at the start of the last user message, so that's where the prefix ends
        #  (3x faster questions than with the image in the same message as the question)
        return [
            dict(role="system", content=config.system_prompt),
            dict(role="user", content=[dict(type="image_url", image_url=dict(url=image_url))]),
            dict(role="user", content=prompt),
        ]
    
    def _description(self, tag: str, config: LLMTaggerConfig) -> str | None:
        if not config.describe_tags:
            return None
        description = self.database.describe(tag, max_length=config.description_length)
        return " ".join(description.split()) if description else None
    
    def _tag_list(self, tags: list[str], config: LLMTaggerConfig) -> str:
        lines = []
        for tag in tags:
            description = self._description(tag, config)
            lines.append(f"- {tag}: {description}" if description else f"- {tag}")
        return "\n".join(lines)
    
    @staticmethod
    def _answer_schema(keys: list[str], value: dict[str, typing.Any], explain: bool) -> dict[str, typing.Any]:
        if explain:
            value = dict(
                type="object",
                properties=dict(reason=dict(type="string"), answer=value),
                required=["reason", "answer"],
                additionalProperties=False,
            )
        return dict(
            type="object",
            properties={key: value for key in keys},
            required=keys,
            additionalProperties=False,
        )
    
    @staticmethod
    def _unpack(answer: typing.Any, explain: bool) -> tuple[typing.Any, str | None]:
        if explain:
            return answer["answer"], answer.get("reason")
        return answer, None
    
    def verify_tags(self, image: TaggedImage | Image.Image, tags: TagsLike, config: LLMTaggerConfig) -> list[TagVerdict]:
        """
        Asks whether each tag applies to the image.
        
        :param tags: The names are used as is (in whichever style), except for the descriptions (see
            `LLMTaggerConfig.describe_tags`).
        """
        
        names = list(dict.fromkeys(tag.tag for tag in Tags.cast(tags)))
        image_url = self._image_url(image, config)
        verdicts: list[TagVerdict] = []
        if config.verification_mode == "probability":
            client = self._client(config)
            for tag in names:
                description = self._description(tag, config)
                prompt = config.question_prompt.format(
                    tag=tag,
                    definition=f" Its definition: {description}" if description else "",
                )
                tokens = client.first_token_probabilities(
                    self._messages(image_url, prompt, config),
                    model=config.model,
                    extra_body=config.extra_body,
                )
                yes = sum(probability for token, probability in tokens.items() if token.strip().lower() == "yes")
                no = sum(probability for token, probability in tokens.items() if token.strip().lower() == "no")
                if yes + no < 0.5:
                    logger.warning(f"The LLM answered neither yes nor no about {tag!r} (top tokens: {tokens})")
                probability = yes / (yes + no) if yes + no > 0 else 0.5
                verdicts.append(TagVerdict(tag=tag, present=probability >= config.verification_threshold, probability=probability))
            return verdicts
        
        for start in range(0, len(names), config.max_tags_per_request):
            chunk = names[start:start + config.max_tags_per_request]
            prompt = config.verification_prompt + self._tag_list(chunk, config)
            schema = self._answer_schema(chunk, dict(type="boolean"), config.explain)
            answers = self.ask(image_url, prompt, config, schema=schema)
            for tag in chunk:
                present, reason = self._unpack(answers[tag], config.explain)
                verdicts.append(TagVerdict(tag=tag, present=bool(present), reason=reason))
        return verdicts
    
    def verify_image(
        self,
        image: TaggedImage,
        config: LLMTaggerConfig,
        *,
        min_confidence: float = 0.0,
        max_confidence: float = 0.6,
        dry_run: bool = False,
    ) -> list[TagVerdict]:
        """
        Checks the uncertain tags of the image (whose `tag_confidence` is in `[min_confidence, max_confidence)`, e.g.
        from an autotagger with a low threshold), and removes the rejected ones.
        
        :param dry_run: Only returns the verdicts, without modifying the image.
        :returns: The verdicts.
        """
        
        candidates = [tag for tag in image.tags if min_confidence <= tag_confidence.of(tag) < max_confidence]
        if not candidates:
            return []
        verdicts = self.verify_tags(image, candidates, config)
        if not dry_run:
            rejected = {verdict.tag for verdict in verdicts if not verdict.present}
            image.tags.filter(lambda tag: not (tag.tag in rejected and tag in candidates))
        return verdicts
    
    def assign_to_characters(
        self,
        image: TaggedImage | Image.Image,
        characters: typing.Sequence[str],
        tags: TagsLike,
        config: LLMTaggerConfig,
    ) -> dict[str, str]:
        """
        Asks which character each tag describes (e.g. which one has the `blue_hair`).
        
        :param characters: Names or descriptions of the characters (e.g. the character tags, or "the girl on the left"
            for original characters).
        :returns: The character of each tag (as given in `characters`), `"several"` for the tags that apply to several
            of them, or `"none"` for the tags that apply to none of them (e.g. the background).
        """
        
        characters = list(characters)
        names = list(dict.fromkeys(tag.tag for tag in Tags.cast(tags)))
        if not names:
            return {}
        character_list = "\n".join(f"- {character}" for character in characters)
        prompt = (
            "This image shows the following characters:\n"
            f"{character_list}\n\n"
            "For each of the following Danbooru tags, tell which character it describes. Answer \"several\" if it "
            "applies to several of them, and \"none\" if it doesn't describe any of them (e.g. the background).\n\n"
            f"{self._tag_list(names, config)}"
        )
        schema = self._answer_schema(names, dict(type="string", enum=[*characters, "several", "none"]), config.explain)
        answers = self.ask(image, prompt, config, schema=schema)
        return {tag: self._unpack(answers[tag], config.explain)[0] for tag in names}
    
    def transcribe_text(
        self,
        image: TaggedImage | Image.Image,
        config: LLMTaggerConfig,
        *,
        translate_to: str | None = "English",
    ) -> list[TextItem]:
        """
        Transcribes the text in the image (speech bubbles, signs, sound effects...).
        
        :param translate_to: The language to translate the text to (the text already in that language isn't
            translated). `None` disables the translation.
        """
        
        properties: dict[str, typing.Any] = dict(
            text=dict(type="string"),
            language=dict(type="string"),
            location=dict(type="string"),
        )
        prompt = (
            "Transcribe all the text in this image (e.g. speech bubbles, signs, sound effects, signatures), each "
            "separate piece of text as a separate item, exactly as written. For each, give its language and where it "
            "is, in a few words."
        )
        if translate_to is not None:
            properties["translation"] = dict(type=["string", "null"])
            prompt += f" Also translate it to {translate_to} (null if it's already in {translate_to})."
        prompt += " Answer with an empty list if there's no text."
        schema = dict(
            type="object",
            properties=dict(items=dict(type="array", items=dict(
                type="object",
                properties=properties,
                required=list(properties),
                additionalProperties=False,
            ))),
            required=["items"],
            additionalProperties=False,
        )
        answer = self.ask(image, prompt, config, schema=schema)
        return [
            TextItem(
                text=item["text"],
                language=item["language"],
                translation=item.get("translation"),
                location=item.get("location"),
            )
            for item in answer["items"]
        ]


__all__ = [
    "image_to_data_url",
    "OpenAIChatClient",
    "LLMTaggerConfig",
    "TagVerdict",
    "TextItem",
    "LLMTagger",
]
