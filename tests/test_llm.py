"""
The LLM tasks against a fake OpenAI-compatible server (checking the requests, with canned answers): no actual LLM.
"""

import typing
import json
import math
import threading
import http.server

import pytest
from PIL import Image

from sd_toolkit.tags import Tags, tag_confidence
from sd_toolkit.image import TaggedImage
from sd_toolkit.autotag.llm import LLMTagger, LLMTaggerConfig


class _FakeServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, typing.Any]] = []
        self.answer: typing.Callable[[dict[str, typing.Any]], typing.Any] = lambda body: {}
        server = self
        
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(body)
                answer = server.answer(body)
                if body.get("logprobs"):
                    # Note: The answer is then the probabilities of the first tokens
                    top = [dict(token=token, logprob=math.log(probability)) for token, probability in answer.items()]
                    choice = dict(message=dict(content=top[0]["token"]), finish_reason="length", logprobs=dict(content=[dict(top_logprobs=top)]))
                else:
                    choice = dict(message=dict(content=json.dumps(answer)), finish_reason="stop")
                data = json.dumps(dict(choices=[choice])).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            
            def log_message(self, *args: typing.Any) -> None:
                pass
        
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


class _NoDatabase:
    def describe(self, tag: str, *, max_length: int | None = None) -> str | None:
        return "Hair that is blue." if tag == "blue_hair" else None


@pytest.fixture
def server() -> typing.Iterator[_FakeServer]:
    result = _FakeServer()
    yield result
    result.httpd.shutdown()


@pytest.fixture
def image(tmp_path) -> TaggedImage:
    path = tmp_path / "image.png"
    Image.new("RGBA", (2000, 1000), (255, 0, 0, 128)).save(path)
    return TaggedImage(path, Tags())


def _uncertain_image(image: TaggedImage) -> TaggedImage:
    image.tags.add(Tags.cast(["blue_hair", "red_eyes", "1girl"]))
    image.tags = Tags(tag.with_metadata(tag_confidence.set(0.4)) if tag.tag != "1girl" else tag for tag in image.tags)
    return image


def test_verify_probability(server: _FakeServer, image: TaggedImage) -> None:
    def answer(body: dict[str, typing.Any]) -> typing.Any:
        question = body["messages"][2]["content"]
        return {"No": 0.7, " yes": 0.1, "Yes": 0.1, "Maybe": 0.1} if "blue_hair" in question else {"Yes": 0.6, "no": 0.2, "Hmm": 0.2}
    
    server.answer = answer
    tagger = LLMTagger(database=_NoDatabase())
    config = LLMTaggerConfig(base_url=server.url, extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)))
    image = _uncertain_image(image)
    
    verdicts = tagger.verify_image(image, config)
    assert {verdict.tag: verdict.present for verdict in verdicts} == {"blue_hair": False, "red_eyes": True}
    probabilities = {verdict.tag: verdict.probability for verdict in verdicts}
    assert probabilities["blue_hair"] == pytest.approx(0.2 / 0.9) and probabilities["red_eyes"] == pytest.approx(0.75)
    assert sorted(tag.tag for tag in image.tags) == ["1girl", "red_eyes"]
    
    # Note: Only the tags with an uncertain confidence, one request each, with the same image
    assert len(server.requests) == 2
    body = server.requests[0]
    assert body["chat_template_kwargs"] == dict(enable_thinking=False)
    assert body["max_tokens"] == 1 and body["logprobs"] is True
    content = body["messages"][1]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[0] == server.requests[1]["messages"][1]["content"][0]
    texts = {request["messages"][2]["content"] for request in server.requests}
    assert "Does the Danbooru tag `blue_hair` apply to this image? Its definition: Hair that is blue. Answer with yes or no only." in texts


def test_verify_batch(server: _FakeServer, image: TaggedImage) -> None:
    def answer(body: dict[str, typing.Any]) -> typing.Any:
        properties = body["response_format"]["json_schema"]["schema"]["properties"]
        return {tag: tag != "blue_hair" for tag in properties}
    
    server.answer = answer
    tagger = LLMTagger(database=_NoDatabase())
    config = LLMTaggerConfig(base_url=server.url, verification_mode="batch", max_tags_per_request=1)
    image = _uncertain_image(image)
    
    verdicts = tagger.verify_image(image, config)
    assert {verdict.tag: verdict.present for verdict in verdicts} == {"blue_hair": False, "red_eyes": True}
    assert sorted(tag.tag for tag in image.tags) == ["1girl", "red_eyes"]
    assert len(server.requests) == 2
    assert any("- blue_hair: Hair that is blue." in request["messages"][2]["content"] for request in server.requests)


def test_explain_and_assign(server: _FakeServer, image: TaggedImage) -> None:
    server.answer = lambda body: {
        tag: dict(reason="because", answer="alice" if tag == "blue_hair" else "none")
        for tag in body["response_format"]["json_schema"]["schema"]["properties"]
    }
    tagger = LLMTagger(database=_NoDatabase())
    config = LLMTaggerConfig(base_url=server.url, explain=True, describe_tags=False)
    result = tagger.assign_to_characters(image, ["alice", "bob"], "blue_hair, outdoors", config)
    assert result == {"blue_hair": "alice", "outdoors": "none"}
    schema = server.requests[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["blue_hair"]["properties"]["answer"]["enum"] == ["alice", "bob", "several", "none"]


def test_transcribe(server: _FakeServer, image: TaggedImage) -> None:
    server.answer = lambda body: dict(items=[dict(text="こんにちは", language="Japanese", location="top", translation="Hello")])
    items = LLMTagger(database=_NoDatabase()).transcribe_text(image, LLMTaggerConfig(base_url=server.url))
    assert [(item.text, item.translation) for item in items] == [("こんにちは", "Hello")]
