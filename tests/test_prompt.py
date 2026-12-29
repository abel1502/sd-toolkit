import pytest

from sd_toolkit.tags import Tags
from sd_toolkit.training import Prompt, PromptChunks, escape_weighting, strip_weighting
from sd_toolkit.training.config.ai_toolkit import _sample_item


class TestPromptChunks:
    def test_cast(self) -> None:
        assert PromptChunks.cast(None).names() == []
        assert PromptChunks.cast("a, b,").names() == ["main"]
        assert PromptChunks.cast("a, b,")["main"] == "a, b"
        assert PromptChunks.cast(dict(x="a", y=Tags.cast("b"))).to_str() == "a, b"
        
        chunks = PromptChunks.cast("a")
        assert PromptChunks.cast(chunks) is chunks
        cloned = PromptChunks.cast(chunks, clone=True)
        assert cloned is not chunks and cloned == chunks
        
        with pytest.raises(TypeError):
            PromptChunks.cast(42)  # type: ignore
    
    def test_add(self) -> None:
        chunks = PromptChunks.cast(dict(b="2"))
        chunks.add("d", "4").add("a", "1", start=True).add("c", "3", after="b").add("x", "0", before="a")
        assert chunks.names() == ["x", "a", "b", "c", "d"]
        
        with pytest.raises(ValueError, match="already"):
            chunks.add("a", "again")
        with pytest.raises(ValueError, match="At most one"):
            chunks.add("y", "y", before="a", after="b")
        with pytest.raises(KeyError):
            chunks.add("y", "y", after="missing")
    
    def test_set_and_remove(self) -> None:
        chunks = PromptChunks.cast(dict(a="1", b="2", c="3"))
        
        chunks.remove("b")
        assert chunks.names() == ["a", "b", "c"]
        assert chunks.to_str() == "1, 3"
        
        chunks.set("b", "two")
        assert chunks.to_str() == "1, two, 3"
        
        chunks["d"] = "4"
        chunks["a"] = "one"
        assert chunks.to_str() == "one, two, 3, 4"
        
        chunks.remove("c", full=True)
        assert chunks.names() == ["a", "b", "d"]
        
        chunks.remove("missing", missing_ok=True)
        with pytest.raises(KeyError):
            chunks.remove("missing")
        with pytest.raises(KeyError):
            chunks.set("missing", "x")
        with pytest.raises(KeyError):
            chunks["missing"]
    
    def test_update_and_replace(self) -> None:
        chunks = PromptChunks.cast(dict(a="1", b="2, 3"))
        assert chunks.update(dict(a=None, b="4, 5", c="6")).to_str() == "4, 5, 6"
        assert chunks.update(lambda c: c.replace("5", "7").add("d", "0", start=True)).to_str() == "0, 4, 7, 6"
        with pytest.raises(KeyError):
            chunks.update(dict(missing=None))
        with pytest.raises(ValueError, match="isn't in the prompt"):
            chunks.replace("8", "9")


class TestPrompt:
    def test_escaping(self) -> None:
        assert escape_weighting(r"a (b) [c] \d") == r"a \(b\) \[c\] \\d"
        
        prompt = Prompt(pos=dict(quality="(masterpiece:1.2)", trigger="artist (style)"))
        prompt.pos.set("quality", "(masterpiece:1.2)", raw=True)
        assert prompt.to_kohya() == r"(masterpiece:1.2), artist \(style\)"
    
    def test_strip_weighting(self) -> None:
        text = r"a (b) [c] \d:3"
        assert strip_weighting(escape_weighting(text)) == text
        assert strip_weighting(r"((a, b:1.2), [c]) d \(e: 3\)") == "a, b, c d (e: 3)"
        assert strip_weighting("a, <lora:x:1>, b <lora:{lora}:{weight}>") == "a, b"
        
        # A prompt of Forge can be used for the training too
        prompt = Prompt(pos=PromptChunks().add("main", r"(a:1.2), \(b\) <lora:{lora}:1>", raw=True))
        assert prompt.to_kohya() == r"(a:1.2), \(b\)"
        assert _sample_item(prompt)["prompt"] == "a, (b)"
    
    def test_options(self) -> None:
        prompt = Prompt(
            pos="a",
            neg="b",
            width=512,
            height=768,
            seed=1,
            steps=20,
            cfg_scale=4.5,
            sampler="euler",
            kohya_extra={"fs": 3.0},
        )
        assert prompt.to_kohya() == "a --n b --w 512 --h 768 --d 1 --s 20 --l 4.5 --ss euler --fs 3.0"
        
        # Empty and unset options are omitted
        assert Prompt(pos="a").to_kohya() == "a"
        assert Prompt(pos="a", neg=dict(x="")).to_kohya() == "a"
    
    def test_line_format(self) -> None:
        assert Prompt(pos="a\nb").to_kohya() == r"a\nb"
        # Lines starting with "#" would be comments
        assert Prompt(pos="#1").to_kohya() == " #1"
        
        with pytest.raises(ValueError, match="--"):
            Prompt(pos="a --w 5").to_kohya()
        with pytest.raises(ValueError, match="--"):
            Prompt(pos="a", neg="b --c").to_kohya()
        with pytest.raises(ValueError):
            Prompt(pos="a", sampler="x\ny").to_kohya()
    
    def test_clone(self) -> None:
        prompt = Prompt(pos=dict(a="1"), kohya_extra={"fs": 3})
        cloned = prompt.clone()
        assert cloned == prompt
        
        cloned.pos.set("a", "2")
        cloned.kohya_extra["fs"] = 4
        assert prompt.pos["a"] == "1"
        assert prompt.kohya_extra == {"fs": 3}
    
    def test_edit(self) -> None:
        prompt = Prompt(pos=dict(a="1"), neg="x", seed=1, steps=2, kohya_extra={"fs": 3})
        original = prompt.clone()
        edited = prompt.edit(pos=dict(a="2", b="3"), neg=dict(main=None), seed=None, kohya_extra={"g": 1})
        assert edited == Prompt(pos=dict(a="2", b="3"), neg=dict(main=""), steps=2, kohya_extra={"fs": 3, "g": 1})
        assert prompt == original
        with pytest.raises(TypeError, match="sede"):
            prompt.edit(sede=1)  # type: ignore
    
    def test_pipe_and_apply(self) -> None:
        prompt = Prompt(pos=dict(a="1"))
        assert prompt.apply(lambda p: p.pos.add("b", "2")) is prompt
        assert prompt.pos.to_str() == "1, 2"
        assert prompt.pipe(lambda p: p.to_kohya()) == "1, 2"
