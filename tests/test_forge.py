import pathlib

import pytest
from loguru import logger
from PIL import Image, PngImagePlugin

from sd_toolkit.servers import ServerConfig, ServerError, ServerUnavailableError
from sd_toolkit.training import ForgeServer, ForgeTemplate, Prompt

from tests.training_fixtures import FakeForge


PARAMETERS = (
    'Steps: 32, Sampler: Euler, CFG scale: 4.5, Shift: 3, Seed: 123, Size: 832x1216, MaHiRo: True, '
    'Hires prompt: "other, <lora:{}:0.5>", Lora hashes: "old: 0123456789ab", Some extension: "a, b", Version: neo'
)
INFOTEXT = "\n".join([
    r"masterpiece, some \(tag\), <lora:old:0.9>",
    "second line",
    "Negative prompt: bad, worse",
    "more bad",
    PARAMETERS.format("old"),
])


def test_from_infotext(tmp_path: pathlib.Path) -> None:
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", INFOTEXT)
    Image.new("RGB", (8, 8)).save(tmp_path / "image.png", pnginfo=info)

    template = ForgeTemplate.from_image(tmp_path / "image.png")
    assert template == ForgeTemplate(
        prompt="masterpiece, some \\(tag\\), <lora:{lora}:0.9>\nsecond line",
        negative_prompt="bad, worse\nmore bad",
        parameters=PARAMETERS.format("{lora}"),
    )
    assert template.fingerprint() == template.clone().fingerprint()
    # Forge gets exactly what it wrote, apart from the LoRA
    assert template.to_request("new")["infotext"] == INFOTEXT.replace("<lora:old:", "<lora:new:")

    with pytest.raises(ValueError, match="No generation parameters"):
        ForgeTemplate.from_infotext("just a prompt")
    assert ForgeTemplate.from_infotext("Negative prompt: a\nSteps: 1, Sampler: Euler, Seed: 1").negative_prompt == "a"


def test_placeholder() -> None:
    params = "Steps: 1, Sampler: Euler, Seed: 1"
    assert ForgeTemplate.from_infotext(f"a\n{params}", weight=0.7).prompt == "a <lora:{lora}:0.7>"

    several = f"a <lora:x:1> <lora:xy:1>\n{params}"
    with pytest.raises(ValueError, match="several"):
        ForgeTemplate.from_infotext(several)
    assert ForgeTemplate.from_infotext(several, lora="x").prompt == "a <lora:{lora}:1> <lora:xy:1>"
    with pytest.raises(ValueError, match="isn't in the prompt"):
        ForgeTemplate.from_infotext(several, lora="z")


def test_from_prompt() -> None:
    template = ForgeTemplate.from_prompt(
        Prompt("a (b)", "c", width=64, steps=5, sampler="Euler"),
        options={"steps": 6, "enable_hr": True},
        scripts={"MaHiRo": [True]},
    )
    assert template.prompt == "a \\(b\\) <lora:{lora}:1>"
    request = template.to_request("x")
    assert request["infotext"] is None
    assert request["steps"] == 6 and request["width"] == 64 and request["sampler_name"] == "Euler"
    assert request["alwayson_scripts"] == {"MaHiRo": {"args": [True]}}


def test_ignored_parameters(tmp_path: pathlib.Path) -> None:
    fake = FakeForge(lora_dir=tmp_path)
    template = ForgeTemplate("a", parameters=PARAMETERS)
    messages: list[str] = []
    logger.enable("sd_toolkit")
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        with fake.serve() as config:
            forge = ForgeServer(config)
            fake.changes = {"Shift: 3": "Shift: 3.0"}
            forge.generate(template)
            assert messages == []

            fake.changes = {"Sampler: Euler": "Sampler: Other", ', Some extension: "a, b"': ""}
            for _ in range(2):
                # Only reported once
                ForgeServer.generate(forge, ForgeTemplate("b", parameters=PARAMETERS))
            assert len(messages) == 1
            assert "Sampler: Other instead of Euler" in messages[0] and "Some extension: nothing" in messages[0]
    finally:
        logger.remove(sink)
        logger.disable("sd_toolkit")


def test_infotext_bug(tmp_path: pathlib.Path) -> None:
    fake = FakeForge(lora_dir=tmp_path)
    fake.routes["POST /sdapi/v1/txt2img"] = lambda body, query: (500, {
        "error": "ValueError", "detail": "", "body": "", "message": 'object has no field "mahiro"',
    })
    with fake.serve() as config, pytest.raises(ServerError) as e:
        ForgeServer(config).generate(ForgeTemplate("a", parameters=PARAMETERS))
    assert "apply_infotext" in e.value.__notes__[0]


def test_unavailable() -> None:
    with pytest.raises(ServerUnavailableError, match="Start it"):
        ForgeServer(ServerConfig("http://127.0.0.1:9")).ensure_running()
