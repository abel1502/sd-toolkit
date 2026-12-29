"""
Synthetic outputs of training runs, and fake servers of the tools.
"""

import typing
import pathlib
import base64
import contextlib
import io
import json
import re
import sqlite3
import struct
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from attrs import define, field
from PIL import Image, PngImagePlugin

from sd_toolkit.servers import ServerConfig

from tests.conftest import make_image


def make_lora(path: pathlib.Path, output_name: str, step: int, *, data: bytes | None = None) -> pathlib.Path:
    """
    Writes a tiny `.safetensors` file with the same metadata as ai-toolkit's.
    """

    data = data if data is not None else struct.pack("<2f", step, 0.5)
    header = {
        "__metadata__": {
            "ss_output_name": output_name,
            "name": output_name,
            "training_info": json.dumps({"step": step, "epoch": step // 100}),
        },
        "lora.weight": {"dtype": "F32", "shape": [len(data) // 4], "data_offsets": [0, len(data)]},
    }
    header_bytes = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + data)
    return path


def make_loss_log(path: pathlib.Path, steps: int) -> sqlite3.Connection:
    """
    The same schema and mode as ai-toolkit's `UILogger`. The returned connection is still open, like during a training.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL;")
    db.execute("CREATE TABLE steps (step INTEGER PRIMARY KEY, wall_time REAL NOT NULL)")
    db.execute("CREATE TABLE metric_keys (key TEXT PRIMARY KEY, first_seen_step INTEGER, last_seen_step INTEGER)")
    db.execute(
        "CREATE TABLE metrics (step INTEGER NOT NULL, key TEXT NOT NULL, value_real REAL, value_text TEXT, "
        "PRIMARY KEY (step, key))"
    )
    db.execute("BEGIN")
    for step in range(steps):
        db.execute("INSERT INTO metrics VALUES (?, 'loss/loss', ?, NULL)", (step, 1 / (step + 1)))
        db.execute("INSERT INTO metrics VALUES (?, 'learning_rate', 0.0001, NULL)", (step,))
    db.execute("COMMIT")
    return db


def make_sample(run: pathlib.Path, step: int, prompt_idx: int, *, time: int = 1000) -> pathlib.Path:
    return make_image(run / "samples" / f"{time}__{step:09d}_{prompt_idx}.png", seed=step + prompt_idx)


@define
class FakeServer:
    """
    Responds with what `routes` return, by the method and the path (without the query).
    """

    routes: dict[str, typing.Callable[[typing.Any, dict[str, str]], typing.Any]] = field(factory=dict)
    requests: list[str] = field(factory=list)

    @contextlib.contextmanager
    def serve(self) -> typing.Generator[ServerConfig]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _respond(self) -> None:
                url = urllib.parse.urlsplit(self.path)
                key = f"{self.command} {url.path}"
                fake.requests.append(key)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "null")
                query = dict(urllib.parse.parse_qsl(url.query))

                status, response = 404, {"detail": "Not Found"}
                for pattern, handler in fake.routes.items():
                    if (match := re.fullmatch(pattern, key)) is not None:
                        result = handler(body, query | match.groupdict())
                        status, response = result if isinstance(result, tuple) else (200, result)
                        break
                data = json.dumps(response).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _respond

            def log_message(self, *args: typing.Any) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield ServerConfig(f"http://127.0.0.1:{server.server_port}")
        finally:
            server.shutdown()
            server.server_close()


@define
class FakeForge(FakeServer):
    lora_dir: pathlib.Path = field(kw_only=True)
    payloads: list[dict[str, typing.Any]] = field(factory=list)
    ignore_loras: bool = False
    changes: dict[str, str] = field(factory=dict)
    """
    Replacements in the infotext, i.e. the parameters it can't apply.
    """

    _loras: dict[str, pathlib.Path] = field(factory=dict)

    def __attrs_post_init__(self) -> None:
        self.routes = {
            "GET /sdapi/v1/progress": lambda body, query: {"progress": 0},
            "GET /sdapi/v1/options": lambda body, query: {"lora_add_hashes_to_infotext": True},
            "GET /sdapi/v1/loras": lambda body, query: [
                {"name": name, "alias": name, "path": str(path)} for name, path in self._loras.items()
            ],
            "POST /sdapi/v1/refresh-loras": self._refresh,
            "POST /sdapi/v1/txt2img": self._txt2img,
        }

    def _refresh(self, body: typing.Any, query: dict[str, str]) -> None:
        self._loras = {path.stem: path for path in self.lora_dir.rglob("*.safetensors")}

    def _txt2img(self, body: dict[str, typing.Any], query: dict[str, str]) -> dict[str, typing.Any]:
        self.payloads.append(body)
        loaded = [name for name in re.findall(r"<lora:([^:>]+)", body["prompt"]) if name in self._loras]
        hashes = ", ".join(f"{name}: 0123456789ab" for name in loaded if not self.ignore_loras)

        parameters = (body["infotext"] or "\nSteps: 5, Sampler: Euler, Seed: 1").splitlines()[-1]
        for old, new in self.changes.items():
            parameters = parameters.replace(old, new)
        infotext = f'{body["prompt"]}\nNegative prompt: {body["negative_prompt"]}\n{parameters}'
        if hashes:
            infotext += f', Lora hashes: "{hashes}"'

        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", infotext)
        buffer = io.BytesIO()
        Image.new("RGB", (16, 16), (len(self.payloads) * 40 % 256, 0, 0)).save(buffer, "PNG", pnginfo=info)
        return {
            "images": [base64.b64encode(buffer.getvalue()).decode()],
            "parameters": {},
            "info": json.dumps({
                "infotexts": [infotext],
                "extra_generation_params": {"Lora hashes": hashes} if hashes else {},
                "steps": 5,
            }),
        }


@define
class FakeAIToolkit(FakeServer):
    jobs: dict[str, dict[str, typing.Any]] = field(factory=dict)
    training_folder: pathlib.Path | None = None
    running_queues: set[str] = field(factory=set)

    def __attrs_post_init__(self) -> None:
        def action(**changes: typing.Any) -> typing.Callable[[typing.Any, dict[str, str]], typing.Any]:
            def handler(body: typing.Any, query: dict[str, str]) -> typing.Any:
                self.jobs[query["id"]] |= changes
                return self.jobs[query["id"]]
            return handler

        self.routes = {
            "GET /api/auth": lambda body, query: {"isAuthenticated": True},
            "GET /api/settings": lambda body, query: {"TRAINING_FOLDER": str(self.training_folder or "output")},
            "GET /api/jobs": lambda body, query: (
                (200, self.jobs.get(query["id"])) if "id" in query else {"jobs": list(self.jobs.values())}
            ),
            "POST /api/jobs": self._save_job,
            "GET /api/jobs/(?P<id>[^/]+)/start": action(status="queued", info="Job queued", stop=False),
            "GET /api/jobs/(?P<id>[^/]+)/stop": action(status="stopped", info="Job stopped", stop=True),
            "GET /api/jobs/(?P<id>[^/]+)/mark_stopped": action(status="stopped", info="Job stopped", stop=True),
            "GET /api/jobs/(?P<id>[^/]+)/save_now": action(save_now=True),
            "GET /api/jobs/(?P<id>[^/]+)/sample_now": action(sample_now=True),
            "GET /api/queue/(?P<id>[^/]+)/start": lambda body, query: self.running_queues.add(query["id"]) or {},
        }

    def _save_job(self, body: dict[str, typing.Any], query: dict[str, str]) -> typing.Any:
        changes = dict(name=body["name"], gpu_ids=body["gpu_ids"], job_config=json.dumps(body["job_config"]))
        if any(job["name"] == body["name"] and job["id"] != body.get("id") for job in self.jobs.values()):
            return 409, {"error": "Job name already exists"}
        if "id" in body:
            self.jobs[body["id"]] |= changes
            return self.jobs[body["id"]]
        job = dict(
            id=f"job{len(self.jobs)}",
            status="stopped",
            stop=False,
            step=0,
            total_steps=None,
            info="",
            speed_string="",
            pid=None,
        ) | changes
        self.jobs[job["id"]] = job
        return job
