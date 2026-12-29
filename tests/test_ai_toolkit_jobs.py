import contextlib
import json
import os
import pathlib
import typing

import pytest
import yaml
from attrs import define
from benedict import benedict
from loguru import logger

from sd_toolkit.image import TaggedImage
from sd_toolkit.tags import Tags
from sd_toolkit.training import (
    AIToolkitConfig,
    AITKJob,
    AITKJobError,
    AITKRun,
    AITKServer,
    MetricSeries,
    Prompt,
    write_manifest,
)
from sd_toolkit.training.ai_toolkit.run import render_terminal_output
from sd_toolkit.training.ai_toolkit.server import _is_link, _make_job_config, _make_link
from sd_toolkit.training.config.ai_toolkit import hash_manifest, read_config

from tests.conftest import DatasetFactory, make_image
from tests.training_fixtures import FakeAIToolkit, make_lora, make_loss_log, make_sample


type ConfigFactory = typing.Callable[..., AIToolkitConfig]


@pytest.fixture
def make_config(make_dataset: DatasetFactory, tmp_path: pathlib.Path) -> ConfigFactory:
    def factory(name: str = "foo", directory: str = "training") -> AIToolkitConfig:
        config = AIToolkitConfig(
            dataset=make_dataset(),
            raw=benedict({"config": {"name": name, "process": [{
                "type": "sdt_trainer", "train": {"steps": 100}, "datasets": [{"sdt": {}}], "sample": {},
            }]}}),
            protected_tags=Tags(),
            sample_prompts=[Prompt("a")],
        )
        config.select_directory(tmp_path / directory)
        config.write_files()
        return config

    return factory


def test_submit(make_config: ConfigFactory) -> None:
    fake = FakeAIToolkit()
    config = make_config()
    with fake.serve() as server_config:
        server = AITKServer(server_config)
        job = server.submit(config)
        assert job.status.state == "queued" and job.status.total_steps == 100
        assert fake.running_queues == {"0"}
        job_config = json.loads(fake.jobs[job.id]["job_config"])
        assert job_config["config"]["process"][0]["logging"] == {"log_every": 1, "use_ui_logger": True}

        # Attaches to the existing job
        fake.jobs[job.id] |= dict(status="running", step=50, pid=1)
        assert server.submit(config).id == job.id
        assert len(fake.jobs) == 1

        # Stopped jobs aren't started again by themselves
        job.stop()
        assert server.submit(config).status.state == "stopped"
        config.lr = 1e-5
        assert server.submit(config, resume=True).status.state == "queued"
        assert json.loads(fake.jobs[job.id]["job_config"])["config"]["process"][0]["train"]["lr"] == 1e-5

        # The same name in another directory
        other = make_config(directory="other")
        with pytest.raises(ValueError, match="job_name"):
            server.submit(other)
        assert server.submit(other, job_name="foo 2", start=False).status.state == "new"


def test_submit_completed(make_config: ConfigFactory) -> None:
    fake = FakeAIToolkit()
    config = make_config()
    make_lora(pathlib.Path(config.output_dir) / "foo.safetensors", "foo", 100)
    with fake.serve() as server_config:
        job = AITKServer(server_config).submit(config)
        assert job.status.state == "completed"
        assert len(job.wait().loras) == 1
    # The server isn't needed at all
    assert fake.requests == []


def test_submit_unfinished_outputs(make_config: ConfigFactory) -> None:
    fake = FakeAIToolkit()
    config = make_config()
    make_lora(pathlib.Path(config.output_dir) / "foo_000000050.safetensors", "foo", 50)
    with fake.serve() as server_config:
        server = AITKServer(server_config)
        # Not even the second time, when the job exists already
        for _ in range(2):
            assert server.submit(config).status.state == "new"
        assert server.submit(config, resume=True).status.state == "queued"


def test_submit_changes(make_config: ConfigFactory, tmp_path: pathlib.Path) -> None:
    fake = FakeAIToolkit()
    config = make_config()
    output_dir = pathlib.Path(config.output_dir)

    def submitted_lr() -> float:
        return json.loads(fake.jobs["job0"]["job_config"])["config"]["process"][0]["train"]["lr"]

    with fake.serve() as server_config:
        server = AITKServer(server_config)
        # Not running yet, so it's just updated
        for lr in (1.0, 2.0):
            config.lr = lr
            assert server.submit(config, start=False).status.state == "new"
            assert submitted_lr() == lr
        config.lr = 3.0
        server.submit(config)
        config.lr = 4.0
        assert server.submit(config).status.state == "queued"
        assert submitted_lr() == 4.0

        # Running already
        make_lora(output_dir / "foo_000000050.safetensors", "foo", 50)
        fake.jobs["job0"] |= dict(status="running", step=60, pid=1)
        assert server.submit(config, overwrite=True).status.state == "running"
        config.lr = 5.0
        assert server.submit(config).status.state == "running"
        assert submitted_lr() == 4.0
        assert server.submit(config, overwrite=True).status.state == "queued"
        assert submitted_lr() == 5.0
        assert not output_dir.exists() and (tmp_path / "training" / "run_old1" / "foo_000000050.safetensors").exists()

        # Completed. The server leaves its config in the outputs
        make_lora(output_dir / "foo.safetensors", "foo", 100)
        job_config = json.loads(fake.jobs["job0"]["job_config"])
        job_config["config"]["process"][0]["sqlite_db_path"] = "x"
        (output_dir / ".job_config.json").write_text(json.dumps(job_config))
        fake.jobs["job0"] |= dict(status="completed", step=100)
        fake.requests.clear()
        assert server.submit(config, overwrite=True).status.state == "completed"
        assert fake.requests == []

        # Only the dataset has changed
        config.dataset[0].tags.add("new")
        config.write_files()
        assert server.submit(config).status.state == "completed"
        assert server.submit(config, overwrite=True).status.state == "queued"
        assert (tmp_path / "training" / "run_old2" / "foo.safetensors").exists()
        assert len(fake.jobs) == 1

        with pytest.raises(ValueError, match="Only one"):
            server.submit(config, overwrite=True, resume=True)


def test_submit_more_steps(make_config: ConfigFactory) -> None:
    fake = FakeAIToolkit()
    config = make_config()
    with fake.serve() as server_config:
        server = AITKServer(server_config)
        server.submit(config)
        make_lora(pathlib.Path(config.output_dir) / "foo.safetensors", "foo", 100)
        fake.jobs["job0"] |= dict(status="completed", step=100)
        config.steps = 200
        assert server.submit(config).status.state == "completed"
        assert server.submit(config, resume=True).status.state == "queued"


def _tree(path: pathlib.Path) -> dict[str, bytes]:
    return {file.relative_to(path).as_posix(): file.read_bytes() for file in path.rglob("*") if file.is_file()}


@define
class TrainedJob:
    """
    A completed training of `foo` in `training`, the way ai-toolkit leaves it.
    """

    root: pathlib.Path
    fake: FakeAIToolkit
    server: AITKServer
    config: AIToolkitConfig
    job: AITKJob
    make_config: ConfigFactory

    @property
    def run(self) -> AITKRun:
        return self.job.run

    def archive(self, directory: str = "training/v1", name: str | None = "foo_v1", **kwargs: typing.Any) -> AITKRun:
        return self.run.archive(self.root / directory, name=name, server=self.server, **kwargs)

    def link(self, name: str) -> pathlib.Path:
        return self.fake.training_folder / name

    def check(self, name: str, directory: str) -> None:
        """
        Everything must be the same as if it was trained there in the first place.
        """

        run = AITKRun(self.root / directory / "run")
        assert {lora.name for lora in run.loras} == {f"{name}_000000050", name}
        assert run.config()["config"]["name"] == name
        assert len(run.samples()) == 1
        # That's how ai-toolkit finds the one to resume from
        assert max(run.path.glob("*.safetensors"), key=os.path.getctime).stem == name
        assert (self.root / directory / "_latent_cache" / "a.safetensors").is_file()

        row = self.server._find_job(run)
        assert row["name"] == name and row["id"] == self.job.id
        assert self.link(name).samefile(run.path)

        files = [run.path.with_name("config.yaml"), run.path.with_name("manifest.json")]
        contents = [file.read_bytes() for file in files]
        config = self.make_config(name, directory)
        assert [file.read_bytes() for file in files] == contents
        assert json.loads(row["job_config"]) == _make_job_config(config)
        self.check_unchanged(config)

    def check_unchanged(self, config: AIToolkitConfig) -> None:
        with _warnings() as messages:
            assert self.server.submit(config, overwrite=True).status.state == "completed"
        assert messages == []


@contextlib.contextmanager
def _warnings() -> typing.Generator[list[str]]:
    messages: list[str] = []
    logger.enable("sd_toolkit")
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        yield messages
    finally:
        logger.remove(sink)
        logger.disable("sd_toolkit")


@pytest.fixture
def trained(make_config: ConfigFactory, tmp_path: pathlib.Path) -> typing.Generator[TrainedJob]:
    fake = FakeAIToolkit(training_folder=tmp_path / "output")
    config = make_config()
    path = pathlib.Path(config.output_dir)
    with fake.serve() as server_config:
        server = AITKServer(server_config)
        job = server.submit(config)
        for step, name in {50: "foo_000000050", 100: "foo"}.items():
            make_lora(path / f"{name}.safetensors", "foo", step)
        make_sample(path, 50, 0)
        job_config = json.loads(fake.jobs[job.id]["job_config"])
        job_config["config"]["process"][0]["sqlite_db_path"] = "x"
        (path / ".job_config.json").write_text(json.dumps(job_config))
        (path / "config.yaml").write_text(yaml.safe_dump(job_config))
        (path.parent / "_latent_cache").mkdir()
        (path.parent / "_latent_cache" / "a.safetensors").touch()
        _make_link(fake.training_folder / "foo", path)
        fake.jobs[job.id] |= dict(status="completed", step=100)
        yield TrainedJob(tmp_path, fake, server, config, job, make_config)


def test_archive(trained: TrainedJob, tmp_path: pathlib.Path) -> None:
    (tmp_path / "training" / "notebook.ipynb").touch()
    # Into a subdirectory, making place for another version
    archived = trained.archive()
    assert archived.path == tmp_path / "training" / "v1" / "run"
    assert {path.name for path in (tmp_path / "training").iterdir()} == {"notebook.ipynb", "v1"}
    trained.check("foo_v1", "training/v1")
    assert not _is_link(trained.link("foo"))

    # The name and the directory are free now
    assert trained.server.submit(trained.make_config()).status.state == "queued"
    assert len(trained.fake.jobs) == 2
    make_lora(tmp_path / "training" / "run" / "foo.safetensors", "foo", 100)

    # Nothing happens when the notebook is re-run, and the server isn't needed
    trained.fake.requests.clear()
    before = _tree(tmp_path)
    assert trained.archive() == archived
    assert _tree(tmp_path) == before and trained.fake.requests == []
    with pytest.raises(FileExistsError, match="'foo_v1'"):
        trained.archive(name="foo_v2")


def test_archive_unnamed(trained: TrainedJob) -> None:
    trained.fake.jobs[trained.job.id]["name"] = "custom"
    archived = trained.archive("elsewhere", name=None)
    assert {lora.name for lora in archived.loras} == {"foo_000000050", "foo"}
    assert trained.fake.jobs[trained.job.id]["name"] == "custom"
    assert trained.link("custom").samefile(archived.path)


def test_archive_interrupted(trained: TrainedJob, tmp_path: pathlib.Path) -> None:
    # Fails at each of the steps in turn, continuing the next time
    steps = [
        "sd_toolkit.training.ai_toolkit.server.LoraFiles.rename",
        "sd_toolkit.training.loras.write_safetensors_with_metadata",
        "sd_toolkit.training.ai_toolkit.server.move_manifest",
        "sd_toolkit.training.ai_toolkit.server.write_config",
        "sd_toolkit.training.ai_toolkit.server.AITKServer._update_job",
        "sd_toolkit.training.ai_toolkit.server.AITKServer._relink_job",
    ]

    def fail(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise KeyboardInterrupt

    for step in steps:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(step, fail)
            with pytest.raises(KeyboardInterrupt):
                trained.archive()
    trained.archive()
    trained.check("foo_v1", "training/v1")


def test_archive_ui_failure(trained: TrainedJob) -> None:
    # The files are what matters
    trained.fake.training_folder = None
    with _warnings() as messages:
        archived = trained.archive()
    assert len(messages) == 1 and "Archive it again" in messages[0]
    assert len(archived.loras) == 2

    trained.fake.training_folder = trained.root / "output"
    trained.archive()
    trained.check("foo_v1", "training/v1")


def test_archive_deleted_job(trained: TrainedJob) -> None:
    trained.fake.jobs.clear()
    archived = trained.archive()
    config = trained.make_config("foo_v1", "training/v1")
    assert archived.submitted_config() == _make_job_config(config)
    trained.check_unchanged(config)


def test_archive_overwritten(trained: TrainedJob, tmp_path: pathlib.Path) -> None:
    # The files of the next version were written before archiving the previous one
    trained.config.dataset[0].tags.add("new")
    trained.config.lr = 1.0
    trained.config.write_files()
    names = ("config.yaml", "manifest.json", "_latent_cache/a.safetensors")
    before = {name: (tmp_path / "training" / name).read_bytes() for name in names}
    with _warnings() as messages:
        trained.archive("archived")
    assert len(messages) == 1 and "it's left there" in messages[0]
    assert _tree(tmp_path / "training") == before
    assert "lr" not in read_config(tmp_path / "archived" / "config.yaml")["config"]["process"][0]["train"]
    assert not (tmp_path / "archived" / "manifest.json").exists()


def test_archive_errors(trained: TrainedJob, tmp_path: pathlib.Path) -> None:
    fake = trained.fake
    before = _tree(tmp_path)
    row = dict(fake.jobs[trained.job.id])

    fake.jobs[trained.job.id]["status"] = "running"
    with pytest.raises(RuntimeError, match="stop it first"):
        trained.archive()
    fake.jobs[trained.job.id] = dict(row)
    with pytest.raises(ValueError, match="into itself"):
        trained.archive("training/run/x")
    with pytest.raises(ValueError, match="Invalid name"):
        trained.archive(name="a/b")
    fake.jobs["other"] = row | dict(id="other", name="bar", job_config="{}")
    with pytest.raises(ValueError, match="another job named 'bar'"):
        trained.archive(name="bar")
    with pytest.raises(FileNotFoundError):
        AITKRun(tmp_path / "missing").archive(tmp_path / "x", server=trained.server)
    assert _tree(tmp_path) == before and fake.jobs[trained.job.id] == row

    # Another training
    trained.make_config("bar", "other")
    with pytest.raises(FileExistsError, match="another training"):
        trained.archive("other")
    (tmp_path / "other" / "run").mkdir()
    (tmp_path / "other" / "run" / ".job_config.json").write_text(json.dumps(
        _make_job_config(trained.make_config("bar", "other"))
    ))
    with pytest.raises(FileExistsError, match="another training"):
        trained.archive("other")
    assert (tmp_path / "training" / "run").is_dir()

    trained.archive(name="bar", job_name="bar 2")
    assert fake.jobs[trained.job.id]["name"] == "bar 2"


def test_manifest(tmp_path: pathlib.Path) -> None:
    images = [
        TaggedImage(make_image(tmp_path / "data" / name).resolve(), Tags.cast("b, a (x)")) for name in ("a/1.png", "b/2.png")
    ]
    mask = make_image(tmp_path / "data" / "masks" / "1.png")
    contents: set[bytes] = set()
    for directory in ("x", "y/z"):
        path = tmp_path / directory / "manifest.json"
        write_manifest(images, path, mask=lambda image: mask if image is images[0] else None)
        contents.add(path.read_bytes())
    # It doesn't matter where it is
    assert len(contents) == 1
    data = json.loads(contents.pop())
    assert list(data) == ["format", "version", "base_path", "categories", "images"]
    assert data["base_path"] == (tmp_path / "data").resolve().as_posix()
    assert list(data["images"]) == ["a/1.png", "b/2.png"]
    assert data["images"]["a/1.png"]["mask"] == "masks/1.png"

    write_manifest([], tmp_path / "empty.json")
    assert "base_path" not in json.loads((tmp_path / "empty.json").read_text())


def test_legacy_manifest(trained: TrainedJob, tmp_path: pathlib.Path) -> None:
    # From before the manifests had a `base_path`
    manifest = tmp_path / "training" / "manifest.json"
    data = json.loads(manifest.read_text())
    assert pathlib.Path(data["base_path"]) == tmp_path / "src"
    manifest.write_text(
        '{\n"format": "sdt-manifest",\n"version": 1,\n"categories": {},\n"images": {\n'
        + ",\n".join(f'"../src/{path}": {json.dumps(spec)}' for path, spec in data["images"].items())
        + "\n}\n}\n",
        newline="\n",
    )
    submitted = trained.run.path / ".job_config.json"
    for config in (json.loads(submitted.read_text()), json.loads(trained.fake.jobs[trained.job.id]["job_config"])):
        config["sdt_manifest_hash"] = hash_manifest(manifest)
        if "sqlite_db_path" in config["config"]["process"][0]:
            submitted.write_text(json.dumps(config))
        else:
            trained.fake.jobs[trained.job.id]["job_config"] = json.dumps(config)
    legacy = manifest.read_bytes()

    # Not considered changed when it's written in the new format
    trained.check_unchanged(trained.make_config())
    assert manifest.read_bytes() != legacy
    manifest.write_bytes(legacy)
    trained.archive()
    trained.check("foo_v1", "training/v1")


def test_wait(make_config: ConfigFactory) -> None:
    fake = FakeAIToolkit()
    with fake.serve() as server_config:
        job = AITKServer(server_config).submit(make_config())
        fake.jobs[job.id] |= dict(status="error", info="Out of memory")
        with pytest.raises(AITKJobError, match="Out of memory"):
            job.wait()
        fake.jobs[job.id] |= dict(status="completed", step=100)
        assert job.wait() is job.run


def test_run_outputs(tmp_path: pathlib.Path) -> None:
    run = AITKRun(tmp_path)
    assert run.metrics() == {} and run.samples() == [] and run.log() == "" and not run.has_outputs()

    db = make_loss_log(tmp_path / "loss_log.db", 10)
    # Both while it's being written, and afterwards
    assert run.metrics()["loss/loss"] == MetricSeries(tuple(range(10)), tuple(1 / (step + 1) for step in range(10)))
    db.close()
    assert run.metrics().keys() == {"loss/loss", "learning_rate"}

    make_sample(tmp_path, 100, 0, time=5)
    latest = make_sample(tmp_path, 100, 0, time=20)
    first = make_sample(tmp_path, 0, 1, time=1)
    assert [sample.path for sample in run.samples()] == [first, latest]

    (tmp_path / "log.txt").write_bytes(b"start\r\n 10%|#\r 20%|##\r\nend\n")
    assert run.log() == "start\n 20%|##\nend"
    assert run.log(max_lines=1) == "end"

    # The way ai-toolkit writes it
    (tmp_path / "config.yaml").write_text(
        "!!python/object/apply:collections.OrderedDict\n- - - job\n    - extension\n  - - config\n"
        "    - !!python/object/apply:collections.OrderedDict\n      - - - name\n          - foo\n"
    )
    assert run.config() == {"job": "extension", "config": {"name": "foo"}}


def test_render_terminal_output() -> None:
    assert render_terminal_output("abc\rx") == "xbc"
    assert render_terminal_output("\x1b[31mred\x1b[0m\n") == "red\n"
    # Nested progress bars
    assert render_terminal_output("a\nb\x1b[A\rc\n\rd\x1b[K") == "c\nd"


def test_downsample() -> None:
    series = MetricSeries(tuple(range(10)), tuple(map(float, range(10))))
    assert series.downsample(10) is series
    assert series.downsample(5) == MetricSeries((1, 3, 5, 7, 9), (0.5, 2.5, 4.5, 6.5, 8.5))
