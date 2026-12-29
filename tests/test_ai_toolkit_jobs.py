import json
import pathlib
import typing

import pytest
from benedict import benedict

from sd_toolkit.tags import Tags
from sd_toolkit.training import AIToolkitConfig, AITKJobError, AITKRun, AITKServer, MetricSeries, Prompt
from sd_toolkit.training.ai_toolkit.run import render_terminal_output

from tests.conftest import DatasetFactory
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
