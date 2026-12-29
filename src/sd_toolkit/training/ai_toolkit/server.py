"""
Running training jobs in the UI server of ai-toolkit.
"""

import typing
import itertools
import json
import pathlib
import time

from attrs import define
from loguru import logger
from xxhash import xxh3_128_hexdigest

from sd_toolkit.config import Config
from sd_toolkit.servers import ServerConfig, ServerError, ServerUnavailableError, LocalServer
from sd_toolkit.training.ai_toolkit.run import AITKRun
from sd_toolkit.training.config import AIToolkitConfig


_CHANGED_HINT: typing.Final[str] = (
    "a different config or dataset. Pass overwrite=True to start over, or select another directory to keep both"
)


type AITKJobState = typing.Literal["new", "queued", "running", "stopping", "stopped", "error", "completed"]

ACTIVE_STATES: typing.Final[frozenset[AITKJobState]] = frozenset({"queued", "running", "stopping"})


@define(frozen=True)
class AITKJobStatus:
    state: AITKJobState
    """
    `new` means it was never started.
    """
    step: int
    total_steps: int
    info: str = ""
    """
    What the job is doing, or the error message.
    """
    speed: str = ""

    @property
    def active(self) -> bool:
        """
        Whether the job is running or going to.
        """

        return self.state in ACTIVE_STATES


class AITKJobError(RuntimeError):
    """
    The training failed or was stopped.
    """


# In the job configs, next to `config`, where ai-toolkit ignores it. The manifest is only referred to by its path, so
# without this it wouldn't be known if it has changed
_MANIFEST_HASH_KEY: typing.Final[str] = "sdt_manifest_hash"


def _make_job_config(config: AIToolkitConfig) -> dict[str, typing.Any]:
    result = config.build()
    result[_MANIFEST_HASH_KEY] = xxh3_128_hexdigest(pathlib.Path(config.manifest_path).read_bytes())
    # In the form it's read back in, to be compared with
    return json.loads(json.dumps(result))


def _archive(path: pathlib.Path, *, timeout: float = 90) -> pathlib.Path:
    """
    Renames a directory to a free name.
    """

    target = next(
        target for idx in itertools.count(1)
        if not (target := path.with_name(f"{path.name}_old{idx}")).exists()
    )
    deadline = time.monotonic() + timeout
    while True:
        try:
            return path.rename(target)
        except PermissionError:
            # On Windows, it's still used by the job, which takes a while to stop
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def _save_root(job_config: typing.Mapping[str, typing.Any]) -> pathlib.Path | None:
    try:
        root = job_config["config"]["process"][0].get("save_root")
    except (KeyError, IndexError, AttributeError, TypeError):
        return None
    # Note: Relative paths are relative to ai-toolkit
    return pathlib.Path(root).resolve() if root and pathlib.Path(root).is_absolute() else None


class AITKJob:
    """
    A training job of ai-toolkit. Get it with `AITKServer.submit`.

    The job is run by the server, so restarting the kernel (or even closing the server) doesn't affect it.
    """

    server: AITKServer
    run: AITKRun
    """
    The outputs of the job.
    """
    id: str | None
    """
    `None` if the training was completed earlier, and the server wasn't asked about it.
    """

    _status: AITKJobStatus

    def __init__(self, server: AITKServer, run: AITKRun, id: str | None, status: AITKJobStatus):
        self.server = server
        self.run = run
        self.id = id
        self._status = status

    @property
    def status(self) -> AITKJobStatus:
        """
        The status as of the last `refresh`.
        """

        return self._status

    def refresh(self) -> AITKJobStatus:
        """
        Asks the server for the current status.
        """

        if self.id is not None:
            row = self.server.request("GET", "/api/jobs", params={"id": self.id})
            if row is None:
                raise AITKJobError("The job was deleted from ai-toolkit")
            self._status = self._parse_status(row)
        return self._status

    @staticmethod
    def _parse_status(row: typing.Mapping[str, typing.Any]) -> AITKJobStatus:
        state: AITKJobState = row["status"]
        if state == "running" and row["stop"]:
            state = "stopping"
        elif state == "stopped" and row["step"] == 0 and row["pid"] is None and not row["info"]:
            # The same as what a job is created with
            state = "new"

        total_steps = row["total_steps"]
        if total_steps is None:
            total_steps = json.loads(row["job_config"])["config"]["process"][0].get("train", {}).get("steps", 0)
        return AITKJobStatus(
            state=state,
            step=row["step"],
            total_steps=total_steps,
            info=row["info"],
            speed=row["speed_string"],
        )

    def _action(self, name: str) -> None:
        if self.id is None:
            raise RuntimeError("The training is already completed")
        self.server.request("GET", f"/api/jobs/{self.id}/{name}")

    def start(self) -> None:
        """
        Queues the job (and starts the queue). If it has already made any checkpoints, it's resumed from the last one.
        """

        if self.refresh().active:
            return
        self._action("start")
        row = self.server.request("GET", "/api/jobs", params={"id": self.id})
        self.server.request("GET", f"/api/queue/{row['gpu_ids']}/start")
        self._status = self._parse_status(row)

    def stop(self) -> None:
        """
        Stops the job. What was trained since the last checkpoint is lost (see `save_now`).
        """

        if not self.refresh().active:
            return
        if self._status.state == "queued":
            # Not running yet, so there's nothing to notice the request to stop
            self._action("mark_stopped")
        else:
            self._action("stop")
        self.refresh()

    def save_now(self) -> None:
        """
        Saves a checkpoint after the current step.
        """

        self._require_running()
        self._action("save_now")

    def sample_now(self) -> None:
        """
        Generates the samples after the current step.
        """

        self._require_running()
        self._action("sample_now")

    def _require_running(self) -> None:
        # Otherwise, it'd be done right after the job is started again
        if (status := self.refresh()).state != "running":
            raise RuntimeError(f"The job isn't running ({status.state})")

    def wait(self, *, poll_interval: float = 5) -> AITKRun:
        """
        Waits until the job is completed, e.g. to generate the previews afterwards. Interrupting it doesn't stop the job.

        Note that the kernel is busy while waiting, so an `AITKTrainingWidget` doesn't update in the meantime.

        :raises AITKJobError: If the job fails or is stopped.
        """

        available = True
        while True:
            try:
                status = self.refresh()
                available = True
            except ServerUnavailableError as e:
                # The job doesn't depend on the server, but there's no other way to know when it finishes
                if available:
                    logger.warning(f"{e}. Waiting for it to come back")
                available = False
            else:
                if status.state == "completed":
                    return self.run
                if not status.active:
                    raise AITKJobError(f"The job isn't running ({status.state}): {status.info}")
            time.sleep(poll_interval)

    def __repr__(self) -> str:
        status = self._status
        return f"<AITKJob: {status.state}, step {status.step}/{status.total_steps}, {str(self.run.path)!r}>"


class AITKServer(LocalServer):
    """
    The UI server of ai-toolkit (what `npm run start` in its `ui` directory starts).
    """

    NAME: typing.ClassVar[str] = "ai-toolkit"

    def __init__(self, config: ServerConfig | None = None):
        """
        :param config: Defaults to `Config.ai_toolkit_server`.
        """

        super().__init__(config if config is not None else Config.get().ai_toolkit_server)

    @typing.override
    def _ping(self) -> None:
        self._check_status(self._send("GET", "/api/auth", timeout=10))

    def _find_job(self, run: AITKRun) -> dict[str, typing.Any] | None:
        # Not by the name, since that can be changed, or be the same for different runs
        for row in self.request("GET", "/api/jobs", params={"job_type": "train"})["jobs"]:
            if _save_root(json.loads(row["job_config"])) == run.path:
                return row
        return None

    def submit(
        self,
        config: AIToolkitConfig,
        *,
        start: bool = True,
        resume: bool = False,
        overwrite: bool = False,
        job_name: str | None = None,
        gpu_ids: str = "0",
    ) -> AITKJob:
        """
        Queues a training job. Jobs with the same `gpu_ids` are run one after another, so several can be submitted.

        It's safe to call it again (e.g. when re-running a notebook). The jobs are told apart by their output
        directories, and an existing one is only returned, not started again. If the config or the dataset have changed
        since then, it depends on the job:

        - If it hasn't started running yet, it's updated.
        - Otherwise, there's only a warning, unless `resume` or `overwrite` are set.

        If the training was completed and nothing has changed, the server isn't even needed.

        :param config: Its files must be written already (see `TrainingConfig.write_files`).
        :param start: Whether to start the job if it's new. Otherwise, do it later with `AITKJob.start`.
        :param resume: Continue the job from the last checkpoint with the current config, if it was stopped or failed,
            or if it was completed but the config has more steps now.
        :param overwrite: If anything has changed, start over (stopping the job if it's running). The previous outputs
            aren't deleted, their directory is only renamed (to `<name>_old<number>`). Does nothing if nothing has
            changed, so it can be left on.
        :param job_name: The name of the job in the UI, which must be unique. Defaults to the name of the LoRA. Only
            used when creating it.
        :param gpu_ids: The index of the GPU to train on (or several, separated by commas). Only used when creating it.
        """

        if resume and overwrite:
            raise ValueError("Only one of `resume` and `overwrite` can be specified")
        if config.config_path is None or not pathlib.Path(config.manifest_path).is_file():
            raise RuntimeError("Call `select_directory` and `write_files` on the config first")

        run = AITKRun(config.output_dir)
        job_config = _make_job_config(config)

        last_step = run.last_step()
        if last_step >= config.steps:
            # Note: It's unknown if the training wasn't launched by the server
            previous = run.submitted_config()
            changed = previous is not None and previous != job_config
            if not changed or not overwrite:
                logger.info(f"The training in {run.path} is already completed")
                if changed:
                    logger.warning(f"The training was completed with {_CHANGED_HINT}")
                return AITKJob(self, run, None, AITKJobStatus("completed", last_step, config.steps))

        self.ensure_running()
        row = self._find_job(run)
        if row is None:
            row = self._create_job(job_name if job_name is not None else config.name, gpu_ids, job_config)

        job = AITKJob(self, run, row["id"], AITKJob._parse_status(row))
        status = job.status
        changed = json.loads(row["job_config"]) != job_config

        if status.state in ("new", "queued") and changed:
            self._update_job(row, job_config)
            logger.info("Updated the config of the job, which hasn't started yet")
        if status.state == "queued":
            return job
        if status.state == "new":
            if run.has_outputs() and not resume:
                if not overwrite:
                    logger.warning(
                        f"{run.path} already has the outputs of an unfinished training (of a deleted job), so the job "
                        "isn't started. Pass resume=True to continue it, overwrite=True to start over, or select "
                        "another directory"
                    )
                    return job
                logger.info(f"Moved the previous outputs to {_archive(run.path)}")
            if start:
                job.start()
            return job

        if changed and overwrite:
            if status.active:
                logger.info("Stopping the job, to start it over with the new config")
                job.stop()
            if run.path.exists():
                logger.info(f"Moved the previous outputs to {_archive(run.path)}")
            self._update_job(row, job_config)
            job.start()
        elif status.active:
            if changed:
                logger.warning(f"The job is already running with {_CHANGED_HINT}")
        elif resume and (status.state != "completed" or status.step < config.steps):
            if changed:
                self._update_job(row, job_config)
            job.start()
        elif changed:
            logger.warning(f"The job is {status.state} at step {status.step}, and was launched with {_CHANGED_HINT}")
        elif status.state != "completed":
            logger.warning(
                f"The job is {status.state} at step {status.step} ({status.info}). Pass resume=True to continue it from "
                "the last checkpoint"
            )
        return job

    def _update_job(self, row: dict[str, typing.Any], job_config: dict[str, typing.Any]) -> None:
        self.request("POST", "/api/jobs", json=dict(
            id=row["id"],
            name=row["name"],
            gpu_ids=row["gpu_ids"],
            job_config=job_config,
        ))

    def _create_job(self, name: str, gpu_ids: str, job_config: dict[str, typing.Any]) -> dict[str, typing.Any]:
        try:
            return self.request("POST", "/api/jobs", json=dict(name=name, gpu_ids=gpu_ids, job_config=job_config))
        except ServerError as e:
            if e.status != 409:
                raise
            raise ValueError(
                f"ai-toolkit already has a job named {name!r} with another output directory. Pass a different "
                "`job_name` (it doesn't affect the name of the LoRA), or delete that job"
            ) from e


__all__ = [
    "AITKJobState",
    "AITKJobStatus",
    "AITKJobError",
    "AITKJob",
    "AITKServer",
]
