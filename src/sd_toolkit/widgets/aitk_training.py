import typing
import pathlib
import re
import struct

import ipywidgets
import traitlets
from attrs import define
from loguru import logger

from sd_toolkit.training.ai_toolkit import MetricSeries, AITKRun, AITKJobStatus, AITKJob
from sd_toolkit.widgets.base import Buffers, command, use_cattrs, BaseWidget
from sd_toolkit.widgets.viewer import GetImageRequest, GetImageResponse, image_key, read_image


type JobAction = typing.Literal["start", "stop", "save_now", "sample_now"]


@define
class JobActionRequest:
    action: JobAction


@define
class RefreshRequest:
    pass


@define
class RefreshResponse:
    live: bool
    """
    Whether anything may still change, i.e. whether to keep refreshing.
    """


@define
class SampleInfo:
    path: str
    key: str
    """
    See `image_key`.
    """
    step: int
    prompt_idx: int


def _eta(status: AITKJobStatus) -> float | None:
    """
    The remaining time in seconds, estimated from the speed.
    """

    if status.state != "running":
        return None
    match = re.fullmatch(r"([\d.]+) (iter/sec|sec/iter)", status.speed)
    if match is None or not (value := float(match[1])):
        return None
    return (status.total_steps - status.step) * (value if match[2] == "sec/iter" else 1 / value)


class AITKTrainingWidget(BaseWidget):
    """
    Shows the progress of a training job of ai-toolkit: the status, the interactive plots of the losses, the samples and
    the log. It's updated while it's displayed and the kernel isn't busy.

    To show several jobs at once, put the widgets into an `ipywidgets.Tab`, e.g.
    `ipywidgets.Tab([AITKTrainingWidget(job) for job in jobs], titles=[...])`.
    """

    _component: str = traitlets.Unicode("aitk_training").tag(sync=True)

    # Traitlets (Py -> JS)
    name: str = traitlets.Unicode("").tag(sync=True)
    status: AITKJobStatus | None = traitlets.Any(None, allow_none=True).tag(
        sync=True,
        **use_cattrs(AITKJobStatus | None),
    )
    """
    `None` if there's no job, only its outputs.
    """
    controllable: bool = traitlets.Bool(False).tag(sync=True)
    eta: float | None = traitlets.Float(None, allow_none=True).tag(sync=True)
    metrics: dict[str, dict[str, bytes]] = traitlets.Dict().tag(sync=True)
    """
    The `steps` and the `values` of the metrics, as arrays of little-endian 32-bit integers and floats respectively.
    """
    samples: list[SampleInfo] = traitlets.List(default_value=[]).tag(
        sync=True,
        **use_cattrs(list[SampleInfo]),
    )
    prompts: list[str] = traitlets.List(traitlets.Unicode()).tag(sync=True)
    log: str = traitlets.Unicode("").tag(sync=True)
    problem: str = traitlets.Unicode("").tag(sync=True)
    """
    Why the information might be outdated (e.g. the server isn't responding).
    """

    _MAX_POINTS: typing.ClassVar[int] = 4000

    _job: AITKJob | None
    _run: AITKRun
    _log_lines: int
    _signatures: dict[str, typing.Any]

    def __init__(
        self,
        job: AITKJob | AITKRun,
        *,
        log_lines: int = 300,
        out: ipywidgets.Output | None = None,
    ):
        """
        :param job: Or just a run, to look at the outputs of a finished training.
        :param log_lines: How many last lines of the log to show.
        :param out: If specified, the output of event handlers will be captured into it.
        """

        self._job = job if isinstance(job, AITKJob) else None
        self._run = job.run if isinstance(job, AITKJob) else job
        self._log_lines = log_lines
        self._signatures = {}

        super().__init__(out=out)

        self.controllable = self._job is not None and self._job.id is not None
        self.refresh()

    def refresh(self) -> None:
        """
        Updates everything that has changed. Called periodically by the frontend.
        """

        problems: list[str] = []
        for update in (
            self._refresh_status,
            self._refresh_config,
            self._refresh_metrics,
            self._refresh_samples,
            self._refresh_log,
        ):
            try:
                update()
            except Exception as e:
                logger.opt(exception=True).debug("Failed to update the training widget")
                problems.append(f"{type(e).__name__}: {e}")
                # So that it's retried
                self._signatures.clear()
        self.problem = "\n".join(problems)

    def _changed(self, name: str, *paths: pathlib.Path) -> bool:
        """
        Whether any of the files changed since the last call.
        """

        signature: list[tuple[int, int] | None] = []
        for path in paths:
            try:
                stat = path.stat()
                signature.append((stat.st_mtime_ns, stat.st_size))
            except FileNotFoundError:
                signature.append(None)
        if self._signatures.get(name) == signature:
            return False
        self._signatures[name] = signature
        return True

    def _refresh_status(self) -> None:
        if self._job is None:
            return
        try:
            status = self._job.refresh()
        finally:
            # The last known one is still better than nothing
            self.status = self._job.status
        self.eta = _eta(status)

    def _refresh_config(self) -> None:
        if not self._changed("config", self._run.path / "config.yaml"):
            return
        config = self._run.config()
        if config is None:
            self.name = self._run.path.name
            return
        self.name = str(config["config"]["name"])
        samples = config["config"]["process"][0].get("sample", {}).get("samples") or []
        self.prompts = [str(sample.get("prompt", "")) for sample in samples]

    def _refresh_metrics(self) -> None:
        # The recent changes are only in the write-ahead log
        if not self._changed("metrics", self._run.path / "loss_log.db", self._run.path / "loss_log.db-wal"):
            return
        self.metrics = {
            key: self._pack(series.downsample(self._MAX_POINTS))
            for key, series in self._run.metrics().items()
        }

    @staticmethod
    def _pack(series: MetricSeries) -> dict[str, bytes]:
        return dict(
            steps=struct.pack(f"<{len(series)}i", *series.steps),
            values=struct.pack(f"<{len(series)}f", *series.values),
        )

    def _refresh_samples(self) -> None:
        self.samples = [
            SampleInfo(path=str(sample.path), key=image_key(sample.path), step=sample.step, prompt_idx=sample.prompt_idx)
            for sample in self._run.samples()
        ]

    def _refresh_log(self) -> None:
        if self._changed("log", self._run.path / "log.txt"):
            self.log = self._run.log(self._log_lines)

    @command
    def do_refresh(self, msg: RefreshRequest) -> RefreshResponse:
        self.refresh()
        return RefreshResponse(live=self.controllable and self.status is not None and self.status.state != "completed")

    @command
    def job_action(self, msg: JobActionRequest) -> None:
        if self._job is None:
            raise RuntimeError("There's no job to control")
        match msg.action:
            case "start":
                self._job.start()
            case "stop":
                self._job.stop()
            case "save_now":
                self._job.save_now()
            case "sample_now":
                self._job.sample_now()
        self.refresh()

    @command
    def get_image(self, msg: GetImageRequest, buffers: Buffers) -> tuple[GetImageResponse, Buffers]:
        if msg.path not in {sample.path for sample in self.samples}:
            raise ValueError(f"{msg.path} is not a sample known to this widget")
        path = pathlib.Path(msg.path)
        key = image_key(path)
        mime, data = read_image(path, key, msg.thumbnail)
        return GetImageResponse(key=key, mime=mime), [data]


__all__ = [
    "AITKTrainingWidget",
]
