"""
Reading the outputs of a training run of ai-toolkit: the log, the losses, the samples and the checkpoints.
"""

import typing
import pathlib
import contextlib
import json
import re
import sqlite3

import attrs
from attrs import define, field
import yaml

from sd_toolkit.image import TaggedImage
from sd_toolkit.tags import Tags
from sd_toolkit.training.config.ai_toolkit import AITKPaths
from sd_toolkit.training.loras import LoraFiles
if typing.TYPE_CHECKING:
    from sd_toolkit.training.ai_toolkit.server import AITKServer


SUBMITTED_CONFIG_NAME: typing.Final[str] = ".job_config.json"
"""
Where the server writes the config of the job when starting it.
"""

# `<time in ms>__<step>_<index of the prompt>.<extension>`
_SAMPLE_NAME: typing.Final[re.Pattern] = re.compile(r"(\d+)__(\d+)_(\d+)\.(?:png|jpe?g|webp)", re.IGNORECASE)

# Control sequences of a terminal: colors, cursor movement (CSI), window titles (OSC)
_ESCAPE_SEQUENCE: typing.Final[re.Pattern] = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b.?")


@define(frozen=True)
class MetricSeries:
    """
    The values of a metric (e.g. a loss) by the training step.
    """

    steps: tuple[int, ...]
    values: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.steps)

    def downsample(self, max_points: int) -> MetricSeries:
        """
        Averages the values over equal ranges, if there are more than `max_points`.
        """

        if len(self) <= max_points:
            return self
        bounds = [idx * len(self) // max_points for idx in range(max_points + 1)]
        ranges = list(zip(bounds, bounds[1:]))
        return MetricSeries(
            steps=tuple(self.steps[stop - 1] for _, stop in ranges),
            values=tuple(sum(self.values[start:stop]) / (stop - start) for start, stop in ranges),
        )


@define(frozen=True)
class AITKSample:
    """
    An image generated during the training.
    """

    path: pathlib.Path
    step: int
    prompt_idx: int


def save_root(job_config: typing.Mapping[str, typing.Any]) -> pathlib.Path | None:
    """
    The output directory in a config, if it's specified there as an absolute path.
    """

    try:
        root = job_config["config"]["process"][0].get("save_root")
    except (KeyError, IndexError, AttributeError, TypeError):
        return None
    # Note: Relative paths are relative to ai-toolkit
    return pathlib.Path(root).resolve() if root and pathlib.Path(root).is_absolute() else None


def render_terminal_output(text: str) -> str:
    """
    What a terminal would show after printing the text: progress bars overwrite themselves instead of repeating.
    """

    lines: list[list[str]] = [[]]
    row = col = 0

    def write(chunk: str) -> None:
        nonlocal col
        line = lines[row]
        if len(line) < col:
            line.extend(" " * (col - len(line)))
        line[col:col + len(chunk)] = chunk
        col += len(chunk)

    pos = 0
    for match in re.finditer(rf"{_ESCAPE_SEQUENCE.pattern}|[\r\n\b]", text):
        if match.start() > pos:
            write(text[pos:match.start()])
        pos = match.end()

        match match[0]:
            case "\r":
                col = 0
            case "\n":
                row, col = row + 1, 0
                if row == len(lines):
                    lines.append([])
            case "\b":
                col = max(col - 1, 0)
            case _ if match[2] is not None:
                count = int(match[1]) if match[1].isdigit() else None
                match match[2]:
                    case "A":
                        row = max(row - (count or 1), 0)
                    case "B":
                        row += count or 1
                        lines.extend([] for _ in range(row + 1 - len(lines)))
                    case "C":
                        col += count or 1
                    case "D":
                        col = max(col - (count or 1), 0)
                    case "K" if not count:
                        del lines[row][col:]
                    case "K" if count == 2:
                        lines[row].clear()
    if pos < len(text):
        write(text[pos:])

    return "\n".join("".join(line).rstrip() for line in lines)


@define(frozen=True)
class AITKRun:
    """
    The output directory of a training run of ai-toolkit (`AIToolkitConfig.output_dir`). It's only read (except by
    `archive`), so it doesn't matter how the training was launched, or whether it's still in progress.
    """

    path: pathlib.Path = field(converter=lambda path: pathlib.Path(path).resolve())

    @property
    def loras(self) -> LoraFiles:
        """
        The saved checkpoints.
        """

        return LoraFiles.from_directory(self.path)

    def config(self) -> dict[str, typing.Any] | None:
        """
        The config the run was launched with, or `None` if it wasn't launched yet.
        """

        path = self.path / "config.yaml"
        if not path.is_file():
            return None
        # Note: Written with `yaml.dump`, so it may contain tags of some Python types
        with path.open("r", encoding="utf-8") as f:
            return yaml.load(f, Loader=_ConfigLoader)

    def submitted_config(self) -> dict[str, typing.Any] | None:
        """
        The config exactly as it was submitted to the server (see `AITKServer.submit`), or `None` if the run wasn't
        launched by it.
        """

        path = self.path / SUBMITTED_CONFIG_NAME
        if not path.is_file():
            return None
        config = json.loads(path.read_text(encoding="utf-8"))
        # Added by the server
        config["config"]["process"][0].pop("sqlite_db_path", None)
        return config

    def archive(
        self,
        directory: pathlib.Path | str,
        *,
        name: str | None = None,
        job_name: str | None = None,
        server: AITKServer | None = None,
    ) -> AITKRun:
        """
        Moves a finished training out of the way of the next version, e.g.
        `AITKRun("run").archive("no_masks", name="foo_no_masks")`: the outputs, along with the config, the manifest and
        the latents cache next to them. The result is the same as if it was trained there in the first place, also in
        ai-toolkit's UI. The copies made by `LoraFiles.deploy` are left as they are.

        It's safe to call it again (e.g. when re-running a notebook), even if there's another training in the original
        directory by then: if the run was archived already, it's only returned, and the server isn't needed. If it was
        interrupted halfway, or the UI couldn't be updated, it continues from there.

        If the config or the manifest were overwritten since the training (i.e. they're of the next version), they're
        left alone, as well as the latents cache.

        :param directory: The same as for `TrainingConfig.select_directory`, on the same drive.
        :param name: The new name of the LoRA. The checkpoints and their sidecar files are renamed (see
            `LoraFiles.rename`).
        :param job_name: The new name of the job in the UI. By default, it's the same as the LoRA's, unless it was given
            another one, which is kept then.
        :param server: Defaults to the one from the user configuration.
        """

        from sd_toolkit.training.ai_toolkit.server import AITKServer

        paths = AITKPaths.in_directory(directory)
        archived = AITKRun(paths.output)
        # Note: The path in it is updated last
        config = archived.submitted_config()
        if config is not None and save_root(config) == archived.path:
            if name is not None and (existing := config["config"]["name"]) != name:
                raise FileExistsError(f"There's another training in {directory} already, {existing!r}")
            return archived

        if server is None:
            server = AITKServer()
        server._archive_run(self, paths, name=name, job_name=job_name)
        return archived

    def samples(self) -> list[AITKSample]:
        """
        The sample images, sorted by the step and then by the prompt.
        """

        directory = self.path / "samples"
        if not directory.is_dir():
            return []

        # If the training was resumed, some of the steps may have been sampled several times. The latest ones are used
        latest: dict[tuple[int, int], tuple[int, pathlib.Path]] = {}
        for path in directory.iterdir():
            if (match := _SAMPLE_NAME.fullmatch(path.name)) is None:
                continue
            time, step, prompt_idx = map(int, match.groups())
            key = (step, prompt_idx)
            if key not in latest or latest[key][0] < time:
                latest[key] = (time, path)
        return [AITKSample(path, step, idx) for (step, idx), (_, path) in sorted(latest.items())]

    def sample_images(self) -> list[TaggedImage]:
        """
        The same as `samples`, for viewing them in the widgets (e.g. `PreviewWidget`).
        """

        return [TaggedImage(sample.path, Tags()) for sample in self.samples()]

    def metrics(self) -> dict[str, MetricSeries]:
        """
        The logged metrics by their names, e.g. `loss/loss` and `learning_rate`. Empty if the config doesn't have
        `logging.use_ui_logger` on.
        """

        path = self.path / "loss_log.db"
        if not path.is_file():
            return {}

        points: dict[str, tuple[list[int], list[float]]] = {}
        # Note: Not opened as read-only, since then SQLite can't read a database in the WAL mode after it was closed
        with contextlib.closing(sqlite3.connect(path, timeout=30)) as db:
            try:
                rows = db.execute("SELECT key, step, value_real FROM metrics WHERE value_real IS NOT NULL ORDER BY step")
                for key, step, value in rows:
                    steps, values = points.setdefault(key, ([], []))
                    steps.append(step)
                    values.append(value)
            except sqlite3.OperationalError as e:
                # It's only being created
                if "no such table" not in str(e):
                    raise
        return {key: MetricSeries(tuple(steps), tuple(values)) for key, (steps, values) in sorted(points.items())}

    def log(self, max_lines: int | None = None) -> str:
        """
        The output of the trainer, as a terminal would show it.

        :param max_lines: Only return this many last lines.
        """

        path = self.path / "log.txt"
        if not path.is_file():
            return ""

        with path.open("rb") as f:
            if max_lines is not None:
                # Progress bars take much more space in the file than when shown, hence the margin
                size = f.seek(0, 2)
                f.seek(max(0, size - max(max_lines * 2000, 1 << 18)))
            text = f.read().decode("utf-8", errors="replace").replace("\r\n", "\n")

        lines = render_terminal_output(text).rstrip().split("\n")
        return "\n".join(lines if max_lines is None else lines[-max_lines:])

    def last_step(self) -> int:
        """
        The step of the latest checkpoint, or 0 if there are none.
        """

        return max((lora.step or 0 for lora in self.loras), default=0)

    def has_outputs(self) -> bool:
        return len(self.loras) > 0 or (self.path / "loss_log.db").is_file()


class _ConfigLoader(yaml.SafeLoader):
    pass


_ConfigLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/object/apply:collections.OrderedDict",
    lambda loader, suffix, node: dict(loader.construct_sequence(node, deep=True)[0]),
)


__all__ = [
    "SUBMITTED_CONFIG_NAME",
    "MetricSeries",
    "AITKSample",
    "save_root",
    "render_terminal_output",
    "AITKRun",
]
