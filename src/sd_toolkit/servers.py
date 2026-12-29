"""
Talking to the local servers of other tools (e.g. ai-toolkit, Forge) over HTTP, starting them if necessary.
"""

import typing
import pathlib
import abc
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from attrs import define, field
import attrs
from loguru import logger
if typing.TYPE_CHECKING:
    import requests


# Set by Jupyter or by our own virtual environment, and break other Python programs (e.g. their matplotlib can't load
# Jupyter's backend)
_KERNEL_ENV_VARS: typing.Final[tuple[str, ...]] = (
    "MPLBACKEND",
    "VIRTUAL_ENV",
    "VIRTUAL_ENV_PROMPT",
    "PYTHONHOME",
    "PYTHONPATH",
)

_UNUSABLE_TIMEOUT: typing.Final[float] = 60
"""
How long a server may respond with errors while starting, in seconds.
"""


@define(frozen=True)
class ServerConfig:
    """
    Where a server is, and (optionally) how to start it.
    """

    url: str = field(converter=lambda url: url.rstrip("/"))
    command: tuple[str, ...] | None = field(default=None, converter=attrs.converters.optional(tuple))
    """
    Started (in `cwd`) when the server is needed but isn't running. `None` means it has to be started by hand.
    """
    cwd: pathlib.Path | None = field(default=None, converter=attrs.converters.optional(pathlib.Path))
    env: dict[str, str] = field(factory=dict)
    """
    Extra environment variables for `command`.
    """
    auth: str | tuple[str, str] | None = field(default=None, repr=False)
    """
    A bearer token, or a username and a password.
    """
    start_timeout: float = 600
    """
    How long to wait for the server to start, in seconds.
    """


class ServerError(RuntimeError):
    """
    The server refused a request.
    """

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class ServerUnavailableError(ConnectionError):
    """
    The server isn't running (and couldn't be started).
    """


class LocalServer(abc.ABC):
    """
    Base class for the clients of local servers. The server is started on the first request that needs it (see
    `ensure_running`), if `ServerConfig.command` is set.
    """

    NAME: typing.ClassVar[str]

    # By url, shared by all the instances, so that re-running a cell doesn't lose track of the process
    _processes: typing.ClassVar[dict[str, subprocess.Popen]] = {}

    config: ServerConfig

    def __init__(self, config: ServerConfig):
        self.config = config

    def is_running(self) -> bool:
        """
        Whether the server is ready for requests.
        """

        try:
            self._ping()
        except (ServerError, ServerUnavailableError):
            return False
        return True

    @abc.abstractmethod
    def _ping(self) -> None:
        """
        Makes a cheap request.

        :raises ServerUnavailableError: If the server doesn't respond.
        :raises ServerError: If something does respond, but it isn't usable (yet).
        """

    def ensure_running(self) -> None:
        """
        Starts the server if it isn't running, and waits for it to get ready.
        """

        try:
            self._ping()
            return
        except ServerUnavailableError as e:
            if self.config.command is None:
                raise ServerUnavailableError(
                    f"{self.NAME} isn't running at {self.config.url}. Start it, or set the `command` in its "
                    "ServerConfig to have it started automatically"
                ) from e

            process = self._processes.get(self.config.url)
            if process is None or process.poll() is not None:
                process = self._launch(self.config.command)
                self._processes[self.config.url] = process
        except ServerError as e:
            if e.status in (401, 403):
                raise
            # It might be starting already
            process = None

        logger.info(f"Waiting for {self.NAME} to start at {self.config.url}")
        start = time.monotonic()
        first_error: float | None = None
        while True:
            try:
                self._ping()
                break
            except ServerUnavailableError as e:
                if process is not None and process.poll() is not None:
                    raise ServerUnavailableError(
                        f"{self.NAME} exited with code {process.returncode} while starting"
                    ) from e
                if time.monotonic() - start > self.config.start_timeout:
                    raise ServerUnavailableError(
                        f"{self.NAME} didn't start in {self.config.start_timeout} seconds"
                    ) from e
            except ServerError as e:
                # Some servers start responding shortly before they're ready
                first_error = first_error if first_error is not None else time.monotonic()
                if e.status in (401, 403) or time.monotonic() - first_error > _UNUSABLE_TIMEOUT:
                    raise
            time.sleep(1)
        logger.info(f"{self.NAME} is ready")

    def _launch(self, command: tuple[str, ...]) -> subprocess.Popen:
        env = {key: value for key, value in os.environ.items() if key.upper() not in _KERNEL_ENV_VARS}
        # Our own virtual environment mustn't provide the server's `python`
        env["PATH"] = os.pathsep.join(
            path for path in os.environ.get("PATH", "").split(os.pathsep)
            if path and not pathlib.Path(path).is_relative_to(sys.prefix)
        )
        env |= self.config.env

        program = command[0]
        if self.config.cwd is not None and (self.config.cwd / program).is_file():
            program = str(self.config.cwd / program)
        else:
            # Looked up explicitly, because on Windows it may be a .cmd file, which wouldn't be found by its bare name
            program = shutil.which(program, path=env["PATH"]) or program

        logger.info(f"Starting {self.NAME}: {' '.join(command)}")
        if sys.platform == "win32":
            # In its own window, so that its output can be seen, and Ctrl+C works
            return subprocess.Popen(
                [program, *command[1:]],
                cwd=self.config.cwd,
                env=env,
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )

        with tempfile.NamedTemporaryFile(prefix=f"{self.NAME}-", suffix=".log", delete=False) as log:
            logger.info(f"The output of {self.NAME} goes to {log.name}")
            return subprocess.Popen(
                [program, *command[1:]],
                cwd=self.config.cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def stop(self) -> bool:
        """
        Stops the server, if it was started from this kernel. A server started in any other way is left alone.

        :returns: Whether it was stopped.
        """

        process = self._processes.pop(self.config.url, None)
        if process is None or process.poll() is not None:
            logger.info(f"{self.NAME} wasn't started from here, not stopping it")
            return False

        # The actual server is usually a descendant of the process (e.g. of a shell or a package manager)
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
        return True

    def _send(
        self,
        method: str,
        path: str,
        *,
        json: typing.Any = None,
        params: typing.Mapping[str, typing.Any] | None = None,
        timeout: float | tuple[float, float | None] = 30,
    ) -> requests.Response:
        """
        Makes a request without checking the status of the response.
        """

        import requests

        headers: dict[str, str] = {}
        auth: tuple[str, str] | None = None
        if isinstance(self.config.auth, str):
            headers["Authorization"] = f"Bearer {self.config.auth}"
        else:
            auth = self.config.auth

        with requests.Session() as session:
            # Ignores the proxies, since the server is local
            session.trust_env = False
            try:
                return session.request(
                    method,
                    f"{self.config.url}{path}",
                    json=json,
                    params=params,
                    headers=headers,
                    auth=auth,
                    timeout=timeout,
                )
            except requests.RequestException as e:
                raise ServerUnavailableError(f"{self.NAME} doesn't respond at {self.config.url}: {e}") from e

    def _check_status(self, response: requests.Response) -> None:
        if not response.ok:
            raise ServerError(
                f"{self.NAME} responded with {response.status_code} to {response.request.method} "
                f"{response.request.path_url}: {self._error_detail(response)}",
                response.status_code,
            )

    def request(
        self,
        method: str,
        path: str,
        *,
        json: typing.Any = None,
        params: typing.Mapping[str, typing.Any] | None = None,
        timeout: float | tuple[float, float | None] = 30,
    ) -> typing.Any:
        """
        Makes a request and returns the decoded JSON response. Doesn't start the server (see `ensure_running`).

        :raises ServerUnavailableError: If the server doesn't respond.
        :raises ServerError: If it responds with an error.
        """

        response = self._send(method, path, json=json, params=params, timeout=timeout)
        self._check_status(response)
        return response.json()

    @staticmethod
    def _error_detail(response: requests.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            return response.text[:500]
        if isinstance(data, dict):
            # `error` in ai-toolkit, `detail` in FastAPI, and `error` with `message` for the exceptions in Forge
            details = [str(data[key]) for key in ("error", "detail", "message") if data.get(key)]
            if details:
                return ": ".join(details)
        return str(data)[:500]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.config.url!r})"


__all__ = [
    "ServerConfig",
    "ServerError",
    "ServerUnavailableError",
    "LocalServer",
]
