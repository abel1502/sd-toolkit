import os
import sys
import subprocess


# Heavy dependencies only needed by a few functions or lazily loaded modules (see `sd_toolkit.__getattr__`), to keep
# `import sd_toolkit` fast
DEFERRED_MODULES = [
    "pandas",
    "av",
    "anyquests",
    "requests",
    "numpy",
    "ipywidgets",
    "sd_toolkit.widgets",
    "sd_toolkit.autotag",
    "sd_toolkit.features",
    "sd_toolkit.embeddings",
    "sd_toolkit.similarity",
    "sd_toolkit.tag_database",
]


def test_heavy_modules_not_imported_eagerly() -> None:
    result = subprocess.run(
        [sys.executable, "-c", f"import sys, sd_toolkit; print([m for m in {DEFERRED_MODULES!r} if m in sys.modules])"],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ | {"SD_TOOLKIT_SILENCE": "1"},
    )
    assert result.stdout.strip() == "[]"
