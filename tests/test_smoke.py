import pytest

import tensorcrucible
from tensorcrucible.cli import main


def test_package_imports_with_version():
    assert isinstance(tensorcrucible.__version__, str)
    assert tensorcrucible.__version__


def test_cli_runs_without_arguments():
    assert main([]) == 0


def test_cli_version_exits_cleanly():
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
