"""The installed package imports and reports a version."""

import scene2render


def test_version_is_set():
    assert scene2render.__version__


def test_cli_prints_version(capsys):
    import pytest

    from scene2render.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert scene2render.__version__ in capsys.readouterr().out
