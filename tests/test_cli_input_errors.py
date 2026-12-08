"""Unreadable CLI input paths exit with a usage error instead of a traceback."""

import sys

import pytest

from scientisttwo import cli


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["run", "{missing}"], "No such file or directory"),
        (["run", "{directory}"], "Is a directory"),
        (["batch-inspect", "{missing}"], "No such file or directory"),
    ],
)
def test_unreadable_input_reports_error_and_exits_2(tmp_path, monkeypatch, capsys, args, reason):
    paths = {"missing": tmp_path / "missing.json", "directory": tmp_path}
    argv = [arg.format(**paths) for arg in args]
    monkeypatch.setattr(sys, "argv", ["scientisttwo", *argv, "--runs-dir", str(tmp_path / "runs")]
                        if argv[0] == "run" else ["scientisttwo", *argv])

    with pytest.raises(SystemExit) as raised:
        cli.main()

    assert raised.value.code == 2
    stderr = capsys.readouterr().err
    assert stderr.startswith("Error: cannot read ")
    assert reason in stderr
    assert "Traceback" not in stderr
    assert not (tmp_path / "runs").exists()
