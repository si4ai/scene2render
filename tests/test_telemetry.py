"""Tests for local scene2render CLI telemetry."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from scene2render import __version__, cli, telemetry

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
SCENE = str(FIX / "two_shot_dialogue.yaml")


class _OS:
    def __init__(self, **overrides):
        self.overrides = overrides

    def __getattr__(self, name):
        if name in self.overrides:
            return self.overrides[name]
        return getattr(os, name)


@pytest.fixture
def tel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    home.mkdir()
    state = tmp_path / "state"
    monkeypatch.delenv("AED_TELEMETRY_PATH", raising=False)
    monkeypatch.delenv("AED_AGENT", raising=False)
    monkeypatch.delenv("MILL_DESK", raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    monkeypatch.setenv("LOCALAPPDATA", str(state))
    return {
        "home": home,
        "state": state,
        "log": tmp_path / "custom" / "events.jsonl",
        "default": state / "aed" / "telemetry.jsonl",
        "tmp": tmp_path,
    }


def run_cli(*args: str) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "scene2render", *args],
        capture_output=True,
        timeout=60,
        env=env,
    )


def invoke(capsys, *args: str) -> tuple[int, str, str]:
    try:
        code = cli.main(list(args))
    except SystemExit as exc:
        code = 0 if exc.code is None else (exc.code if isinstance(exc.code, int) else 1)
    out, err = capsys.readouterr()
    return code, out, err


def events(path: Path) -> list[dict]:
    data = path.read_bytes()
    assert data.endswith(b"\n")
    assert b"\r" not in data
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def _raise(exc):
    def raiser(*args, **kwargs):
        raise exc
    return raiser


def test_default_emission_for_every_subcommand(tel, capsys, monkeypatch):
    assert not tel["state"].exists()
    out = tel["tmp"] / "out"
    assert cli.main(["ingest", SCENE, "--json"]) == 0
    first = capsys.readouterr().out
    assert cli.main(["gate", SCENE, "--json"]) == 0
    assert cli.main(["export", SCENE, "-o", str(out), "--json"]) == 0
    bundle = json.loads(capsys.readouterr().out.splitlines()[-1])["bundle"]
    monkeypatch.setenv("AED_TELEMETRY_PATH", "")
    assert cli.main(["verify", bundle, "--json"]) == 0
    assert cli.main(["remeasure", "--baseline", bundle, "--candidate", bundle, "--json"]) == 0

    got = events(tel["default"])
    assert [e["cmd"] for e in got] == [
        "scene2render ingest",
        "scene2render gate",
        "scene2render export",
        "scene2render verify",
        "scene2render remeasure",
    ]
    for e in got:
        assert set(e) == {
            "ts", "tool", "tool_version", "cmd", "exit_code", "duration_ms",
            "shown_bytes", "raw_bytes", "agent", "host",
        }
        assert e["ts"].endswith("Z")
        assert datetime.fromisoformat(e["ts"][:-1] + "+00:00").utcoffset().total_seconds() == 0
        assert e["tool"] == "scene2render"
        assert e["tool_version"] == __version__
        assert type(e["exit_code"]) is int and e["exit_code"] == 0
        assert type(e["duration_ms"]) is float and e["duration_ms"] >= 0
        assert e["duration_ms"] == round(e["duration_ms"], 2)
        assert type(e["shown_bytes"]) is int and e["shown_bytes"] > 0
        assert e["raw_bytes"] == e["shown_bytes"]
        assert e["agent"] == ""
        assert e["host"] == socket.gethostname()
    assert got[0]["shown_bytes"] == len(first.encode("utf-8"))

    text = tel["default"].read_text(encoding="utf-8")
    for value in (SCENE, str(tel["tmp"]), bundle, "two_shot_dialogue", "--json", "--baseline", "--candidate"):
        assert value not in text
    assert list(tel["home"].iterdir()) == []
    # CLI telemetry stays outside the exported bundle.
    assert not list(Path(bundle).rglob("telemetry.jsonl"))


def test_subprocess_default_schema_and_agent_precedence(tel, monkeypatch):
    cases = [
        ({}, ""),
        ({"MILL_DESK": "desk-a"}, "desk-a"),
        ({"MILL_DESK": "desk-a", "AED_AGENT": "reviewer"}, "reviewer"),
        ({"MILL_DESK": "desk-a", "AED_AGENT": ""}, "desk-a"),
    ]
    for extra, expected in cases:
        for key in ("AED_AGENT", "MILL_DESK"):
            monkeypatch.delenv(key, raising=False)
        for key, value in extra.items():
            monkeypatch.setenv(key, value)
        proc = run_cli("ingest", SCENE, "--json")
        assert proc.returncode == 0, proc.stderr
        event = events(tel["default"])[-1]
        assert event["tool"] == "scene2render"
        assert event["cmd"] == "scene2render ingest"
        assert event["exit_code"] == 0
        # Windows text streams translate newlines when writing to the pipe.
        stdout = proc.stdout.replace(b"\r\n", b"\n") if os.name == "nt" else proc.stdout
        assert event["shown_bytes"] == len(stdout)
        assert event["agent"] == expected
    assert len(events(tel["default"])) == len(cases)


def test_platform_defaults_and_home_fallback(tel, monkeypatch):
    for name, key, other in (
        ("nt", "LOCALAPPDATA", "XDG_STATE_HOME"),
        ("posix", "XDG_STATE_HOME", "LOCALAPPDATA"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(telemetry, "os", _OS(name=name))
            mp.setenv(key, str(tel["tmp"] / name))
            mp.setenv(other, str(tel["tmp"] / "unused"))
            assert telemetry.telemetry_path() == tel["tmp"] / name / "aed" / "telemetry.jsonl"
            mp.setenv(key, "")
            assert telemetry.telemetry_path() == tel["home"] / ".local" / "state" / "aed" / "telemetry.jsonl"

    key = "LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME"
    monkeypatch.delenv(key, raising=False)
    assert cli.main(["ingest", SCENE]) == 0
    assert len(events(tel["home"] / ".local" / "state" / "aed" / "telemetry.jsonl")) == 1


def test_error_exit_codes_are_recorded(tel):
    bad = str(FIX / "ots_cut_180_violation.yaml")
    cases = [
        (("gate", bad), 1, "scene2render gate"),
        (("ingest", str(tel["tmp"] / "missing-private-scene.yaml")), 2, "scene2render ingest"),
        (("gate", str(tel["tmp"] / "missing-private-scene.yaml"), "--json"), 2, "scene2render gate"),
        (("export", str(tel["tmp"] / "missing-private-scene.yaml"), "-o", str(tel["tmp"] / "out")), 2, "scene2render export"),
        (("verify", str(tel["tmp"] / "missing-private-bundle")), 1, "scene2render verify"),
        (("ingest",), 2, "scene2render ingest"),
        (("private-unknown-command",), 2, "scene2render"),
        (("--help",), 0, "scene2render"),
    ]
    for i, (args, expected, cmd) in enumerate(cases, start=1):
        proc = run_cli(*args)
        got = events(tel["default"])
        assert len(got) == i
        assert got[-1]["exit_code"] == proc.returncode
        assert got[-1]["cmd"] == cmd
        if args[0] == "verify":
            assert proc.returncode in (1, 2)
        else:
            assert proc.returncode == expected, proc.stderr
    text = tel["default"].read_text(encoding="utf-8")
    assert "private" not in text
    assert str(tel["tmp"]) not in text
    assert "ots_cut_180_violation" not in text


def test_exceptions_preserve_original_behavior(tel):
    for exc, expected in (
        (RuntimeError("failure"), 1),
        (SystemExit(4), 4),
        (KeyboardInterrupt(), 130),
    ):
        def fail(argv=None, exc=exc):
            raise exc

        with pytest.raises(type(exc)):
            telemetry.recorded(__version__)(fail)([])
        assert events(tel["default"])[-1]["exit_code"] == expected


@pytest.mark.parametrize("value", ["off", "0", "false", "none", " OFF ", " False ", "\tNONE\n"])
def test_opt_out_writes_nothing(tel, monkeypatch, value):
    monkeypatch.setenv("AED_TELEMETRY_PATH", value)
    assert telemetry.telemetry_path() is None
    assert cli.main(["ingest", SCENE]) == 0
    proc = run_cli("gate", SCENE)
    assert proc.returncode == 0, proc.stderr
    assert not tel["state"].exists()
    assert not tel["log"].parent.exists()
    assert list(tel["home"].iterdir()) == []


def test_custom_path_and_first_nonempty_entry(tel, monkeypatch):
    second = tel["tmp"] / "second" / "events.jsonl"
    monkeypatch.setenv("AED_TELEMETRY_PATH", str(tel["log"]))
    assert cli.main(["ingest", SCENE]) == 0
    monkeypatch.setenv("AED_TELEMETRY_PATH", os.pathsep + str(tel["log"]) + os.pathsep + str(second))
    assert run_cli("gate", SCENE).returncode == 0
    assert [e["cmd"] for e in events(tel["log"])] == ["scene2render ingest", "scene2render gate"]

    monkeypatch.setenv("AED_TELEMETRY_PATH", os.pathsep + "~/custom.jsonl" + os.pathsep + str(second))
    assert run_cli("gate", SCENE).returncode == 0
    assert len(events(tel["home"] / "custom.jsonl")) == 1
    assert not second.parent.exists()
    assert not tel["state"].exists()


def test_unwritable_destinations_fail_open(tel, capsys, monkeypatch):
    calls = [
        ("ingest", SCENE, "--json"),
        ("gate", SCENE),
        ("gate", str(FIX / "ots_cut_180_violation.yaml")),
        ("export", SCENE, "-o", str(tel["tmp"] / "out")),
        ("verify", str(tel["tmp"] / "missing")),
        ("ingest", str(tel["tmp"] / "missing.yaml")),
        ("ingest",),
        ("--help",),
    ]
    monkeypatch.setenv("AED_TELEMETRY_PATH", "off")
    baseline = [invoke(capsys, *args) for args in calls]
    blocker = tel["tmp"] / "blocker"
    blocker.write_text("file", encoding="utf-8")
    for destination in (blocker / "nested" / "events.jsonl", tel["tmp"]):
        monkeypatch.setenv("AED_TELEMETRY_PATH", str(destination))
        assert [invoke(capsys, *args) for args in calls] == baseline

    monkeypatch.setenv("AED_TELEMETRY_PATH", str(blocker / "nested" / "events.jsonl"))
    proc = run_cli("ingest", SCENE, "--json")
    assert proc.returncode == 0
    assert proc.stderr == b""
    assert json.loads(proc.stdout)["ok"] is True
    assert run_cli("ingest", str(tel["tmp"] / "missing.yaml")).returncode == 2


def test_write_and_collection_errors_fail_open(tel, capsys, monkeypatch):
    original_stdout = sys.stdout
    monkeypatch.setenv("AED_TELEMETRY_PATH", str(tel["log"]))
    baseline = invoke(capsys, "ingest", SCENE, "--json")
    for name, exc in (
        ("open", PermissionError("denied")),
        ("open", OSError("read-only filesystem")),
        ("write", OSError("disk full")),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(telemetry, "os", _OS(**{name: _raise(exc)}))
            assert invoke(capsys, "ingest", SCENE, "--json") == baseline
    with monkeypatch.context() as mp:
        mp.setattr(telemetry.socket, "gethostname", _raise(RuntimeError("unavailable")))
        assert invoke(capsys, "ingest", SCENE, "--json") == baseline
    assert sys.stdout is original_stdout


def test_help_does_not_mention_telemetry(tel):
    for args in (("--help",), ("ingest", "--help"), ("gate", "--help"), ("export", "--help"), ("verify", "--help")):
        proc = run_cli(*args)
        assert proc.returncode == 0
        text = (proc.stdout + proc.stderr).decode("utf-8").lower()
        for word in ("telemetry", "aed_telemetry_path", "aed_agent"):
            assert word not in text
