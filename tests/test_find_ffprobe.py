import os

from blackboard import probe


def test_ffprobe_on_the_path_is_used(monkeypatch):
    monkeypatch.setattr(probe.shutil, "which", lambda name: "/somewhere/ffprobe")
    assert probe.find_ffprobe() == "/somewhere/ffprobe"


def test_homebrew_folders_are_tried_when_it_is_not_on_the_path(monkeypatch):
    monkeypatch.setattr(probe.shutil, "which", lambda name: None)
    wanted = os.path.join("/opt/homebrew/bin", "ffprobe")
    monkeypatch.setattr(probe.os.path, "isfile", lambda path: path == wanted)
    monkeypatch.setattr(probe.os, "access", lambda path, mode: True)
    assert probe.find_ffprobe() == wanted


def test_plain_name_is_returned_when_it_is_nowhere(monkeypatch):
    monkeypatch.setattr(probe.shutil, "which", lambda name: None)
    monkeypatch.setattr(probe.os.path, "isfile", lambda path: False)
    assert probe.find_ffprobe() == "ffprobe"


def test_a_missing_ffprobe_still_gives_the_probe_error(monkeypatch):
    monkeypatch.setattr(probe, "find_ffprobe", lambda: "ffprobe-that-does-not-exist")
    try:
        probe.run_ffprobe("any.mp4")
    except probe.ProbeError as error:
        assert "ffprobe was not found" in str(error)
    else:
        raise AssertionError("expected a ProbeError")