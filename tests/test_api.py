"""對外介面（api.py）：名稱都在、不需要 tkinter；設定檔的寫入不會留下半份。"""

import json
import subprocess
import sys

import pytest

from apu_photons import api, settings


def test_all_names_exist():
    assert len(api.__all__) == len(set(api.__all__))
    for name in api.__all__:
        assert hasattr(api, name), name


def test_import_without_tkinter():
    code = 'import sys; sys.modules["tkinter"] = None; import apu_photons.api'
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr


def test_interrupted_save_keeps_old_settings(tmp_path, monkeypatch):
    """寫到一半失敗（當機、磁碟滿）：原本的設定檔要完整留著。"""
    path = tmp_path / "settings.json"
    monkeypatch.setenv("APU_PHOTONS_SETTINGS", str(path))
    settings.save_settings(language="zh", params={"low": 3.0})
    before = path.read_bytes()

    def broken(*_a, **_k):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(settings.os, "replace", broken)
        settings.save_settings(language="en")
    assert path.read_bytes() == before
    settings.save_settings(language="en")
    assert json.loads(path.read_text(encoding="utf-8")) == {"language": "en", "params": {"low": 3.0}}
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


@pytest.mark.parametrize("text", ["", "{\"params\": {\"lo", "[]"])
def test_damaged_settings_fall_back_to_defaults(tmp_path, monkeypatch, text):
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("APU_PHOTONS_SETTINGS", str(path))
    assert settings.load_settings() == {}
