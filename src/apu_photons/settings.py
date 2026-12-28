"""使用者設定（語言、面板收合、上次的參數），存在系統的應用程式設定資料夾，做法與 APU Pick 相同。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

APP_NAME = "APU Photons"


def config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / APP_NAME


def settings_path() -> Path:
    override = os.environ.get("APU_PHOTONS_SETTINGS")  # 測試用
    return Path(override) if override else config_dir() / "settings.json"


def load_settings() -> dict:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(**values: object) -> None:
    """合併寫入；存不進去就算了，只是下次要重選。
    先寫暫存檔再換名：寫到一半當機或斷電，原本的設定檔還是完整的。"""
    data = load_settings()
    data.update(values)
    path = settings_path()
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False, indent=2))
            f.flush()
            os.fsync(f.fileno())  # 換名之前內容要真的在磁碟上，不然斷電後可能是空檔
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
