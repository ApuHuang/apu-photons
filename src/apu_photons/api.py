"""給其他程式（APU Astro Studio）呼叫用的公開介面。

這裡列出的名稱、參數、行為，還有回傳物件的欄位，都是約定好的：要改就升 minor 版號、寫進更新說明。
其他模組是內部實作，可以自由改。這個模組不能引用 tkinter。
"""

from __future__ import annotations

from . import i18n
from .backend import default_workers
from .backend import select as select_backend
from .cache import cache_size, clear_cache, default_cache, format_size
from .engine import STAGES, Cancelled, Result, Settings, run
from .i18n import tr
from .imageio import IMAGE_SUFFIXES, TOP_DOWN, row_order
from .ingest import SUB_KINDS, expand_inputs, filter_names, ingest, unused_text
from .model import KINDS, UNKNOWN, Project
from .preview import apply_stretch, stretch_params
from .recipe import RecipeError, load_recipe
from .settings import load_settings, save_settings

__all__ = [
    "IMAGE_SUFFIXES", "KINDS", "STAGES", "SUB_KINDS", "TOP_DOWN", "UNKNOWN",
    "Cancelled", "Project", "RecipeError", "Result", "Settings",
    "apply_stretch", "cache_size", "clear_cache", "default_cache", "default_workers", "expand_inputs",
    "filter_names", "format_size", "i18n", "ingest", "load_recipe", "load_settings", "row_order", "run",
    "save_settings", "select_backend", "stretch_params", "tr", "unused_text",
]
