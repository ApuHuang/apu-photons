"""RAW light 配做好的 bias／dark（PixInsight、Siril 從 RAW 建，含黑階）：master 要扣黑階。

light 從 RAW 讀進來時已扣黑階（imageio._load_raw），master 沒扣時 light 會被多扣一次
（IC434 Sony 512 ADU 實拍：59 張只對齊 1 張、整個失敗）。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apu_photons import calibration

SHAPE = (40, 60)
BLACK = np.full(SHAPE, 512.0, np.float32)
BLACK[1::2, 1::2] = 510.0  # 各色黑階可以不同


def _builder(tmp_path, sets, data):
    logs = []
    b = calibration.MasterBuilder(sets, tmp_path, [], logs.append)
    b._combined = lambda sid, extra=None, preprocess=None: (
        preprocess(data[sid]) if preprocess is not None else data[sid])
    return b, logs


def _set(kind, *names):
    return SimpleNamespace(kind=kind, frames=[SimpleNamespace(path=Path(n)) for n in names], is_master=len(names) == 1)


def test_fits_master_with_black_level_is_corrected(tmp_path):
    dark = BLACK + 3.0
    b, logs = _builder(tmp_path, {"d": _set("dark", "MasterDark.fits")}, {"d": dark})
    out = b.get("d", black=BLACK)
    assert np.allclose(out, 3.0)
    assert any("黑階" in str(m) or "black" in str(m) for m in logs)
    assert b.get("d") is dark  # 沒有黑階資訊（light 不是 RAW）時照舊


def test_master_without_black_level_unchanged(tmp_path):
    dark = np.full(SHAPE, 3.0, np.float32)  # Photons／已扣黑階的 master
    b, logs = _builder(tmp_path, {"d": _set("dark", "MasterDark.fits")}, {"d": dark})
    assert b.get("d", black=BLACK) is dark and not logs


def test_raw_calibration_frames_unchanged(tmp_path):
    """bias／dark 本身是 RAW：讀進來已扣過黑階，就算數值偏高（熱）也不動。"""
    dark = BLACK + 3.0
    b, logs = _builder(tmp_path, {"d": _set("dark", "a.CR2", "b.CR2")}, {"d": dark})
    assert b.get("d", black=BLACK) is dark and not logs


def test_raw_flat_subtracts_black_free_bias(tmp_path):
    """RAW flat（已扣黑階）扣做好的 master bias（含黑階）：bias 要先扣黑階，flat 才不會被多扣。"""
    flat = np.full(SHAPE, 20000.0, np.float32)
    sets = {"f": _set("flat", "f1.CR2", "f2.CR2"), "b": _set("bias", "MasterBias.fits")}
    b, _ = _builder(tmp_path, sets, {"f": flat, "b": BLACK + 1.0})
    assert np.allclose(b.get("f", "b", black=BLACK), 19999.0)


def test_fits_flat_keeps_matching_bias(tmp_path):
    """flat 與 bias 都是含黑階的 FITS：兩者一起扣，黑階本來就抵消，不改 bias。"""
    flat = BLACK + 20000.0
    sets = {"f": _set("flat", "f1.fits", "f2.fits"), "b": _set("bias", "MasterBias.fits")}
    b, _ = _builder(tmp_path, sets, {"f": flat, "b": BLACK + 1.0})
    assert np.allclose(b.get("f", "b", black=BLACK), 19999.0)


def test_masters_passes_black(tmp_path):
    dark = BLACK + 3.0
    b, _ = _builder(tmp_path, {"d": _set("dark", "MasterDark.fits")}, {"d": dark})
    m = b.masters({"dark": "d", "bias": None, "flat": None}, "RGGB", SHAPE, black=BLACK)
    assert np.allclose(m.dark, 3.0)
