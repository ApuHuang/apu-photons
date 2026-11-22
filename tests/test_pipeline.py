import json

import numpy as np
import pytest
from astropy.io import fits

from apu_photons.combine import HIGH, clip_combine
from apu_photons.engine import Settings, run
from apu_photons.imageio import bayer_pattern, list_images
from apu_photons.ingest import night_of
from apu_photons.register import register
from apu_photons.stars import detect

from . import synth

SHIFTS = [(0, 0, 0), (3.4, -2.7, 0.3), (-5.2, 4.1, -0.4), (7.7, 1.3, 0.2), (-2.1, -6.6, 0.1),
          (1.5, 5.5, -0.2), (-6.3, -1.8, 0.5), (4.9, 3.3, -0.3)]


def _make(tmp_path, bayer=None, trail_index=3, with_cal=True, shifts=SHIFTS):
    """回傳（light 資料夾, 要交給 run() 的輸入：light 與校正檔資料夾）。類型由資料夾名稱判斷。"""
    hot = synth.hot_pixels()
    vig = synth.vignette_map()
    light = tmp_path / "light"
    extra = {"BAYERPAT": bayer} if bayer else {}
    for i, (tx, ty, rot) in enumerate(shifts):
        img = synth.render(tx, ty, rot, seed=100 + i, vignette=vig, hot=hot, trail=(i == trail_index), bayer=bayer)
        synth.write(light / f"L_{i:03d}.fits", img, EXPTIME=300.0,
                    DATE_OBS=f"2026-09-20T14:{i:02d}:00", XPIXSZ=3.76, FOCALLEN=400.0, **extra)
    inputs = [light]
    if with_cal:
        rng = np.random.default_rng(3)
        for i in range(5):
            d = rng.normal(synth.PEDESTAL, synth.READ_NOISE, (synth.H, synth.W)).astype(np.float32)
            d[hot] += 20000
            synth.write(tmp_path / "dark" / f"D_{i}.fits", d, EXPTIME=300.0, **extra)
            f = rng.poisson(20000 * vig).astype(np.float32)
            synth.write(tmp_path / "flat" / f"F_{i}.fits", f, EXPTIME=1.0, **extra)
        inputs += [tmp_path / "dark", tmp_path / "flat"]
    return light, inputs


@pytest.mark.parametrize("bayer", [None, "RGGB"])
def test_fwhm_matches_truth(bayer):
    # CFA 在 super-pixel 上量，會稍微偏大
    tol = 0.1 if bayer is None else 0.15
    for fwhm in (2.5, 4.0, 6.0):
        got = detect(synth.render(0.3, 0.6, 0, seed=5, fwhm=fwhm, bayer=bayer), bayer).fwhm
        assert abs(got - fwhm) < tol * fwhm, (fwhm, got)


def test_register_recovers_transform():
    a = synth.render(0, 0, 0, seed=1)
    b = synth.render(4.3, -2.2, 1.0, seed=2)
    sa, sb = detect(a, None), detect(b, None)
    m, rms, *_ = register(np.column_stack([sb.x, sb.y]), np.column_stack([sa.x, sa.y]))
    # b → a：套回去後 b 的星應落在 a 的位置
    assert np.isclose(np.degrees(np.arctan2(m[1, 0], m[0, 0])), -1.0, atol=0.02)
    assert rms < 0.3
    assert abs(np.hypot(m[0, 0], m[1, 0]) - 1.0) < 1e-3


def test_register_meridian_flip():
    a = synth.render(0, 0, 0, seed=1)
    b = synth.render(1.0, 2.0, 180.0, seed=2)
    sa, sb = detect(a, None), detect(b, None)
    m, rms, *_ = register(np.column_stack([sb.x, sb.y]), np.column_stack([sa.x, sa.y]))
    assert abs(abs(np.degrees(np.arctan2(m[1, 0], m[0, 0]))) - 180.0) < 0.1
    assert rms < 0.3


def test_clip_combine_rejects_outlier():
    rng = np.random.default_rng(0)
    stack = rng.normal(100, 5, (10, 4, 4)).astype(np.float32)
    stack[3, 1, 1] = 5000
    out, codes = clip_combine(stack)
    assert codes[3, 1, 1] == HIGH
    assert abs(out[1, 1] - 100) < 10


def test_bayer_offset_and_night():
    h = fits.Header({"BAYERPAT": "RGGB", "XBAYROFF": 1})
    assert bayer_pattern(h) == "GRBG"
    # 台灣經度 120.4：UTC 14:00 = 地方時約 22:02，屬於當天晚上
    assert night_of("2026-09-20T14:00:00", 120.4) == "2026-09-20"
    assert night_of("2026-09-20T20:00:00", 120.4) == "2026-09-20"  # 地方時凌晨 4 點


def test_night_without_longitude_uses_computer_timezone(monkeypatch):
    from datetime import timedelta

    from apu_photons import ingest
    monkeypatch.setattr(ingest, "_local_offset", lambda t: timedelta(hours=8))  # 台灣
    # 地方時晚上 7 點的 flat 與 10 點的 light 屬於同一晚（以前 UTC 中午切，flat 會算到前一晚）
    assert night_of("2026-09-20T11:00:00", None) == "2026-09-20"
    assert night_of("2026-09-20T14:00:00", None) == "2026-09-20"
    assert night_of("2026-09-20T03:00:00", None) == "2026-09-19"  # 地方時上午 11 點：還算前一晚
    # 有經度時仍以經度為準
    assert night_of("2026-09-20T11:00:00", 0.0) == "2026-09-19"


@pytest.mark.parametrize("bayer", [None, "RGGB"])
def test_full_stack(tmp_path, bayer):
    light, inputs = _make(tmp_path, bayer=bayer)
    out_dir = tmp_path / "out"
    # 固定參考 frame：合成星場每張 FWHM 幾乎一樣，自動選可能選到有軌跡的那張，
    # 參考 frame 不內插、軌跡較細，剔除比例就不到其他張的 2 倍
    res = run(inputs, out_dir, Settings(crop_common=False, reference="L_000.fits"), echo=None)
    out = res.output
    assert out == out_dir / "light.fits"  # 沒有 OBJECT：用 light 的資料夾名稱
    data = fits.getdata(out)
    assert data.shape == ((3, synth.H, synth.W) if bayer else (synth.H, synth.W))
    assert res.qc["frames_integrated"] == len(SHIFTS)

    lum = data.mean(axis=0) if bayer else data
    ref = res.project.align_groups[0].reference
    assert ref.name == "L_000.fits"
    # dark 與 flat 依條件自動配對（類型由資料夾名稱判斷）
    entry = next(iter(res.project.calib_groups.values()))
    assert entry["dark"] and entry["flat"]
    # 衛星軌跡被剔除：沿著軌跡取樣，不應比附近背景亮很多
    inner = lum[40:-40, 40:-40]
    bg, noise = np.median(inner), 1.4826 * np.median(np.abs(inner - np.median(inner)))
    # 那張有軌跡的 frame 剔除像素比例應該最高
    trail = res.project.frames[3]
    others = [f.rejected_pixel_fraction for f in res.project.frames if f is not trail]
    # 0.3 起內插限幅：軌跡兩側的負向過衝不再被當成低端離群值剔除，軌跡那張的剔除比例略降（彩色 4.8% → 4.65%）；
    # 0.5 Bayer 改 Hamilton–Adams、綠夾在相鄰範圍：兩側過衝更少，彩色 4.5% → 4.1%（比例 1.92 → 1.62），軌跡本身照樣剔掉
    assert trail.rejected_pixel_fraction > 1.5 * max(others)
    # 成品沿著軌跡看不到殘留（7×7 最大值的中位數跟背景的最大值差不多：三種解馬賽克都約 +2.2σ）
    vals = [lum[py - 3:py + 4, px - 3:px + 4].max() for px, py in
            ((int(10 + s * (synth.W - 20)), int(30 + s * (synth.H - 60))) for s in np.linspace(0.1, 0.9, 400))]
    bg0 = np.median(lum[40:-40, 40:-40])
    noise0 = 1.4826 * np.median(np.abs(lum[40:-40, 40:-40] - bg0))
    assert (np.median(vals) - bg0) / noise0 < 3.0
    # 熱像素與暗角已修正：背景平坦（邊角與中央差不到幾個雜訊）
    corner = np.median(lum[20:50, 20:60])
    center = np.median(lum[110:150, 140:180])
    assert abs(corner - center) < 0.05 * center
    # 沒有殘留的熱像素：不能有「亮度幾乎全集中在單一像素」的尖點（星點至少會分到周圍）
    from scipy.ndimage import uniform_filter
    pos = np.clip(inner - bg, 0, None)
    conc = pos / np.maximum(uniform_filter(pos, 3) * 9, 1e-6)
    assert ((pos > 30 * noise) & (conc > 0.6)).sum() == 0

    recipe = json.loads(res.recipe.read_text(encoding="utf-8"))
    assert recipe["schema"] == "apuphotons-recipe/2"
    assert recipe["align_groups"][0]["reference_frame"] == ref.name
    assert recipe["outputs"][0]["file"] == "light.fits"
    assert list((out_dir / ".photons_cache" / "groups").glob("*/rejection"))
    cov = fits.getdata(out_dir / "light_coverage.fits")
    assert cov.shape == data.shape[-2:] and cov.max() == len(SHIFTS)


def test_pick_sidecar_gate(tmp_path):
    from apu_photons.imageio import file_sha256

    light, inputs = _make(tmp_path, with_cal=False)
    files = list_images(light)
    doc = {"schema": "apupick/1", "pick_version": "0.5.0", "frames": [
        {"file": p.name, "sha256": file_sha256(p), "score": 90.0, "fwhm_px": 3.0,
         "verdict": "reject" if i == 5 else "keep"} for i, p in enumerate(files)]}
    (light / "apupick.json").write_text(json.dumps(doc), encoding="utf-8")
    res = run(inputs, tmp_path / "m", Settings(), echo=None)
    assert res.qc["rejected_by_reason"].get("pick") == 1
    assert res.qc["frames_integrated"] == len(SHIFTS) - 1
    assert any("沒有 flat" in w for w in res.warnings)


def test_preview_and_downsample(tmp_path):
    light, inputs = _make(tmp_path, with_cal=False)
    res = run(inputs, tmp_path / "p", Settings(preview=4, downsample=0.5, crop_common=False), echo=None)
    assert res.qc["frames_integrated"] == 4
    assert fits.getdata(res.output).shape == (synth.H // 2, synth.W // 2)


def _read_like_processing(path):
    """後製端的讀法：ROWORDER 不是 TOP-DOWN 就上下翻轉成由上往下。"""
    with fits.open(path) as hdul:
        data, hdr = hdul[0].data.astype(np.float32), hdul[0].header
    data = data if data.ndim == 2 else data.mean(axis=0)
    return data if str(hdr.get("ROWORDER", "")).upper() == "TOP-DOWN" else data[::-1]


def _make_sloped(folder, order=None, n=5, odd=None):
    """背景由第 0 列往下越來越亮，翻反了一看就知道。"""
    ramp = np.linspace(0, 3000, synth.H, dtype=np.float32)[:, None]
    for i, (tx, ty, rot) in enumerate(SHIFTS[:n]):
        img = synth.render(tx, ty, rot, seed=200 + i) + ramp
        extra = {"ROWORDER": order} if order else {}
        if odd is not None and i == odd:
            extra = {"ROWORDER": "TOP-DOWN" if order != "TOP-DOWN" else "BOTTOM-UP"}
        synth.write(folder / f"L_{i:03d}.fits", img, EXPTIME=60.0, DATE_OBS=f"2026-09-20T14:{i:02d}:00", **extra)
    return folder


@pytest.mark.parametrize("order", [None, "TOP-DOWN", "BOTTOM-UP"])
def test_output_roworder_follows_lights(tmp_path, order):
    light = _make_sloped(tmp_path / "light", order)
    res = run([light], tmp_path / "m", Settings(crop_common=False, reference="L_000.fits"), echo=None)
    assert fits.getheader(res.output)["ROWORDER"] == (order or "BOTTOM-UP")
    # 用後製端的讀法打開，方向要跟原始 light 一樣
    master, ref = _read_like_processing(res.output), _read_like_processing(light / "L_000.fits")
    prof_m, prof_r = master.mean(axis=1), ref.mean(axis=1)
    assert np.corrcoef(prof_m, prof_r)[0, 1] > 0.9


def test_roworder_mismatch_rejected(tmp_path):
    light = _make_sloped(tmp_path / "light", None, n=5, odd=2)
    res = run([light], tmp_path / "m", Settings(crop_common=False), echo=None)
    assert res.qc["frames_integrated"] == 4
    assert any("ROWORDER" in str(w) for w in res.warnings)


def test_preview_shows_top_down(tmp_path):
    from apu_photons.preview import load_preview

    data = np.zeros((40, 30), np.float32)
    data[:10] = 1000.0  # 陣列的前 10 列
    data += np.random.default_rng(0).normal(100, 5, data.shape).astype(np.float32)
    for order, bright_top in (("TOP-DOWN", True), ("BOTTOM-UP", False)):
        path = tmp_path / f"{order}.fits"
        fits.PrimaryHDU(data, header=fits.Header({"ROWORDER": order})).writeto(path)
        img = np.asarray(load_preview(path), np.float32)
        assert (img[:10].mean() > img[-10:].mean()) == bright_top


def test_raw_is_marked_top_down(tmp_path, monkeypatch):
    """rawpy 的第 0 列是畫面最上面：讀進來就標 TOP-DOWN，輸出才會標對方向。"""
    import sys
    import types

    from apu_photons.imageio import load_image, row_order

    class FakeRaw:
        raw_image_visible = np.full((4, 6), 1000, np.uint16)
        black_level_per_channel = [64, 64, 64, 64]
        raw_colors_visible = np.zeros((4, 6), int)
        raw_pattern = np.array([[0, 1], [3, 2]])
        color_desc = b"RGBG"
        white_level = 16383
        other = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=lambda _p: FakeRaw()))
    path = tmp_path / "x.arw"
    path.write_bytes(b"")
    data, hdr = load_image(path)
    assert data.shape == (4, 6) and hdr["BAYERPAT"] == "RGGB"
    assert row_order(hdr) == "TOP-DOWN"


def test_headless_defaults_without_calibration(tmp_path):
    """一鍵路線的用法：不開視窗、預設設定、沒有任何校正檔，從資料夾疊到成品；引擎不載入 tkinter。"""
    import subprocess
    import sys

    light, _inputs = _make(tmp_path, with_cal=False)
    out = tmp_path / "out"
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from apu_photons.engine import Settings, run\n"
        f"res = run([Path({str(light)!r})], Path({str(out)!r}), Settings(), echo=None)\n"
        "assert res.output.is_file(), res.output\n"
        "assert 'tkinter' not in sys.modules\n"
        "print(res.qc['frames_integrated'])\n"
    )
    script = tmp_path / "headless.py"  # 寫成檔案：用 stdin 餵的話多行程 spawn 找不到主程式
    script.write_text("if __name__ == '__main__':\n" + "".join("    " + line + "\n" for line in code.splitlines()))
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == str(len(SHIFTS))


def test_dual_band_saves_ha_and_oiii(tmp_path):
    """彩色相機＋雙窄帶濾鏡：另存 Ha（紅）與 OIII（(2G+B)/3）兩個單色 master，與彩色 master 像素對齊；可以關掉。"""
    from apu_photons.engine import is_dual_band
    assert is_dual_band("LP", "Seestar S50") and not is_dual_band("LP", "ZWO ASI2600MC Pro")
    assert is_dual_band("L-eXtreme") and is_dual_band("ALP-T 5nm") and is_dual_band("Duo-Band")
    assert not is_dual_band("IRCUT", "Seestar S50") and not is_dual_band("L-Pro") and not is_dual_band("Ha")

    light, inputs = _make(tmp_path, bayer="RGGB", with_cal=False)
    for p in sorted(light.iterdir()):
        with fits.open(p, mode="update") as h:
            h[0].header["FILTER"] = "L-eXtreme"
    res = run(inputs, tmp_path / "on", Settings(crop_common=False, target="m"), echo=None)
    o = res.outputs[0]
    assert set(o.channels) == {"Ha", "OIII"}
    rgb = fits.getdata(o.output).astype(np.float64)
    ha, oiii = fits.getdata(o.channels["Ha"]), fits.getdata(o.channels["OIII"])
    assert ha.shape == oiii.shape == rgb.shape[1:]
    np.testing.assert_allclose(ha, rgb[0], rtol=1e-6)
    np.testing.assert_allclose(oiii, (2 * rgb[1] + rgb[2]) / 3, rtol=1e-5)
    assert fits.getheader(o.channels["OIII"])["FILTER"] == "OIII"
    recipe = json.loads(res.recipe.read_text(encoding="utf-8"))
    assert recipe["outputs"][0]["channels"] == {"Ha": "m_L-eXtreme_Ha.fits", "OIII": "m_L-eXtreme_OIII.fits"}
    off = run(inputs, tmp_path / "off", Settings(crop_common=False, target="m", dual_band=False), echo=None)
    assert not off.outputs[0].channels and not list((tmp_path / "off").glob("*_Ha.fits"))
