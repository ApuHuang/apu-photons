"""視窗流程測試：不點滑鼠，直接呼叫方法。

Tk 在同一個行程只建一次（APU Pick 踩過：反覆建立、關閉 Tk 在 Windows 偶爾失敗、Mac 雲端機會卡死）。
"""

import gc
import time
import tkinter as tk
from pathlib import Path

import pytest

from apu_photons import gui
from apu_photons.i18n import _EN, _ZH, set_language
from apu_photons.model import ACCEPTED

from .test_pipeline import _make


@pytest.fixture(scope="session")
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("沒有顯示環境")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def app(tk_root, tmp_path, monkeypatch):
    monkeypatch.setenv("APU_PHOTONS_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: None)
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: True)
    set_language("zh")
    a = gui.PhotonsView(tk_root, tk_root)
    a.pack(fill="both", expand=True)
    yield a
    a.close()
    a.destroy()
    gc.collect()
    set_language("zh")


def _wait(app, timeout=120):
    end = time.time() + timeout
    while app.is_busy() and time.time() < end:
        time.sleep(0.05)
    app.drain()
    assert not app.is_busy()


def test_catalogs_match():
    assert set(_ZH) == set(_EN)


def test_output_rules(app):
    app.scale_var.set("2")
    assert app.drizzle_var.get() and app.settings().drizzle == 2
    app.scale_var.set("0.5")
    s = app.settings()
    assert not app.drizzle_var.get() and s.drizzle == 0 and s.downsample == 0.5
    app.scale_var.set("1")
    app.drizzle_var.set(True)
    assert app.settings().drizzle == 1
    app.gpu_var.set(False)
    app.memory_var.set(4)
    s = app.settings(trial=True)
    assert s.gpu == "cpu" and s.memory_mb == 4096 and s.preview == app.preview_n_var.get()


def _file_rows(app):
    return [app.tree.item(i, "values") for i in app._all_items(app.tree) if i.startswith("f:")]


def test_stack_flow_and_language(app, tmp_path):
    light, inputs = _make(tmp_path)
    app.add_files(inputs)                              # light 與校正檔一起加入
    assert Path(app.output_dir_var.get()).name == "APU Photons"
    app.wait_plan()
    assert len(app.plan.lights) == 8 and len(app.plan.calibration_sets) == 2
    entry = next(iter(app.plan.calib_groups.values()))
    assert entry["dark"] and entry["flat"]             # 依資料夾名稱判斷類型、自動配對
    assert len(_file_rows(app)) == 8 + 10             # 依組顯示：light 與校正檔
    assert len(app.cal_tree.get_children()) == 1
    app.list_mode_var.set("all")
    assert len(app.tree.get_children()) == 18          # 全部列表：沒有分組節點
    app.output_dir_var.set(str(tmp_path / "out"))
    app.workers_var.set(2)
    app._start(trial=False)
    assert app.is_busy()
    _wait(app)
    assert app.result is not None, app.log_lines[-3:]
    assert app.result.qc["frames_integrated"] == 8
    assert all(f.status == ACCEPTED for f in app.result.project.lights)
    assert app.image_canvas.path == app.result.output and app.image_canvas.data is not None
    assert app.metrics["integrated"].value.cget("text") == "8"
    rows = _file_rows(app)
    assert any(r[-1] == "參考 frame" for r in rows)
    # 換語言：重建介面，結果保留
    app.lang_var.set("en")
    app._language_clicked()
    assert any(r[-1] == "Reference frame" for r in _file_rows(app))
    assert app.metrics["integrated"].value.cget("text") == "8"
    assert app.stack_btn.cget("text") == "Stack"
    assert app.image_canvas.path == app.result.output
    # 快取：疊完顯示大小，清除後成品還在
    cache = tmp_path / "out" / ".photons_cache"
    assert app._cache_bytes > 0 and "disabled" not in app.cache_btn.state()
    app._clear_cache()
    assert app._cache_bytes == 0 and not cache.exists() and "disabled" in app.cache_btn.state()
    assert app.result.output.is_file()


def test_language_keeps_open_groups_and_selection(app, tmp_path):
    light, inputs = _make(tmp_path)
    app.add_files(inputs)
    app.wait_plan()
    groups = [i for i in app._all_items(app.tree) if not i.startswith("f:")]
    closed, opened = groups[1], next(i for i in groups if i.startswith("s:"))  # 收合預設展開的、展開預設收合的
    app.tree.item(closed, open=False)
    app.tree.item(opened, open=True)
    picked = [i for i in app._all_items(app.tree) if i.startswith("f:")][:2]
    app.tree.selection_set(picked)
    app.lang_var.set("en")
    app._language_clicked()
    assert not app.tree.item(closed, "open") and app.tree.item(opened, "open")
    assert set(app.tree.selection()) == set(picked)


def test_tk_dialog_buttons_follow_language(tk_root):
    gui.set_tk_locale(tk_root)
    assert tk_root.tk.eval('namespace eval ::tk {::msgcat::mc "&Yes"}') == "是(&Y)"
    set_language("en")
    try:
        gui.set_tk_locale(tk_root)
        assert tk_root.tk.eval('namespace eval ::tk {::msgcat::mc "&Yes"}') == "&Yes"
    finally:
        set_language("zh")
        gui.set_tk_locale(tk_root)


def test_mac_tree_wheel_follows_delta(monkeypatch):
    calls = []
    monkeypatch.setattr(gui, "IS_MAC", True)
    event = type("E", (), {"delta": 4})()
    assert gui._wheel(lambda n, what: calls.append(n), event) == "break"
    assert calls == [-4]


def test_trial_and_cancel(app, tmp_path):
    light, _inputs = _make(tmp_path, with_cal=False)
    app.add_light_folder(light)
    app.wait_plan()
    app.output_dir_var.set(str(tmp_path / "t"))
    app.preview_n_var.set(5)
    app.workers_var.set(1)
    app._start(trial=True)
    _wait(app)
    assert app.result.output == tmp_path / "t" / "trial" / "light.fits"
    assert app.result.qc["frames_integrated"] == 5
    # 停止：在第一個檢查點就結束
    app._start(trial=False)
    app._stack_or_stop()
    _wait(app)
    assert app.result is None
    assert app.status_var.get() in ("已停止", "Stopped")


def test_gpu_switch_shows_off_without_gpu(app):
    app.gpu_var.set(True)
    app._gpu_checked, app.gpu_name = True, None
    app._update_gpu_view()
    sw = app.gpu_toggle.switch
    assert not sw.enabled and sw.forced_off
    assert app.gpu_var.get()  # 設定保留，換到有 GPU 的電腦照樣會用
    # 2× 強制 drizzle：停用但真的是開著，照實畫成開
    app.scale_var.set("2")
    assert not app.drizzle_toggle.switch.enabled and not app.drizzle_toggle.switch.forced_off


def test_panel_scroll_follows_delta(app, monkeypatch):
    calls = []
    monkeypatch.setattr(app.panel_canvas, "yview", lambda *a: (0.2, 0.6) if not a else None)
    monkeypatch.setattr(app.panel_canvas, "yview_scroll", lambda n, what: calls.append(n))
    event = type("E", (), {"widget": app.panel_canvas})()
    monkeypatch.setattr(gui, "IS_MAC", True)
    for delta in (1, -1, 6):
        event.delta = delta
        app._scroll_panel(event)
    monkeypatch.setattr(gui, "IS_MAC", False)
    for delta in (120, -240):
        event.delta = delta
        app._scroll_panel(event)
    assert calls == [-1, 1, -6, -3, 6]


def test_view_is_embeddable(tk_root, tmp_path, monkeypatch):
    """整合版的用法：兩個畫面放在同一個視窗，事件各管各的；關掉一個不會動到另一個。"""
    monkeypatch.setenv("APU_PHOTONS_SETTINGS", str(tmp_path / "settings.json"))
    other = tk.Frame(tk_root)
    other.pack()
    marker = tk.Label(other, text="別的分頁")
    marker.pack()
    a = gui.PhotonsView(tk_root, tk_root)
    b = gui.PhotonsView(tk_root, tk_root, show_language=False)
    try:
        # 事件綁在各自的 tag，不是整個程式共用的 bind_all
        for seq in ("<Button-1>", "<Escape>", "<MouseWheel>"):
            assert not tk_root.bind_all(seq)
        assert a._tag != b._tag and a._tag in a.stack_btn.bindtags() and a._tag not in b.stack_btn.bindtags()
        assert a._tag not in marker.bindtags()
        # 說明氣泡：b 的 Esc 不會關掉 a 的
        a.show_popover(a.stack_btn, "a")
        b.show_popover(b.stack_btn, "b")
        b.close_popover()
        assert a.popover is not None
        # 外面接管語言切換
        asked = []
        c = gui.PhotonsView(tk_root, tk_root, on_language=asked.append)
        c.lang_var.set("en")
        c._language_clicked()
        assert asked == ["en"] and gui.get_language() == "zh"
        c.close()
        c.destroy()
        # 重建與關閉只動自己
        a.rebuild()
        a.close()
        a.destroy()
        assert marker.winfo_exists() and b.winfo_exists() and b.stack_btn.winfo_exists()
    finally:
        for v in (a, b):
            if v.winfo_exists():
                v.close()
                v.destroy()
        other.destroy()
        gc.collect()


def test_add_light_folder_entry(app, tmp_path):
    light, _inputs = _make(tmp_path, with_cal=False)
    app.add_light_folder(str(light))   # 字串路徑也可以
    app.add_light_folder(light)        # 重複的不加
    assert app.light_dirs == [light] and len(app.files) == 8
    assert not app.is_busy()


def test_unknown_kind_and_calibration_override(app, tmp_path):
    """判斷不出類型的檔案由使用者指定；校正配對可以逐組改。"""
    import shutil

    light, inputs = _make(tmp_path)
    misc = tmp_path / "M31"
    misc.mkdir()
    for f in sorted((tmp_path / "dark").iterdir())[:3]:
        shutil.copy(f, misc / f"x_{f.name}")
    app.add_files(inputs + [misc])
    app.wait_plan()
    assert len(app.plan.unknown) == 3
    unknown_rows = [i for i in app._all_items(app.tree) if i.startswith("f:") and "M31" in i]
    app.tree.selection_set(unknown_rows)
    app._set_kind("dark")
    app.wait_plan()
    assert not app.plan.unknown and len(app.plan.calibration_sets) == 2  # 跟原本的 dark 同條件，併成同一套
    # 不用 flat
    gk = next(iter(app.plan.calib_groups))
    app.cal_tree.selection_set(f"g:{gk}")
    app._fill_cal_editor()
    app.cal_combos["flat"].set(gui.tr("gui.cal.none_option"))
    app._cal_combo_selected("flat")
    app.wait_plan()
    g = app.plan.calib_groups[gk]
    assert g["flat"] is None and g["source"] == "user"
    assert app.settings().calib_overrides == {gk: {"flat": None}}
    app.cal_tree.selection_set(f"g:{gk}")
    app._cal_reset()
    app.wait_plan()
    assert app.plan.calib_groups[gk]["flat"] is not None


def test_zoom_view(tk_root, tmp_path):
    """放大檢視：倍率限制、以滑鼠位置為定點縮放、換到 2× 的圖時同一塊天空。"""
    import numpy as np
    from astropy.io import fits

    from apu_photons.zoomview import ZoomView

    a = np.random.default_rng(0).normal(100, 5, (100, 160)).astype(np.float32)
    fits.PrimaryHDU(a).writeto(tmp_path / "a.fits")
    fits.PrimaryHDU(np.kron(a, np.ones((2, 2), np.float32))).writeto(tmp_path / "b.fits")
    v = ZoomView(tk_root)
    v.place(x=0, y=0, width=400, height=300)
    tk_root.update()
    try:
        v.set_image(tmp_path / "a.fits")
        assert v.fit and v.size == (160, 100)
        v.zoom_to(2.0, anchor=(200, 150))
        v.cx, v.cy = 40.0, 30.0
        v.set_image(tmp_path / "b.fits")  # drizzle 2×：中心與天空倍率保持
        assert (v.cx, v.cy, v.zoom) == (80.0, 60.0, 1.0)
        v.zoom_to(99)
        assert v.zoom == 4.0
        v._draw()
        assert v._photo is not None
    finally:
        v.close()
        v.destroy()


def test_load_recipe(app, tmp_path):
    from apu_photons.engine import Settings, run

    light, inputs = _make(tmp_path, with_cal=False)
    res = run(inputs, tmp_path / "out", Settings(crop_common=False, low=3.5, target="R", normalization="local"),
              echo=None)
    assert not app.local_norm_var.get() and app.settings().normalization == "global"
    app.load_recipe_file(res.recipe, reproduce=False)
    assert app.low_var.get() == 3.5 and not app.files and not app.crop_var.get()
    assert app.local_norm_var.get() and app.settings().normalization == "local"
    assert app.settings().clamp and not app.settings().distortion      # 0.3 的預設
    app.distortion_var.set(True)
    app.clamp_var.set(False)
    assert app.settings().distortion and not app.settings().clamp
    app.load_recipe_file(res.recipe, reproduce=True)
    assert len(app.files) == 8 and app.target_var.get() == "R"
    app.wait_plan()
    assert app._reference == [str(res.project.align_groups[0].reference.path)]


def test_assign_calibration_and_flat_sub(app, tmp_path):
    """檔案分頁：選幾張 light 指定校正檔；校正分頁：改 flat 要扣哪一套。"""
    light, inputs = _make(tmp_path)
    app.add_files(inputs)
    app.wait_plan()
    chosen = sorted(f.path for f in app.plan.lights)[:3]
    app.assign_calibration(chosen, {"flat": None})
    app.wait_plan()
    manual = [g for g in app.plan.calib_groups.values() if g["manual"]]
    assert len(manual) == 1 and len(manual[0]["frames"]) == 3 and manual[0]["flat"] is None
    assert app.settings().file_calib == {str(p): {"flat": None} for p in chosen}
    app.assign_calibration(chosen, None)
    app.wait_plan()
    assert not any(g["manual"] for g in app.plan.calib_groups.values())
    # flat 改成不扣（沒有 flat-dark 時本來就沒有可扣的；選「不使用」照樣記下來）
    gk = next(iter(app.plan.calib_groups))
    app.cal_tree.selection_set(f"g:{gk}")
    app._fill_cal_editor()
    assert str(app.cal_combos["flat_sub"].cget("state")) != "disabled"
    app.cal_combos["flat_sub"].set(gui.tr("gui.cal.none_option"))
    app._cal_combo_selected("flat_sub")
    app.wait_plan()
    assert app.plan.calib_groups[gk]["flat_sub"] is None and app.plan.calib_groups[gk]["source"] == "user"


def test_update_badge_shows_only_for_a_newer_version(app, monkeypatch):
    opened, fetched = [], []
    monkeypatch.setattr(gui.webbrowser, "open", opened.append)
    monkeypatch.setattr(gui.update, "fetch_latest", lambda *a, **k: fetched.append(1) or {})
    # 開發版號（0.5.1.dev1）照設計不提醒，測試固定用正式版號，結果才不會跟著目前版號變
    newer = gui.update.newer
    monkeypatch.setattr(gui.update, "newer", lambda release: newer(release, "0.5.0"))
    assert app.update_badge.winfo_manager() == ""                      # 一開始沒有
    app.events.put(("update", {"tag_name": "v0.5.0", "assets": []}))
    app.drain()
    assert gui.update.cached() is not None                              # 查到的結果有存起來
    assert app.update_info is None and app.update_badge.winfo_manager() == ""
    zip_name = f"APUPhotons-99.0.0-{gui.update.platform_tag()}.zip"
    app.events.put(("update", {"tag_name": "v99.0.0", "html_url": "https://github.com/x/releases/tag/v99.0.0",
                               "assets": [{"name": zip_name, "browser_download_url": "https://github.com/x/dl.zip"}]}))
    app.drain()
    assert app.update_badge.winfo_manager() == "pack" and "99.0.0" in app.update_label.cget("text")
    app.open_update()
    assert opened == ["https://github.com/x/dl.zip"]
    app.rebuild()                                                       # 換語言重建後還在
    assert app.update_badge.winfo_manager() == "pack"
    app.update_check_var.set(False)                                     # 關掉檢查
    assert app.update_badge.winfo_manager() == "" and not gui.update.enabled()
    app.update_check_var.set(True)                                      # 再打開：一天內用存起來的結果，不連網
    assert app.update_info.version == "99.0.0" and fetched == []


def test_every_option_has_a_tip(tk_root, tmp_path, monkeypatch):
    """右側每個選項都有停留說明（中英文），說明表也沒有用不到的鍵。"""
    monkeypatch.setenv("APU_PHOTONS_SETTINGS", str(tmp_path / "settings.json"))
    used: list[str] = []
    original = gui.PhotonsView._tip

    def record(self, widget, key):
        used.append(key)
        original(self, widget, key)

    monkeypatch.setattr(gui.PhotonsView, "_tip", record)
    a = gui.PhotonsView(tk_root, tk_root)
    try:
        assert len(used) == len(set(used)) >= 20
        tips = {k.removeprefix("gui.tip.") for k in _ZH if k.startswith("gui.tip.")}
        assert set(used) == tips
        for key in tips:
            assert "\n" in _ZH[f"gui.tip.{key}"] or key in ("apply_to", "grid", "target")  # 效果＋反效果兩句
    finally:
        a.close()
        a.destroy()
        gc.collect()


def test_panel_width_is_draggable_and_remembered(app):
    from apu_photons.darkroom import Darkroom
    from apu_photons.settings import load_settings
    assert app._panel_width() == Darkroom.panel_width
    app.set_panel_width(500)
    assert load_settings()["panel_width"] == 500 and app._panel_width() == 500
    app.update_idletasks()
    assert int(app.panel_outer.cget("width")) == app.px(500)
    app.set_panel_width(5000)
    assert app._panel_width() == Darkroom.panel_max
    app.set_panel_width(10)
    assert app._panel_width() == Darkroom.panel_width


def _old_recipe(tmp_path):
    """0.2 的紀錄：沒有內插限幅，剔除與夜間分組也跟使用者平常的不同。"""
    from apu_photons.engine import Settings, run

    _light, inputs = _make(tmp_path, with_cal=False)
    res = run(inputs, tmp_path / "out", Settings(clamp=False, crop_common=False, low=3.5, split_nights=False,
                                                 filter_aliases={"H": "Ha"}), echo=None)
    return res.recipe


def test_recipe_does_not_change_saved_settings(app, tmp_path):
    from apu_photons.settings import load_settings, save_settings, settings_path

    recipe = _old_recipe(tmp_path)
    app.weights_var.set(False)                       # 使用者平常的設定
    save_settings(filter_aliases={"L": "Lum"})
    app.filter_aliases = {"L": "Lum"}
    before = settings_path().read_bytes()
    app.load_recipe_file(recipe, reproduce=True)
    app.wait_plan()
    app._refresh_all()
    assert not app.clamp_var.get() and app.low_var.get() == 3.5 and not app.split_nights_var.get()
    assert app.recipe_bar.winfo_manager() == "pack"
    assert settings_path().read_bytes() == before    # 載入本身完全不存
    # 之後自己改的只存那一項
    app.high_var.set(5.0)
    assert load_settings()["params"] == {"weights": False, "high": 5.0}
    app.crop_var.set(True)
    assert load_settings()["params"] == {"weights": False, "high": 5.0, "crop": True}
    # 濾鏡名稱也一樣：紀錄帶進來的不存
    app._save_aliases({**app.filter_aliases, "S": "SII"})
    assert load_settings()["filter_aliases"] == {"L": "Lum", "S": "SII"}
    # 恢復：回到平常的設定，加上剛才自己改的
    n = len(app.files)
    app.rebuild()                                    # 換語言重建後提示還在
    assert app.recipe_bar.winfo_manager() == "pack"
    app.restore_my_settings()
    assert app.clamp_var.get() and app.low_var.get() == 4.0 and app.split_nights_var.get()
    assert not app.weights_var.get() and app.high_var.get() == 5.0
    assert app.filter_aliases == {"L": "Lum", "S": "SII"} and len(app.files) == n
    assert app.recipe_bar.winfo_manager() == ""
    assert load_settings()["params"] == {"weights": False, "high": 5.0, "crop": True}


def test_new_window_after_recipe_uses_my_settings(app, tk_root, tmp_path):
    app.load_recipe_file(_old_recipe(tmp_path), reproduce=False)
    assert not app.clamp_var.get()
    other = gui.PhotonsView(tk_root, tk_root)
    try:
        assert other.clamp_var.get() and other.low_var.get() == 4.0
    finally:
        other.close()
        other.destroy()


def test_step_rail_follows_tabs(app):
    app.pack(fill="both", expand=True)
    for i in (2, 0, 3, 1):
        app.rail.on_select(i)
        app.update()
        assert app.notebook.index("current") == i == app.rail.current


def test_slider_snaps_clamps_and_only_writes_changes(app):
    writes = []
    app.low_var.trace_add("write", lambda *_: writes.append(app.low_var.get()))
    s = app.low_slider.scale
    s.set_value(3.04)
    s.set_value(3.01)                                # 同一格：不重複寫（每次寫入都會存設定）
    assert writes == [3.0]
    s.set_value(99)
    assert app.low_var.get() == 8
    s._nudge(-1)
    assert app.low_var.get() == 7.9
    s.set_enabled(False)
    s._nudge(-1)
    assert app.low_var.get() == 7.9


def test_stage_track_handles_repeats_and_unknown(app):
    for args in (("prepare", 3, 10), ("masters", 0, 0), ("output", 1, 1), (None,), ("??", 1, 2)):
        app.progress.set(*args)
