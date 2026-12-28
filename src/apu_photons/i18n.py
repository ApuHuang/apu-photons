"""介面文字：繁體中文（預設）與英文，用詞比照 APU Processing 與 APU Pick。

程式裡只放代號，顯示時才用 tr() 依目前語言轉成文字。兩份的代號必須一致（tests/test_gui.py 會檢查）。

疊圖引擎的警告與錯誤存成 Msg（代號＋參數），顯示時才轉成文字：介面換語言後，已經產生的警告也跟著換。
紀錄（log）在寫出當下依目前語言產生。
"""

from __future__ import annotations

from .settings import APP_NAME  # noqa: F401  名稱只在 settings.py 定義一次（設定資料夾也用它）

APP_SUBTITLE = "Astrophotography Photons Utility"

LANGUAGES = {"zh": "繁體中文", "en": "English"}
DEFAULT_LANGUAGE = "zh"
_language = DEFAULT_LANGUAGE


def set_language(lang: str) -> None:
    global _language
    if lang not in LANGUAGES:
        raise ValueError(f"unsupported language: {lang}")
    _language = lang


def get_language() -> str:
    return _language


def tr(key: str, **kw: object) -> str:
    text = _CATALOG[_language].get(key)
    if text is None:
        text = _CATALOG[DEFAULT_LANGUAGE][key]
    return text.format(**kw) if kw else text


class Msg:
    """延後翻譯的訊息：str() 時才依目前語言產生文字。參數本身也可以是 Msg（例如對齊失敗的原因）。"""

    __slots__ = ("key", "kw")

    def __init__(self, key: str, **kw: object):
        self.key, self.kw = key, kw

    def __str__(self) -> str:
        return tr(self.key, **self.kw)

    def __repr__(self) -> str:
        return f"Msg({self.key!r}, {self.kw!r})"

    def __contains__(self, text: str) -> bool:
        return text in str(self)


_ZH: dict[str, str] = {
    # 頂部列與選單
    "gui.btn.add_light": "加入 Light",
    "gui.btn.add_light.help": "加入一個 light frame 資料夾（{shortcut}）；不同晚的資料可以分別加入",
    "gui.btn.trial": "試跑",
    "gui.btn.trial.help": "只抽樣部分 frame 快速跑一次，先確認設定與結果",
    "gui.btn.stack": "疊圖",
    "gui.btn.stack.help": "校正、對齊並整合全部 frame",
    "gui.btn.stop": "停止",
    "gui.menu.about": "關於 APU Photons",
    "gui.menu.file": "檔案",
    "gui.menu.add_light": "加入 Light 資料夾…",
    "gui.menu.edit": "編輯",
    "gui.menu.copy": "拷貝",
    "gui.menu.select_all": "全選",
    "gui.menu.window": "視窗",
    "gui.no_project": "尚未加入 Light",
    "gui.details": "說明",
    # 分頁
    "gui.tab.light": "Light",
    "gui.tab.result": "結果",
    "gui.tab.log": "紀錄",
    "gui.light.folders": "Light 資料夾",
    "gui.btn.remove": "移除",
    "gui.col.folder": "資料夾",
    "gui.col.count": "張數",
    "gui.col.file": "檔案",
    "gui.col.session": "觀測夜",
    "gui.col.result": "結果",
    "gui.col.fwhm": "FWHM",
    "gui.col.stars": "星點數",
    "gui.col.weight": "權重",
    "gui.col.rejected": "剔除像素",
    "gui.col.reason": "說明",
    "gui.empty.hint": "加入 Light 資料夾開始（{shortcut}）\n挑過片的資料夾會自動讀取 APU Pick 的結果",
    "gui.result.ok": "使用",
    "gui.result.rejected": "未使用",
    "gui.reference": "參考 frame",
    "gui.result.stack": "一般疊圖",
    "gui.result.empty": "疊圖完成後在這裡預覽",
    "gui.result.stretch_note": "預覽為自動拉伸，輸出的 FITS 仍是線性資料",
    "gui.qc.output": "輸出：{path}",
    "gui.qc.drizzle_ok": "張數與 dither 足夠，適合 Drizzle",
    "gui.qc.drizzle_no": "張數或 dither 不足，不建議 Drizzle",
    "reason.pick": "APU Pick 淘汰",
    "reason.incompatible": "尺寸或 Bayer 排列不同",
    "reason.registration_failed": "對齊失敗",
    "reason.too_few_stars": "星點太少",
    "reason.unreadable": "無法讀取或校正",
    "reason.not_in_preview": "試跑未抽到",
    # 面板
    "gui.group.result": "結果",
    "gui.group.result.info": "最近一次疊圖的摘要。每張 frame 的詳細結果在「Light」分頁，警告與輸出位置在「結果」分頁。",
    "gui.metric.frames": "Light 總數",
    "gui.metric.integrated": "整合張數",
    "gui.metric.rejected": "未使用",
    "gui.metric.reference": "參考 frame",
    "gui.metric.fwhm": "FWHM 中位數",
    "gui.metric.holes": "Drizzle 空洞",
    "gui.metric.elapsed": "耗時",
    "gui.group.calibration": "校正",
    "gui.group.calibration.info": "每一項都可以不選：沒有的就跳過，並在結果裡提醒。\n\n"
                                  "Dark 已含偏壓，有 dark 時不需要 bias。Flat 會先扣 flat-dark（沒有就扣 bias），"
                                  "彩色相機的 flat 各色分別正規化。\n\n所有校正都在解馬賽克之前的原始資料上進行。",
    "gui.cal.bias": "Bias",
    "gui.cal.dark": "Dark",
    "gui.cal.flat": "Flat",
    "gui.cal.flat_dark": "Flat-dark",
    "gui.cal.none": "未使用",
    "gui.cal.count": "{n} 張　{path}",
    "gui.btn.choose": "選擇…",
    "gui.btn.clear": "清除",
    "gui.group.integration": "疊圖",
    "gui.group.integration.info": "Winsorized（建議）：對離群值穩健，衛星、飛機、熱像素會被剔除。\n"
                                  "Sigma：傳統的反覆 σ 剔除。平均：不剔除。中位數：最穩但雜訊較多。\n\n"
                                  "加權：依每張的 SNR 與星點大小給權重，好的片貢獻較多。\n"
                                  "APU Pick 淘汰的片（sidecar 裡標為 reject）不會疊進去。\n\n"
                                  "局部正規化：各張的光害梯度不同時（多晚拍攝、目標高度變化），把每張的大尺度背景"
                                  "對齊到參考 frame，剔除才不會把梯度差當成離群值。成品保留參考 frame 的梯度，"
                                  "交給後製去除。過雲的片救不了。",
    "gui.rej.average": "平均",
    "gui.rej.median": "中位數",
    "gui.slider.low": "低端剔除",
    "gui.slider.high": "高端剔除",
    "gui.value.sigma": "{v:.1f} σ",
    "gui.toggle.weights": "依品質加權",
    "gui.toggle.split_nights": "依觀測夜分組",
    "gui.group.output": "輸出",
    "gui.group.output.info": "輸出倍率：0.5× 在整合後縮小；2× 使用 Drizzle；1× 可選擇是否 Drizzle。\n\n"
                             "彩色相機自動使用 CFA Drizzle：不解馬賽克，每個像素直接放到自己的顏色，色彩更乾淨。"
                             "Drizzle 需要足夠張數（建議 20 張以上）與 dither，不足時仍會執行，但可能出現格紋或空洞。\n\n"
                             "Drizzle 時一般疊圖會另存為 *_stack.fits，覆蓋權重存為 *_weight.fits。",
    "gui.output.scale": "輸出倍率",
    "gui.toggle.drizzle": "Drizzle",
    "gui.slider.pixfrac": "Drop 大小（pixfrac）",
    "gui.toggle.fill_holes": "補上零星空洞",
    "gui.toggle.crop": "裁切到共同區域",
    "gui.output.bits": "位元深度",
    "gui.output.file": "輸出檔案",
    "gui.output.unset": "尚未設定",
    "gui.btn.change": "變更…",
    "gui.btn.reveal": "開啟資料夾",
    "gui.group.performance": "效能",
    "gui.group.performance.info": "GPU：有 NVIDIA 顯示卡時，整合與 Drizzle 在顯示卡上執行，通常快 5～30 倍。"
                                  "結果與 CPU 相同。\n\n平行處理數：校正與找星同時處理幾張。\n"
                                  "記憶體上限：整合時每次處理的資料量；越大越快，但不要超過實體記憶體。\n"
                                  "試跑張數：按「試跑」時抽樣的張數。",
    "gui.toggle.gpu": "使用 GPU",
    "gui.gpu.checking": "偵測顯示卡中…",
    "gui.gpu.none": "沒有可用的 NVIDIA GPU，使用 CPU",
    "gui.slider.workers": "平行處理數",
    "gui.slider.memory": "記憶體上限",
    "gui.slider.trial": "試跑張數",
    "gui.value.frames": "{n} 張",
    "gui.value.seconds": "{v:.0f} 秒",
    # 狀態列
    "gui.status.start": "加入 Light 資料夾，選擇校正檔，然後按「疊圖」",
    "gui.status.starting": "準備中…",
    "gui.status.stopping": "停止中…",
    "gui.status.progress": "{stage} {done}/{total}",
    "gui.status.eta": "　約剩 {seconds:.0f} 秒",
    "gui.status.done": "完成，耗時 {seconds:.0f} 秒",
    "gui.status.cancelled": "已停止",
    "gui.status.error": "失敗：{message}",
    "gui.summary": "{dirs} 個資料夾、{frames} 張",
    "gui.stage.ingest": "讀取檔案資訊",
    "gui.stage.masters": "建立 master 校正檔",
    "gui.stage.prepare": "校正與找星",
    "gui.stage.register": "對齊",
    "gui.stage.integrate": "整合（列）",
    "gui.stage.drizzle": "Drizzle（列）",
    "gui.stage.output": "輸出檔案",
    "gui.close.confirm": "疊圖還在進行，確定要停止並關閉嗎？",
}

_EN: dict[str, str] = {
    "gui.btn.add_light": "Add Lights",
    "gui.btn.add_light.help": "Add a folder of light frames ({shortcut}); add each night's folder separately",
    "gui.btn.trial": "Trial",
    "gui.btn.trial.help": "Stack a sample of the frames to check the settings quickly",
    "gui.btn.stack": "Stack",
    "gui.btn.stack.help": "Calibrate, register and integrate every frame",
    "gui.btn.stop": "Stop",
    "gui.menu.about": "About APU Photons",
    "gui.menu.file": "File",
    "gui.menu.add_light": "Add Light Folder…",
    "gui.menu.edit": "Edit",
    "gui.menu.copy": "Copy",
    "gui.menu.select_all": "Select All",
    "gui.menu.window": "Window",
    "gui.no_project": "No lights added",
    "gui.details": "Details",
    "gui.tab.light": "Lights",
    "gui.tab.result": "Result",
    "gui.tab.log": "Log",
    "gui.light.folders": "Light Folders",
    "gui.btn.remove": "Remove",
    "gui.col.folder": "Folder",
    "gui.col.count": "Frames",
    "gui.col.file": "File",
    "gui.col.session": "Night",
    "gui.col.result": "Result",
    "gui.col.fwhm": "FWHM",
    "gui.col.stars": "Stars",
    "gui.col.weight": "Weight",
    "gui.col.rejected": "Rejected",
    "gui.col.reason": "Notes",
    "gui.empty.hint": "Add a light folder to begin ({shortcut})\nAPU Pick results in the folder are read automatically",
    "gui.result.ok": "Used",
    "gui.result.rejected": "Unused",
    "gui.reference": "Reference frame",
    "gui.result.stack": "Stack",
    "gui.result.empty": "The result appears here after stacking",
    "gui.result.stretch_note": "Preview is auto-stretched; the FITS output stays linear",
    "gui.qc.output": "Output: {path}",
    "gui.qc.drizzle_ok": "Enough frames and dither for Drizzle",
    "gui.qc.drizzle_no": "Not enough frames or dither; Drizzle not recommended",
    "reason.pick": "Rejected by APU Pick",
    "reason.incompatible": "Different size or Bayer pattern",
    "reason.registration_failed": "Registration failed",
    "reason.too_few_stars": "Too few stars",
    "reason.unreadable": "Could not read or calibrate",
    "reason.not_in_preview": "Not sampled in trial",
    "gui.group.result": "Result",
    "gui.group.result.info": "Summary of the last stack. Per-frame results are on the Lights tab; warnings and "
                             "the output location are on the Result tab.",
    "gui.metric.frames": "Lights",
    "gui.metric.integrated": "Integrated",
    "gui.metric.rejected": "Unused",
    "gui.metric.reference": "Reference",
    "gui.metric.fwhm": "Median FWHM",
    "gui.metric.holes": "Drizzle Holes",
    "gui.metric.elapsed": "Time",
    "gui.group.calibration": "Calibration",
    "gui.group.calibration.info": "Every item is optional: anything missing is skipped and noted in the result.\n\n"
                                  "Darks include the bias, so bias is not needed with darks. Flats have the flat-dark "
                                  "(or bias) subtracted; colour flats are normalized per channel.\n\n"
                                  "All calibration happens on the raw CFA data, before debayering.",
    "gui.cal.bias": "Bias",
    "gui.cal.dark": "Dark",
    "gui.cal.flat": "Flat",
    "gui.cal.flat_dark": "Flat-dark",
    "gui.cal.none": "Not used",
    "gui.cal.count": "{n} frames  {path}",
    "gui.btn.choose": "Choose…",
    "gui.btn.clear": "Clear",
    "gui.group.integration": "Integration",
    "gui.group.integration.info": "Winsorized (recommended): robust to outliers; satellites, planes and hot pixels "
                                  "are rejected.\nSigma: classic iterative σ clipping. Average: no rejection. "
                                  "Median: most robust, but noisier.\n\nWeighting: better frames (higher SNR, "
                                  "smaller stars) contribute more.\nFrames rejected by APU Pick (marked reject in "
                                  "its sidecar) are not stacked.\n\nLocal Normalization: when the light-pollution "
                                  "gradient differs between frames (several nights, changing altitude), each frame's "
                                  "large-scale background is matched to the reference frame, so rejection does not "
                                  "treat gradient differences as outliers. The master keeps the reference frame's "
                                  "gradient for post-processing to remove. It cannot rescue frames shot through cloud.",
    "gui.rej.average": "Average",
    "gui.rej.median": "Median",
    "gui.slider.low": "Low Rejection",
    "gui.slider.high": "High Rejection",
    "gui.value.sigma": "{v:.1f} σ",
    "gui.toggle.weights": "Weight By Quality",
    "gui.toggle.split_nights": "Group By Night",
    "gui.group.output": "Output",
    "gui.group.output.info": "Output scale: 0.5× downsamples after integration; 2× uses Drizzle; at 1× Drizzle is "
                             "optional.\n\nColour cameras use CFA Drizzle: no debayering, each pixel goes straight "
                             "to its own colour for cleaner colour. Drizzle needs enough frames (20+) and dither; "
                             "it still runs otherwise, but may show a grid pattern or holes.\n\nWith Drizzle the "
                             "regular stack is also saved as *_stack.fits and the coverage as *_weight.fits.",
    "gui.output.scale": "Output Scale",
    "gui.toggle.drizzle": "Drizzle",
    "gui.slider.pixfrac": "Drop Size (pixfrac)",
    "gui.toggle.fill_holes": "Fill Small Holes",
    "gui.toggle.crop": "Crop To Common Area",
    "gui.output.bits": "Bit Depth",
    "gui.output.file": "Output File",
    "gui.output.unset": "Not set",
    "gui.btn.change": "Change…",
    "gui.btn.reveal": "Show Folder",
    "gui.group.performance": "Performance",
    "gui.group.performance.info": "GPU: with an NVIDIA card, integration and Drizzle run on the GPU, usually 5–30× "
                                  "faster, with the same result as the CPU.\n\nWorkers: frames calibrated at once.\n"
                                  "Memory Limit: how much data integration handles at a time; larger is faster, but "
                                  "stay below your physical memory.\nTrial Frames: frames sampled by Trial.",
    "gui.toggle.gpu": "Use GPU",
    "gui.gpu.checking": "Detecting graphics card…",
    "gui.gpu.none": "No NVIDIA GPU available; using CPU",
    "gui.slider.workers": "Workers",
    "gui.slider.memory": "Memory Limit",
    "gui.slider.trial": "Trial Frames",
    "gui.value.frames": "{n} frames",
    "gui.value.seconds": "{v:.0f} s",
    "gui.status.start": "Add light folders, choose calibration, then press Stack",
    "gui.status.starting": "Preparing…",
    "gui.status.stopping": "Stopping…",
    "gui.status.progress": "{stage} {done}/{total}",
    "gui.status.eta": "  about {seconds:.0f} s left",
    "gui.status.done": "Done in {seconds:.0f} s",
    "gui.status.cancelled": "Stopped",
    "gui.status.error": "Failed: {message}",
    "gui.summary": "Folders: {dirs}  Frames: {frames}",
    "gui.stage.ingest": "Reading file info",
    "gui.stage.masters": "Building master calibration",
    "gui.stage.prepare": "Calibrating and finding stars",
    "gui.stage.register": "Registering",
    "gui.stage.integrate": "Integrating (rows)",
    "gui.stage.drizzle": "Drizzle (rows)",
    "gui.stage.output": "Writing output",
    "gui.close.confirm": "Stacking is still running. Stop and close?",
}

# 疊圖引擎（警告、錯誤、紀錄）與命令列
_ZH.update({
    'msg.drizzle_scale': 'Drizzle 倍率目前只支援 1× 或 2×',
    'msg.drizzle_no_downsample': 'Drizzle 與 Downsample 0.5× 不能同時使用，這次不做 Downsample',
    'msg.preview_sample': '試跑：抽樣 {n} 張',
    'msg.no_lights': '沒有可用的 light frame',
    'msg.lights_summary': 'Light {n} 張、{sessions} 個 session；{kind}，{w}×{h}',
    'msg.mono': '單色',
    'msg.session': '  session {id}：{n} 張，像素尺度 {scale}',
    'msg.unknown': '未知',
    'msg.compute': '運算：CPU {workers} 個行程{gpu}',
    'msg.compute_gpu': '、GPU {device}',
    'msg.calib_failed': '{name}: 校正失敗（{error}）',
    'msg.too_few_stars': '{name}: 只偵測到 {n} 顆星，不使用',
    'msg.no_stars_all': '所有 frame 都找不到足夠的星點',
    'msg.reference': '參考 frame：{name}（FWHM {fwhm:.2f} px、{n} 顆星）',
    'msg.reg_failed': '{name}: 對齊失敗（{error}）',
    'msg.registered': '對齊成功 {n} 張',
    'msg.all_pick_rejected': '所有 frame 都被 APU Pick 淘汰',
    'msg.stack_saved': '一般疊圖另存 {name}',
    'msg.output': '輸出 {path}（{w}×{h}）',
    'msg.done': '完成，耗時 {seconds:.0f} 秒',
    'msg.bad_reference': '指定的參考 frame {name} 不可用，改用自動選擇',
    'msg.integrate_start': '整合 {n} 張（{method}，low {low}σ / high {high}σ）',
    'msg.drizzle_few': 'Drizzle 在張數夠多（建議 20 張以上）且有 dither 時效果最好；目前 {n} 張、dither 範圍 {dither} px，結果可能出現格紋或空洞',
    'msg.drizzle_oversampled': '星點 FWHM {fwhm:.1f} px 已經取樣充足，{scale}× drizzle 能增加的細節有限',
    'msg.drizzle_start': '{cfa}Drizzle {scale}×，pixfrac {pixfrac}，{n} 張',
    'msg.drizzle_holes': 'Drizzle 輸出有 {fraction:.1%} 的像素沒有資料{filled}；可以提高 pixfrac 或增加張數',
    'msg.drizzle_holes_filled': '（已用鄰近像素補上）',
    'msg.size_mismatch': '{name}: 尺寸 {shape} 與 {first} {first_shape} 不同',
    'msg.master_cached': 'master {kind}: 使用快取 {name}',
    'msg.master_combine': 'master {kind}: 整合 {n} 張',
    'msg.flat_no_sub': 'Flat 沒有 flat-dark 或 bias 可以扣，flat 會含有偏壓，校正結果可能偏差',
    'msg.no_dark_bias': '沒有 dark 也沒有 bias，這次不扣暗電流與偏壓',
    'msg.no_flat': '沒有 flat，這次不做平場校正（暗角與灰塵不會被修正）',
    'msg.bad_pixels': '壞像素（來自 master dark / flat）：{n} 個',
    'msg.no_images': '{folder}: 找不到影像檔',
    'msg.read_failed': '{name}: 讀取失敗（{error}）',
    'msg.pick_no_hash': '{name}: APU Pick sidecar 裡沒有對應的 hash，略過該張的 Pick 資料',
    'msg.incompatible': '{name}: 尺寸或 Bayer 排列與其他 frame 不同（{shape}, {bayer}），不使用',
    'msg.roworder_mismatch': '{name}: 影像上下方向（ROWORDER {order}）與其他 frame（{majority}）相反，不使用',
    'msg.integrate_gpu': '整合（GPU {device}），每段 {band} 列',
    'msg.gpu_split': '顯示卡記憶體不足，這一段 {rows} 列拆成兩半重算',
    'msg.integrate_cpu': '整合（CPU {workers} 個行程），每段 {band} 列、共 {bands} 段',
    'msg.integrate_rows': '整合 {done}/{total} 列',
    'msg.drizzle_gpu': 'Drizzle（GPU {device}），每條 {rows} 列、共 {strips} 條',
    'msg.drizzle_cpu': 'Drizzle（CPU {workers} 個行程），每條 {rows} 列、共 {strips} 條',
    'msg.drizzle_rows': 'Drizzle {done}/{total} 列',
    'msg.prepare_progress': '校正與找星 {done}/{total}',
    'msg.reg.few_stars': '星點太少',
    'msg.reg.no_triangles': '星點太少，組不出三角形',
    'msg.reg.no_match': '找不到對應的星點三角形',
    'msg.reg.ransac': 'RANSAC 找不到一致的變換',
    'msg.reg.few_matches': '配對到的星點只有 {n} 顆',
    'msg.reg.residual': '對齊殘差 {rms:.2f} px 過大',
    'msg.not_2d': '{name}: 只支援 2D 影像（單色或 CFA），這張是 {shape}',
    'msg.raw_bayer_only': '{name}: 只支援 Bayer（2×2）或富士 X-Trans（6×6）的 RAW',
    'msg.pick_schema': '{name}: 不認得的 schema {schema}，略過 APU Pick 資料',
    'msg.pick_read_failed': 'APU Pick sidecar 讀取失敗：{error}',
    'msg.no_gpu': '沒有 NVIDIA GPU',
    'msg.gpu_required': '找不到可用的 NVIDIA GPU（需要 CuPy 與 CUDA 驅動）：{error}',
    'cli.description': 'APU Photons：天文攝影校正、對齊、疊圖',
    'cli.lang': '介面語言（zh 繁體中文、en English）',
    'cli.stack': '校正、對齊並整合 light frames',
    'cli.lights': 'light frame 資料夾（可以多個，例如不同晚）',
    'cli.output': '輸出的 master FITS',
    'cli.bias': 'bias 資料夾',
    'cli.dark': 'dark 資料夾',
    'cli.flat': 'flat 資料夾',
    'cli.flat_dark': 'flat-dark 資料夾',
    'cli.rejection': '剔除方式',
    'cli.low': '低端剔除 σ（預設 4）',
    'cli.high': '高端剔除 σ（預設 3）',
    'cli.no_weights': '不加權（每張權重相同）',
    'cli.reference': '指定參考 frame 的檔名',
    'cli.downsample': '輸出 0.5×（整合後 2×2 平均）',
    'cli.drizzle': 'Drizzle 輸出倍率（OSC 自動用 CFA drizzle）；一般疊圖另存為 *_stack.fits',
    'cli.pixfrac': 'Drizzle 的 drop 大小（預設 0.9）',
    'cli.no_fill_holes': 'Drizzle 沒資料的像素保留為空（NaN→0）',
    'cli.gpu': '整合與 drizzle 用 NVIDIA GPU（auto：有就用）',
    'cli.workers': 'CPU 平行處理數（預設：核心數 − 1）',
    'cli.no_crop': '不裁切到共同區域',
    'cli.bits': '輸出位元深度',
    'cli.memory': '整合時的記憶體上限（MB，預設 2048）',
    'cli.one_session': '不依觀測夜分 session',
    'cli.no_rejection_maps': '不保存每張的剔除遮罩（省硬碟；之後 drizzle 需要）',
    'cli.preview': '只抽樣 N 張快速試跑',
    'cli.cache': '快取資料夾（預設：輸出旁的 .photons_cache）',
    'cli.error': '錯誤：{error}',
    'cli.summary': '整合 {used}/{total} 張 → {output}',
    'cli.unused': '未使用：{items}',
    'cli.drizzle_holes': 'Drizzle {scale}×：沒有資料的像素 {holes}',
    'cli.drizzle_ok': 'Drizzle 適用性：適合',
    'cli.drizzle_no': 'Drizzle 適用性：不建議（張數或 dither 不足）',
    'cli.recipe': 'Recipe：{path}',
    'cli.sep': '、',
})

_EN.update({
    'msg.drizzle_scale': 'Drizzle scale must be 1× or 2×',
    'msg.drizzle_no_downsample': 'Drizzle and the 0.5× downsample cannot be combined; skipping the downsample',
    'msg.preview_sample': 'Trial: sampled {n} frames',
    'msg.no_lights': 'No usable light frames',
    'msg.lights_summary': '{n} lights, {sessions} sessions; {kind}, {w}×{h}',
    'msg.mono': 'mono',
    'msg.session': '  session {id}: {n} frames, pixel scale {scale}',
    'msg.unknown': 'unknown',
    'msg.compute': 'Compute: {workers} CPU processes{gpu}',
    'msg.compute_gpu': ', GPU {device}',
    'msg.calib_failed': '{name}: calibration failed ({error})',
    'msg.too_few_stars': '{name}: only {n} stars detected; not used',
    'msg.no_stars_all': 'No frame has enough stars',
    'msg.reference': 'Reference frame: {name} (FWHM {fwhm:.2f} px, {n} stars)',
    'msg.reg_failed': '{name}: registration failed ({error})',
    'msg.registered': '{n} frames registered',
    'msg.all_pick_rejected': 'Every frame was rejected by APU Pick',
    'msg.stack_saved': 'Regular stack saved as {name}',
    'msg.output': 'Output {path} ({w}×{h})',
    'msg.done': 'Done in {seconds:.0f} s',
    'msg.bad_reference': 'Reference frame {name} is not usable; choosing one automatically',
    'msg.integrate_start': 'Integrating {n} frames ({method}, low {low}σ / high {high}σ)',
    'msg.drizzle_few': 'Drizzle works best with enough frames (20+) and dither; there are {n} frames with {dither} px of dither, so the result may show a grid pattern or holes',
    'msg.drizzle_oversampled': 'Stars are already well sampled (FWHM {fwhm:.1f} px); {scale}× drizzle adds little detail',
    'msg.drizzle_start': '{cfa}Drizzle {scale}×, pixfrac {pixfrac}, {n} frames',
    'msg.drizzle_holes': '{fraction:.1%} of the Drizzle output has no data{filled}; raise pixfrac or add frames',
    'msg.drizzle_holes_filled': ' (filled from neighbours)',
    'msg.size_mismatch': '{name}: size {shape} differs from {first} {first_shape}',
    'msg.master_cached': 'master {kind}: using cached {name}',
    'msg.master_combine': 'master {kind}: combining {n} frames',
    'msg.flat_no_sub': 'Flats have no flat-dark or bias to subtract, so they include the bias; calibration may be off',
    'msg.no_dark_bias': 'No dark or bias; dark current and bias are not removed',
    'msg.no_flat': 'No flat; vignetting and dust are not corrected',
    'msg.bad_pixels': 'Bad pixels (from master dark / flat): {n}',
    'msg.no_images': '{folder}: no image files found',
    'msg.read_failed': '{name}: could not be read ({error})',
    'msg.pick_no_hash': '{name}: not in the APU Pick sidecar (hash mismatch); ignoring its Pick data',
    'msg.incompatible': '{name}: size or Bayer pattern differs from the other frames ({shape}, {bayer}); not used',
    'msg.roworder_mismatch': '{name}: row order (ROWORDER {order}) is the reverse of the other frames ({majority}); not used',
    'msg.integrate_gpu': 'Integrating on GPU {device}, {band} rows per band',
    'msg.gpu_split': 'Out of GPU memory: splitting this {rows}-row band in two and retrying',
    'msg.integrate_cpu': 'Integrating with {workers} CPU processes, {band} rows per band, {bands} bands',
    'msg.integrate_rows': 'Integrated {done}/{total} rows',
    'msg.drizzle_gpu': 'Drizzle on GPU {device}, {rows} rows per strip, {strips} strips',
    'msg.drizzle_cpu': 'Drizzle with {workers} CPU processes, {rows} rows per strip, {strips} strips',
    'msg.drizzle_rows': 'Drizzle {done}/{total} rows',
    'msg.prepare_progress': 'Calibrated and measured {done}/{total}',
    'msg.reg.few_stars': 'too few stars',
    'msg.reg.no_triangles': 'too few stars to form triangles',
    'msg.reg.no_match': 'no matching star triangles',
    'msg.reg.ransac': 'RANSAC found no consistent transform',
    'msg.reg.few_matches': 'only {n} stars matched',
    'msg.reg.residual': 'residual {rms:.2f} px is too large',
    'msg.not_2d': '{name}: only 2D images (mono or CFA) are supported; this one is {shape}',
    'msg.raw_bayer_only': '{name}: only Bayer (2×2) or Fujifilm X-Trans (6×6) RAW files are supported',
    'msg.pick_schema': '{name}: unknown schema {schema}; ignoring APU Pick data',
    'msg.pick_read_failed': 'Could not read the APU Pick sidecar: {error}',
    'msg.no_gpu': 'no NVIDIA GPU',
    'msg.gpu_required': 'No usable NVIDIA GPU (CuPy and a CUDA driver are required): {error}',
    'cli.description': 'APU Photons: calibration, registration and stacking for astrophotography',
    'cli.lang': 'language (zh Traditional Chinese, en English)',
    'cli.stack': 'calibrate, register and integrate light frames',
    'cli.lights': 'light frame folders (several allowed, e.g. one per night)',
    'cli.output': 'output master FITS',
    'cli.bias': 'bias folder',
    'cli.dark': 'dark folder',
    'cli.flat': 'flat folder',
    'cli.flat_dark': 'flat-dark folder',
    'cli.rejection': 'rejection method',
    'cli.low': 'low rejection σ (default 4)',
    'cli.high': 'high rejection σ (default 3)',
    'cli.no_weights': 'no weighting (every frame counts the same)',
    'cli.reference': 'file name of the reference frame',
    'cli.downsample': '0.5× output (2×2 average after integration)',
    'cli.drizzle': 'Drizzle output scale (CFA drizzle for colour cameras); the regular stack is saved as *_stack.fits',
    'cli.pixfrac': 'Drizzle drop size (default 0.9)',
    'cli.no_fill_holes': 'leave Drizzle pixels without data empty (NaN→0)',
    'cli.gpu': 'use an NVIDIA GPU for integration and drizzle (auto: when available)',
    'cli.workers': 'CPU processes (default: cores − 1)',
    'cli.no_crop': 'do not crop to the common area',
    'cli.bits': 'output bit depth',
    'cli.memory': 'memory limit for integration (MB, default 2048)',
    'cli.one_session': 'do not split sessions by night',
    'cli.no_rejection_maps': 'do not keep per-frame rejection maps (saves disk; drizzle needs them)',
    'cli.preview': 'stack a sample of N frames as a quick trial',
    'cli.cache': 'cache folder (default: .photons_cache next to the output)',
    'cli.error': 'Error: {error}',
    'cli.summary': 'Integrated {used}/{total} frames → {output}',
    'cli.unused': 'Unused: {items}',
    'cli.drizzle_holes': 'Drizzle {scale}×: pixels without data {holes}',
    'cli.drizzle_ok': 'Drizzle: suitable',
    'cli.drizzle_no': 'Drizzle: not recommended (too few frames or too little dither)',
    'cli.recipe': 'Recipe: {path}',
    'cli.sep': ', ',
})

# 0.2：多組資料、校正配對、命令列
_ZH.update({
    'msg.no_input_files': '沒有可以處理的影像檔',
    'msg.unknown_kind': '{n} 個檔案判斷不出類型（light／dark／bias／flat），不參與疊圖，請指定：{names}',
    'msg.train': '光學系統 {id}：{kind}，{w}×{h}，像素尺度 {scale}',
    'msg.integration_group': '  {align} / {filter}：{n} 張（觀測夜 {nights}）',
    'msg.filter_merged': '濾鏡 {name}：已自動歸併 {spellings}',
    'msg.group_too_few': '{group}：只有 {n} 張可用，不輸出',
    'msg.no_output_groups': '沒有任何一組有足夠的 frame 可以整合',
    'msg.calib_group': '校正組 {group}：{n} 張；dark {dark}、bias {bias}、flat {flat}',
    'msg.group_no_dark': '{group}（{n} 張）：沒有相符的 dark 或 bias，不扣暗電流與偏壓',
    'msg.group_no_flat': '{group}（{n} 張）：沒有 flat，不做平場校正（暗角與灰塵不會被修正）',
    'msg.group_no_flat_night': '{group}（{n} 張）：{night} 這晚沒有 flat；別晚有 flat，可以手動選擇是否使用',
    'msg.dark_temp_far': '{group}：最接近的 dark {set} 溫度 {temp}°C，超出容許差距 ±{tol}°C，沒有使用',
    'msg.flat_no_sub_set': 'Flat {set} 沒有 flat-dark、dark 或 bias 可以扣，flat 會含有偏壓，校正結果可能偏差',
    'msg.set_unused': '校正檔 {set}（{n} 張）沒有用到：{reason}',
    'msg.unused.dark_present': '有 dark，不需要 bias',
    'msg.unused.no_match_no_flat': '沒有條件相符的 light，也沒有 flat 需要它',
    'msg.unused.no_match': '沒有條件相符的 light 或 flat',
    'msg.master_file': 'master {kind}: 使用做好的 master {name}',
    'msg.master_rescaled': 'master {kind}: {name} 的數值在 0～1，已換算成 16-bit ADU（×65535）',
    'msg.master_black': 'master {kind}: {name} 還含有相機的黑階（約 {black} ADU），light 讀 RAW 時已扣掉，master 也扣掉',
    'msg.master_shape': 'master {kind}（{name}）的尺寸 {shape} 與 light {light} 不同，這次不使用',
    'msg.reference_align': '{group} 的參考 frame：{name}（FWHM {fwhm:.2f} px、{n} 顆星）',
    'msg.integrate_group': '整合 {group}：{n} 張',
    'msg.drizzle_few_group': '{group}：Drizzle 在張數夠多（建議 20 張以上）且有 dither 時效果最好；目前 {n} 張、dither 範圍 {dither} px，結果可能出現格紋或空洞',
    'msg.drizzle_oversampled_group': '{group}：星點 FWHM {fwhm:.1f} px 已經取樣充足，{scale}× drizzle 能增加的細節有限',
    'msg.crop_none': '{group}：找不到足夠覆蓋的範圍，這次不裁切',
    'msg.merge_grid': '{group}：合併的光學系統對齊到 {train} 的像素網格',
    'msg.merge_mono_color': '{trains}：單色與彩色相機不能合併成一個 master，維持分開',
    'msg.merge_color_cast': '{trains}：不同彩色相機的色彩響應不同，合併後可能偏色',
    'cli.lights': 'light 與校正檔（檔案或資料夾，可以多個）；類型依 header、檔名、資料夾名稱自動判斷',
    'cli.output': '輸出資料夾',
    'cli.light': '強制當成 light 的檔案或資料夾',
    'cli.bias': '強制當成 bias 的檔案或資料夾（可以是做好的 master）',
    'cli.dark': '強制當成 dark 的檔案或資料夾（可以是做好的 master）',
    'cli.flat': '強制當成 flat 的檔案或資料夾（可以是做好的 master）',
    'cli.flat_dark': '強制當成 flat-dark 的檔案或資料夾',
    'cli.target': '輸出檔名用的目標名稱（預設：light 的 OBJECT 或資料夾名稱）',
    'cli.temp_tolerance': 'dark 與 light 的溫度容許差距 °C（預設 2）',
    'cli.min_coverage': '裁切到至少這個比例的 frame 覆蓋的範圍（預設 0.9）',
    'cli.filter_alias': '濾鏡名稱手動對應，例如 H-alpha=Ha（可以多個）',
    'cli.merge': '把這些光學系統合併成一個對齊組，以逗號分隔（可以多次）',
    'cli.cache': '快取資料夾（預設：輸出資料夾裡的 .photons_cache）',
    'cli.summary': '整合 {used}/{total} 張 → {output}',
    'cli.group': '  {name}：{used} 張',
    'cli.unknown': '判斷不出類型、沒有使用的檔案：{n} 個（用 --light / --dark 等指定）',
})

_EN.update({
    'msg.no_input_files': 'No image files to process',
    'msg.unknown_kind': '{n} files could not be identified as light, dark, bias or flat and are not used; please set their type: {names}',
    'msg.train': 'Optical train {id}: {kind}, {w}×{h}, pixel scale {scale}',
    'msg.integration_group': '  {align} / {filter}: {n} frames (nights {nights})',
    'msg.filter_merged': 'Filter {name}: merged {spellings}',
    'msg.group_too_few': '{group}: only {n} usable frames; no output',
    'msg.no_output_groups': 'No group has enough frames to integrate',
    'msg.calib_group': 'Calibration group {group}: {n} frames; dark {dark}, bias {bias}, flat {flat}',
    'msg.group_no_dark': '{group} ({n} frames): no matching dark or bias; dark current and bias are not removed',
    'msg.group_no_flat': '{group} ({n} frames): no flat; vignetting and dust are not corrected',
    'msg.group_no_flat_night': '{group} ({n} frames): no flat for the night of {night}; flats from another night are available and can be chosen by hand',
    'msg.dark_temp_far': '{group}: the closest dark {set} is at {temp}°C, outside the ±{tol}°C tolerance; not used',
    'msg.flat_no_sub_set': 'Flat {set} has no flat-dark, dark or bias to subtract, so it includes the bias; calibration may be off',
    'msg.set_unused': 'Calibration {set} ({n} frames) is not used: {reason}',
    'msg.unused.dark_present': 'a dark is available, so bias is not needed',
    'msg.unused.no_match_no_flat': 'no matching lights, and no flats need it',
    'msg.unused.no_match': 'no matching lights or flats',
    'msg.master_file': 'master {kind}: using the prepared master {name}',
    'msg.master_rescaled': 'master {kind}: {name} has values in 0–1; rescaled to 16-bit ADU (×65535)',
    'msg.master_black': 'master {kind}: {name} still contains the camera black level (about {black} ADU); the RAW lights already have it removed, so it is removed from the master too',
    'msg.master_shape': 'master {kind} ({name}) is {shape}, but the lights are {light}; not used',
    'msg.reference_align': 'Reference frame for {group}: {name} (FWHM {fwhm:.2f} px, {n} stars)',
    'msg.integrate_group': 'Integrating {group}: {n} frames',
    'msg.drizzle_few_group': '{group}: drizzle works best with enough frames (20+) and dither; there are {n} frames with {dither} px of dither, so the result may show a grid pattern or holes',
    'msg.drizzle_oversampled_group': '{group}: stars are already well sampled (FWHM {fwhm:.1f} px); {scale}× drizzle adds little detail',
    'msg.crop_none': '{group}: no area with enough coverage; not cropped',
    'msg.merge_grid': '{group}: merged optical trains are resampled to the pixel grid of {train}',
    'msg.merge_mono_color': '{trains}: mono and colour cameras cannot be merged into one master; kept separate',
    'msg.merge_color_cast': '{trains}: different colour cameras respond differently; the merged master may show a colour cast',
    'cli.lights': 'lights and calibration frames (files or folders, several allowed); types come from the header, file name or folder name',
    'cli.output': 'output folder',
    'cli.light': 'files or folders to treat as lights',
    'cli.bias': 'files or folders to treat as bias (a prepared master is fine)',
    'cli.dark': 'files or folders to treat as darks (a prepared master is fine)',
    'cli.flat': 'files or folders to treat as flats (a prepared master is fine)',
    'cli.flat_dark': 'files or folders to treat as flat-darks',
    'cli.target': "target name used in output file names (default: the lights' OBJECT or folder name)",
    'cli.temp_tolerance': 'temperature tolerance between darks and lights in °C (default 2)',
    'cli.min_coverage': 'crop to the area covered by at least this fraction of frames (default 0.9)',
    'cli.filter_alias': 'map a filter name by hand, e.g. H-alpha=Ha (several allowed)',
    'cli.merge': 'merge these optical trains into one align group, comma separated (repeatable)',
    'cli.cache': 'cache folder (default: .photons_cache in the output folder)',
    'cli.summary': 'Integrated {used}/{total} frames → {output}',
    'cli.group': '  {name}: {used} frames',
    'cli.unknown': 'Files of unknown type, not used: {n} (set them with --light / --dark etc.)',
})

# 0.2：檔案輸入、校正分頁、多組輸出、放大預覽、Recipe
_ZH.update({
    'kind.light': 'Light',
    'kind.dark': 'Dark',
    'kind.bias': 'Bias',
    'kind.flat': 'Flat',
    'kind.flat_dark': 'Flat-dark',
    'kind.unknown': '未知',
    'gui.btn.add_files': '加入檔案',
    'gui.btn.add_files.help': '加入 light 與校正檔（{shortcut}），可以一次多選、分幾次加入；類型自動判斷',
    'gui.menu.add_files': '加入檔案…',
    'gui.menu.load_recipe': '載入 Recipe…',
    'gui.btn.load_recipe': '載入 Recipe…',
    'gui.filetype.images': 'FITS / 相機 RAW',
    'gui.no_project': '尚未加入檔案',
    'gui.empty.hint': '加入檔案開始（{shortcut}）\nlight 與 dark、flat、bias 一起加入，類型與配對自動判斷',
    'gui.status.start': '加入檔案，確認分組與校正配對，然後按「疊圖」',
    'gui.status.reading': '讀取檔案資訊、分組中…',
    'gui.summary_files': '{files} 個檔案',
    'gui.summary2': '{files} 個檔案：Light {lights}、校正檔 {cal}、未知 {unknown}',
    'gui.tab.files': '檔案',
    'gui.files.by_group': '依組顯示',
    'gui.files.all': '全部列表',
    'gui.files.group': '{filter}\u3000{n} 張',
    'gui.files.calibration': '校正檔',
    'gui.files.unused': '沒有使用（{n}）',
    'gui.btn.set_kind': '設定類型',
    'gui.kind.auto': '自動判斷',
    'gui.kind.unknown_hint': '判斷不出類型，請用「設定類型」指定',
    'gui.btn.filters': '濾鏡名稱…',
    'gui.col.kind': '類型',
    'gui.col.filter': '濾鏡',
    'gui.col.exp': '曝光',
    'gui.col.gain': '增益',
    'gui.col.temp': '溫度',
    'gui.col.night': '觀測夜',
    'gui.filters.title': '濾鏡名稱',
    'gui.filters.help': '大小寫與前後空白不同的名稱已經自動歸併。拼法不同但是同一個濾鏡（例如 H-alpha 與 Ha），在右邊選要合併到哪個名稱；設定會記住，下次相同名稱自動套用。',
    'gui.filters.header': 'header 裡的名稱',
    'gui.filters.target': '合併到',
    'gui.filters.auto': '（不合併）',
    'gui.filters.none': '加入的檔案都沒有濾鏡名稱',
    'gui.btn.ok': '確定',
    'gui.btn.cancel': '取消',
    'gui.tab.calibration': '校正',
    'gui.cal.groups': '校正組：條件相同的 light 共用一套校正檔',
    'gui.cal.sets': '所有校正檔',
    'gui.col.cal_group': '校正組（光學系統｜濾鏡｜觀測夜｜曝光｜增益｜offset｜溫度）',
    'gui.col.cal_set': '校正檔',
    'gui.col.source': '來源',
    'gui.col.master': 'master',
    'gui.col.status': '狀態',
    'gui.cal.source.auto': '自動',
    'gui.cal.source.user': '手動',
    'gui.cal.none_short': '—',
    'gui.cal.none_option': '（不使用）',
    'gui.cal.flat_other': '這晚沒有（別晚有，可選）',
    'gui.cal.bias_not_needed': '不需要（有 dark）',
    'gui.cal.select': '選一個校正組，可以改用哪一套 dark、bias、flat',
    'gui.btn.auto': '還原自動',
    'gui.cal.used': '使用中（{n} 個校正組）',
    'gui.cal.empty': '加入檔案後顯示校正配對',
    'gui.cal.summary': '{groups} 個校正組、{sets} 套校正檔',
    'gui.cal.missing_flat': '{n} 個校正組沒有 flat',
    'gui.cal.unused_sets': '{n} 套校正檔沒有用到',
    'gui.btn.show_calibration': '檢視校正配對',
    'gui.slider.temp_tol': 'Dark 溫度容許差距',
    'gui.group.calibration.info': '校正檔與 light 一起加入，依類型與條件自動配對：dark 依相機、增益、offset、曝光、溫度（符合的有好幾組時，優先用溫度最接近、張數最多的）；bias 依相機、增益、offset；flat 依相機、光學系統、濾鏡與同一個觀測夜。配對結果在「校正」分頁，可以逐組改。\n\n別晚的 flat 預設不會自動代用：某晚沒有 flat 時，在「校正」分頁逐組選要不要用別晚的，或打開「沒有 flat 時用最近一晚的」一次套用到所有缺 flat 的組。做好的 master（檔名有 master，或那一套只有一張）直接使用。\n\nDark 已含偏壓，有 dark 時不需要 bias。所有校正都在解馬賽克之前的原始資料上進行。',
    'gui.output.apply_to': '設定套用到',
    'gui.output.all_align': '所有對齊組（預設）',
    'gui.toggle.merge': '合併不同光學系統',
    'gui.output.grid': '對齊到這個光學系統的像素網格',
    'gui.slider.min_coverage': '裁切的覆蓋門檻',
    'gui.output.target': '目標名稱（輸出檔名的開頭，空白＝自動）',
    'gui.output.folder': '輸出資料夾',
    'gui.group.output.info': '每個整合組（光學系統 × 濾鏡）輸出一個 master，例如 M31_Ha.fits、M31_OIII.fits；同一光學系統的各濾鏡對齊到同一張參考 frame，像素完全對齊。另外輸出 *_coverage.fits（每個像素被幾張覆蓋）。\n\n輸出倍率：0.5× 在整合後縮小；2× 使用 Drizzle；1× 可選擇是否 Drizzle。有多個光學系統時，可以每個對齊組分開設定。\n\n裁切：裁到至少這個比例的 frame 覆蓋的範圍，同一對齊組的各濾鏡用同一個範圍。\n\n合併不同光學系統：同一個濾鏡疊成一個 master（重新取樣到選定的網格，只留重疊區）。適合兩套相同器材同時拍；不同彩色相機合併可能偏色。\n\n雙窄帶濾鏡另存 Ha／OIII：彩色相機用雙窄帶濾鏡（Seestar 的 LP、L-eXtreme、L-eNhance、ALP-T 等）時，另存 Ha（紅色）與 OIII（綠、藍）兩個單色 master，與彩色 master 像素對齊，可以直接在 APU Processing 做 HOO 合成；彩色 master 照樣輸出。',
    'gui.metric.outputs': '輸出 master',
    'gui.result.no_filter': '（無濾鏡）',
    'gui.zoom.fit': '適合視窗',
    'gui.qc.group': '{name}：整合 {used}/{total} 張；{drizzle}',
    'gui.result.stretch_note': '預覽為自動拉伸，FITS 檔仍是線性資料；滾輪縮放、拖曳平移、雙擊適合視窗',
    'gui.recipe.title': '載入 Recipe',
    'gui.recipe.active': '目前用的是紀錄裡的設定',
    'gui.recipe.restore': '恢復我的設定',
    'gui.recipe.restore.help': '換回你平常用的設定；加入的檔案和校正配對不變。\n紀錄裡的設定不會存成你的預設，你自己改的項目才會存。',
    'gui.recipe.ask': '要完全重現這次疊圖嗎？\n\n是：加入 recipe 裡的檔案，照當時的分類、校正配對與參考 frame。\n否：只套用設定到目前加入的檔案。',
    'msg.recipe_unreadable': '{name}：無法讀取（{error}）',
    'msg.recipe_schema': '{name} 不是 APU Photons 的 recipe（schema {schema}）',
    'msg.recipe_missing': '找不到 {name}（{path}）',
    'msg.recipe_changed': '{name} 的內容與當時不同',
    'msg.recipe_v1_settings_only': '這是 0.1 的 recipe，只能套用設定',
})

_EN.update({
    'kind.light': 'Light',
    'kind.dark': 'Dark',
    'kind.bias': 'Bias',
    'kind.flat': 'Flat',
    'kind.flat_dark': 'Flat-dark',
    'kind.unknown': 'Unknown',
    'gui.btn.add_files': 'Add Files',
    'gui.btn.add_files.help': 'Add lights and calibration frames ({shortcut}); select many at once or add in several rounds; types are detected automatically',
    'gui.menu.add_files': 'Add Files…',
    'gui.menu.load_recipe': 'Load Recipe…',
    'gui.btn.load_recipe': 'Load Recipe…',
    'gui.filetype.images': 'FITS / camera RAW',
    'gui.no_project': 'No files added',
    'gui.empty.hint': 'Add files to begin ({shortcut})\nAdd lights together with darks, flats and bias; types and matching are automatic',
    'gui.status.start': 'Add files, check the groups and calibration matches, then press Stack',
    'gui.status.reading': 'Reading file info and grouping…',
    'gui.summary_files': '{files} files',
    'gui.summary2': '{files} files: lights {lights}, calibration {cal}, unknown {unknown}',
    'gui.tab.files': 'Files',
    'gui.files.by_group': 'By Group',
    'gui.files.all': 'All Files',
    'gui.files.group': '{filter}  {n} frames',
    'gui.files.calibration': 'Calibration',
    'gui.files.unused': 'Not used ({n})',
    'gui.btn.set_kind': 'Set Type',
    'gui.kind.auto': 'Detect automatically',
    'gui.kind.unknown_hint': 'Type unknown; use Set Type',
    'gui.btn.filters': 'Filter Names…',
    'gui.col.kind': 'Type',
    'gui.col.filter': 'Filter',
    'gui.col.exp': 'Exposure',
    'gui.col.gain': 'Gain',
    'gui.col.temp': 'Temp',
    'gui.col.night': 'Night',
    'gui.filters.title': 'Filter Names',
    'gui.filters.help': 'Names that differ only in case or surrounding spaces are already merged. If two spellings are the same filter (e.g. H-alpha and Ha), choose the name to merge into on the right; this is remembered and applied to the same names next time.',
    'gui.filters.header': 'Name in header',
    'gui.filters.target': 'Merge into',
    'gui.filters.auto': "(don't merge)",
    'gui.filters.none': 'None of the added files have a filter name',
    'gui.btn.ok': 'OK',
    'gui.btn.cancel': 'Cancel',
    'gui.tab.calibration': 'Calibration',
    'gui.cal.groups': 'Calibration groups: lights with the same conditions share one set of calibration frames',
    'gui.cal.sets': 'All calibration frames',
    'gui.col.cal_group': 'Group (optical train | filter | night | exposure | gain | offset | temp)',
    'gui.col.cal_set': 'Calibration',
    'gui.col.source': 'Source',
    'gui.col.master': 'Master',
    'gui.col.status': 'Status',
    'gui.cal.source.auto': 'Auto',
    'gui.cal.source.user': 'Manual',
    'gui.cal.none_short': '—',
    'gui.cal.none_option': '(none)',
    'gui.cal.flat_other': 'None this night (other nights available)',
    'gui.cal.bias_not_needed': 'Not needed (dark)',
    'gui.cal.select': 'Select a group to change which dark, bias and flat it uses',
    'gui.btn.auto': 'Back To Auto',
    'gui.cal.used': 'In use (groups: {n})',
    'gui.cal.empty': 'Calibration matches appear after adding files',
    'gui.cal.summary': 'Calibration groups: {groups} · sets: {sets}',
    'gui.cal.missing_flat': 'Groups without a flat: {n}',
    'gui.cal.unused_sets': '{n} calibration sets are not used',
    'gui.btn.show_calibration': 'Show Calibration Matches',
    'gui.slider.temp_tol': 'Dark Temperature Tolerance',
    'gui.group.calibration.info': 'Add calibration frames together with the lights; they are matched by type and conditions: darks by camera, gain, offset, exposure and temperature (when several sets fit, the closest temperature with the most frames wins); bias by camera, gain and offset; flats by camera, optical train, filter and the same night. The matches are in the Calibration tab and can be changed per group.\n\nBy default flats from another night are not used automatically: when a night has no flat, choose per group in the Calibration tab, or turn on Use Nearest Night\'s Flat for every group without one. Prepared masters ("master" in the name, or the only frame of its set) are used as is.\n\nDarks include the bias, so bias is not needed with darks. All calibration happens on the raw CFA data, before debayering.',
    'gui.output.apply_to': 'Settings apply to',
    'gui.output.all_align': 'All align groups (default)',
    'gui.toggle.merge': 'Merge Optical Trains',
    'gui.output.grid': "Resample to this optical train's pixel grid",
    'gui.slider.min_coverage': 'Crop Coverage Threshold',
    'gui.output.target': 'Target name (start of the output names; blank = automatic)',
    'gui.output.folder': 'Output Folder',
    'gui.group.output.info': 'Each integration group (optical train × filter) produces one master, e.g. M31_Ha.fits and M31_OIII.fits; all filters of one optical train are registered to the same reference frame and are pixel aligned. A *_coverage.fits (frames per pixel) is written too.\n\nOutput scale: 0.5× downsamples after integration; 2× uses Drizzle; at 1× Drizzle is optional. With several optical trains, each align group can have its own settings.\n\nCrop: to the area covered by at least this fraction of frames; all filters of an align group use the same area.\n\nMerge optical trains: one master per filter (resampled to the chosen grid, overlap only). Meant for two identical rigs shooting together; different colour cameras may show a colour cast.\n\nSave Ha / OIII for dual-band filters: with a colour camera and a dual-band filter (Seestar LP, L-eXtreme, L-eNhance, ALP-T, …), two mono masters are saved as well, Ha (red) and OIII (green and blue), pixel aligned with the colour master and ready for HOO in APU Processing; the colour master is still written.',
    'gui.metric.outputs': 'Masters',
    'gui.result.no_filter': '(no filter)',
    'gui.zoom.fit': 'Fit',
    'gui.qc.group': '{name}: integrated {used}/{total}; {drizzle}',
    'gui.result.stretch_note': 'Preview is auto-stretched; the FITS stays linear. Scroll to zoom, drag to pan, double-click to fit',
    'gui.recipe.title': 'Load Recipe',
    'gui.recipe.active': 'Using recipe settings',
    'gui.recipe.restore': 'Restore My Settings',
    'gui.recipe.restore.help': 'Go back to your usual settings; files and calibration matches stay as they are.\nRecipe settings are not saved as your defaults. Only the options you change yourself are.',
    'gui.recipe.ask': "Reproduce this stack exactly?\n\nYes: add the recipe's files and use its types, calibration matches and reference frames.\nNo: only apply its settings to the files added now.",
    'msg.recipe_unreadable': '{name}: could not be read ({error})',
    'msg.recipe_schema': '{name} is not an APU Photons recipe (schema {schema})',
    'msg.recipe_missing': '{name} not found ({path})',
    'msg.recipe_changed': '{name} has changed since then',
    'msg.recipe_v1_settings_only': 'This is a 0.1 recipe; only its settings can be applied',
})

_ZH.update({
    'msg.reg.scale': '縮放倍率 {scale:.3f} 不合理（同一套器材應該接近 1），可能不是星點影像或配錯星',
})
_EN.update({
    'msg.reg.scale': 'implausible scale {scale:.3f} (should be close to 1 for the same rig); not a star image, or stars mismatched',
})

# 沒有 flat 的觀測夜改用最近一晚的
_ZH.update({
    'gui.toggle.flat_any_night': '沒有 flat 時用最近一晚的',
    'msg.group_flat_other_night': '{group}（{n} 張）：這晚沒有 flat，改用 {night} 的 {set}',
    'cli.flat_any_night': '某晚沒有 flat 時，改用日期最近那晚的 flat（預設不用，提醒後由你選）',
})
_EN.update({
    'gui.toggle.flat_any_night': "Use Nearest Night's Flat",
    'msg.group_flat_other_night': '{group} ({n} frames): no flat for this night; using {set} from {night}',
    'cli.flat_any_night': 'when a night has no flat, use the flat from the nearest night (by default it is only suggested)',
})

# 校正檔：flat-dark 的選擇、手動指定、沒用到的原因
_ZH.update({
    'msg.calib_group_flat_sub': '  flat 扣除：{sub}',
    'msg.unused.no_light_filter': '沒有 {filter} 濾鏡的 light',
    'msg.unused.other_night': '同濾鏡的 light 不是 {night} 這晚拍的（可以在校正分頁手動選用，或打開「沒有 flat 時用最近一晚的」）',
    'msg.unused.temp': '溫度與 light 相差超過容許差距',
    'msg.unused.no_exposure': '沒有 {exp} 秒的 light，也沒有要用的 {exp} 秒 flat',
    'gui.col.flat_sub': 'Flat 扣除',
    'gui.cal.flat_sub': 'Flat 扣除',
    'gui.cal.flat_sub_master': '（做好的 master flat，不再扣）',
    'gui.cal.manual': '手動指定',
    'gui.btn.assign': '指定校正檔…',
    'gui.assign.title': '指定校正檔',
    'gui.assign.help': '這 {n} 張 light 改用下面選的校正檔（優先於自動配對）；選「自動」的項目照自動配對。'
                       '指定內容相同的 light 會自成一個校正組，可以在校正分頁再看到。',
    'gui.assign.auto': '（自動）',
    'gui.assign.clear': '取消指定',
    'gui.assign.no_lights': '請先在清單裡選取要指定的 light',
})
_EN.update({
    'msg.calib_group_flat_sub': '  flat minus: {sub}',
    'msg.unused.no_light_filter': 'no lights with the {filter} filter',
    'msg.unused.other_night': 'the lights with this filter were not taken on {night} (choose it by hand in the Calibration tab, or turn on Use Nearest Night\'s Flat)',
    'msg.unused.temp': 'temperature differs from the lights by more than the tolerance',
    'msg.unused.no_exposure': 'no {exp} s lights and no {exp} s flats in use',
    'gui.col.flat_sub': 'Flat Minus',
    'gui.cal.flat_sub': 'Flat minus',
    'gui.cal.flat_sub_master': '(prepared master flat; nothing subtracted)',
    'gui.cal.manual': 'Manual',
    'gui.btn.assign': 'Assign Calibration…',
    'gui.assign.title': 'Assign Calibration',
    'gui.assign.help': 'These {n} lights use the calibration chosen below (before automatic matching); items left on '
                       'Auto are matched automatically. Lights with the same assignment form their own calibration '
                       'group, shown in the Calibration tab.',
    'gui.assign.auto': '(auto)',
    'gui.assign.clear': 'Clear Assignment',
    'gui.assign.no_lights': 'Select the lights to assign in the list first',
})

# 壞 frame 不拖垮整個 master
_ZH.update({
    'reason.bad_weight': '權重算不出來',
    'msg.bad_weight': '{name}: 權重算不出來（雜訊或星點大小異常，可能是對齊錯誤），不使用',
    'msg.reg.overlap': '與參考 frame 只重疊 {pct:.0f}%，對齊結果不可信',
    'msg.group_no_data': '{group}：整合結果沒有任何有效像素，不輸出（請檢查這組的 frame 與對齊）',
})
_EN.update({
    'reason.bad_weight': 'Weight could not be computed',
    'msg.bad_weight': '{name}: weight could not be computed (abnormal noise or star size, possibly a bad registration); not used',
    'msg.reg.overlap': 'only {pct:.0f}% overlap with the reference frame; registration is not trustworthy',
    'msg.group_no_data': '{group}: the integration has no valid pixels; no output (check the frames and registration of this group)',
})

# 已經疊好的成品（Seestar 的 Stacked_*.fit 等）
_ZH.update({
    'reason.stacked': '已經疊好的成品',
    'msg.stacked_skipped': '略過 {n} 個已經疊好的影像（{names}）：Seestar 的 Stacked_ 檔或其他軟體疊好的成品，不再疊一次',
})
_EN.update({
    'reason.stacked': 'Already stacked',
    'msg.stacked_skipped': 'skipped {n} already stacked images ({names}): Seestar Stacked_ files or other finished stacks '
                           'are not stacked again',
})

# 結果裡的建議：可疑的片怎麼處理、Drizzle、裁切
_ZH.update({
    'msg.advice.sky': '{group}：{n} 張大片被剔除（背景梯度或天光變化，例如天亮、月光）：{files}。'
                      '建議打開「局部正規化」再疊一次；還是很多的話排除這些片',
    'msg.advice.sky_local': '{group}：{n} 張開了局部正規化還是大片被剔除（天光變化太大）：{files}。'
                            '建議排除這些片（在檔案分頁選取後移除，或在 APU Pick 淘汰）',
    'msg.advice.cloud': '{group}：{n} 張星點明顯變暗（可能是雲或霧）：{files}。權重已自動降低，建議排除這些片',
    'msg.advice.trail': '{group}：{n} 張有衛星或飛機軌跡，已經剔除，不用處理：{files}',
    'msg.advice.suspicious': '{group}：{n} 張剔除像素特別多（可能有衛星、飛機或雲）：{files}',
    'msg.advice.drizzle_osc': '{group}：{n} 張、每張之間有位移，適合 Drizzle；彩色相機也可以試 Drizzle 1×（不解馬賽克）',
    'msg.advice.crop': '{group}：每張之間位移大，裁切後只剩原本的 {pct:.0f}%（至少 {cov:.0f}% 的張數涵蓋的範圍）；'
                       '想保留更大的範圍可以調低「裁切的覆蓋門檻」，邊緣的雜訊會比較高',
})
_EN.update({
    'msg.advice.sky': '{group}: {n} frames have large rejected areas (background gradient or changing sky, e.g. dawn '
                      'or moonlight): {files}. Try stacking again with Local Normalization; if many remain, exclude '
                      'these frames',
    'msg.advice.sky_local': '{group}: {n} frames still have large rejected areas with Local Normalization (the sky '
                            'changed too much): {files}. Exclude them (remove them in the Files tab, or reject them '
                            'in APU Pick)',
    'msg.advice.cloud': '{group}: {n} frames have much fainter stars (cloud or haze?): {files}. Their weight is '
                        'already lowered; excluding them is recommended',
    'msg.advice.trail': '{group}: {n} frames have satellite or plane trails, already rejected; nothing to do: {files}',
    'msg.advice.suspicious': '{group}: {n} frames have many rejected pixels (satellite, plane or cloud?): {files}',
    'msg.advice.drizzle_osc': '{group}: {n} frames with shifts between them, suitable for Drizzle; on a colour camera '
                              'Drizzle 1× (no debayering) is also worth a try',
    'msg.advice.crop': '{group}: the frames shift a lot, so the crop keeps only {pct:.0f}% of the frame (the area '
                       'covered by at least {cov:.0f}% of the frames); lower the Crop Coverage Threshold to keep more, '
                       'with noisier edges',
})

# 雙窄帶濾鏡另存 Ha／OIII
_ZH.update({
    'gui.toggle.dual_band': '雙窄帶濾鏡另存 Ha／OIII',
    'cli.no_dual_band': '彩色相機＋雙窄帶濾鏡（Seestar 的 LP 等）時，不另存 Ha、OIII 兩個單色 master',
    'msg.dual_band_output': '雙窄帶：另存 {channel} {name}',
    'msg.advice.dual_band': '{group}：雙窄帶濾鏡，另存了 Ha 與 OIII 兩個單色 master（{files}），可以在 APU Processing 做 HOO 合成',
})
_EN.update({
    'gui.toggle.dual_band': 'Save Ha / OIII For Dual-Band Filters',
    'cli.no_dual_band': 'with a colour camera and a dual-band filter (e.g. Seestar LP), do not also save Ha and OIII '
                        'mono masters',
    'msg.dual_band_output': 'Dual-band: saved {channel} {name}',
    'msg.advice.dual_band': '{group}: dual-band filter; Ha and OIII mono masters were saved too ({files}), ready for '
                            'HOO in APU Processing',
})

# local normalization
_ZH.update({
    'gui.toggle.local_norm': '局部正規化',
    'cli.local_norm': '局部正規化：每張的大尺度背景對齊到參考 frame（各張光害梯度不同時用；預設用全域正規化）',
    'msg.local_norm': '{group}：局部正規化 {n} 張（對齊到 {ref} 的背景）',
    'msg.local_norm_failed': '{group}：{n} 張與參考重疊太少，改用全域正規化（{names}）',
})
_EN.update({
    'gui.toggle.local_norm': 'Local Normalization',
    'cli.local_norm': "local normalization: match each frame's large-scale background to the reference frame "
                      "(for gradients that differ between frames; global normalization by default)",
    'msg.local_norm': '{group}: {n} frames locally normalized (to the background of {ref})',
    'msg.local_norm_failed': '{group}: {n} frames overlap the reference too little; using global normalization ({names})',
})

# 快取管理與磁碟空間檢查
_ZH.update({
    'gui.btn.clear_cache': '清除快取',
    'gui.cache.size': '快取 {size}',
    'gui.cache.empty': '沒有快取',
    'gui.cache.info': '快取放校正後的 frame 與 master 校正檔，下次疊同一批資料時不用重算。'
                      '清除不會動到輸出的成品，只是下次要重新校正。',
    'gui.cache.confirm': '要清除這個輸出資料夾的快取（{size}）嗎？\n輸出的成品不會被刪除；下次疊圖要重新校正。',
    'gui.cache.cleared': '已清除快取，釋放 {size}',
    'cli.clear_cache': '清除輸出資料夾的快取（校正後的 frame、master 校正檔、工作檔）',
    'cli.clear_cache_need': '要給 -o 輸出資料夾 或 --cache 快取資料夾',
    'msg.disk_full': '磁碟空間不足：{what}需要 {need}，{folder} 所在的磁碟只剩 {free}。'
                     '請清除快取、清出空間，或改用其他磁碟的輸出資料夾',
    'msg.space.masters': '建立 master 校正檔的暫存檔',
    'msg.space.calibrated': '校正後的 frame',
    'msg.space.integrate': '整合的工作檔',
    'msg.space.drizzle': 'Drizzle 的工作檔',
})
_EN.update({
    'gui.btn.clear_cache': 'Clear Cache',
    'gui.cache.size': 'Cache {size}',
    'gui.cache.empty': 'No cache',
    'gui.cache.info': 'The cache holds calibrated frames and master calibration files, so stacking the same data '
                      'again skips that work. Clearing it leaves your outputs alone; the next run calibrates again.',
    'gui.cache.confirm': 'Clear the cache of this output folder ({size})?\nYour outputs are kept; '
                         'the next run will calibrate again.',
    'gui.cache.cleared': 'Cache cleared, {size} freed',
    'cli.clear_cache': "clear the output folder's cache (calibrated frames, master calibration files, work files)",
    'cli.clear_cache_need': 'give -o OUTPUT or --cache CACHE',
    'msg.disk_full': 'Not enough disk space: {what} need {need}, but the disk holding {folder} has only {free} free. '
                     'Clear the cache, free some space, or use an output folder on another disk',
    'msg.space.masters': 'the temporary files for building master calibration files',
    'msg.space.calibrated': 'the calibrated frames',
    'msg.space.integrate': 'the integration work files',
    'msg.space.drizzle': 'the Drizzle work files',
})

# 新版本提醒（文字與 APU Processing 相同）
_ZH.update({
    'gui.menu.help': '輔助說明',
    'gui.menu.check_updates': '開啟時檢查新版本',
    'gui.menu.releases': '下載頁面',
    'gui.version.help': '按一下：設定要不要在開啟時檢查新版本、開啟下載頁面',
    'gui.update.badge': '↓ 新版 v{version}',
    'gui.update.help': '有新版本 {version}（目前是 {current}）。按一下用瀏覽器下載：{file}\n'
                       '只會連到 GitHub 查版本，一天最多一次；不想檢查可以按一下版號關掉。',
    'gui.update.page': '下載頁面',
})
_EN.update({
    'gui.menu.help': 'Help',
    'gui.menu.check_updates': 'Check for New Versions at Startup',
    'gui.menu.releases': 'Download Page',
    'gui.version.help': 'Click to choose whether to check for new versions at startup, or to open the download page',
    'gui.update.badge': '↓ New v{version}',
    'gui.update.help': 'Version {version} is available (you have {current}). Click to download it in your browser: '
                       '{file}\nOnly GitHub is contacted, at most once a day; click the version number to turn this off.',
    'gui.update.page': 'download page',
})

# 0.3：內插限幅、畸變修正
_ZH.update({
    'gui.toggle.distortion': '畸變修正',
    'gui.toggle.clamp': '抑制亮星暗環',
    'cli.distortion': '對齊時加畸變修正（廣角鏡頭、各張位移很大、合併不同器材時用；預設只用相似變換）',
    'cli.no_clamp': '不做內插限幅（預設會去掉亮星旁的暗環；0.2 以前沒有這一步）',
    'msg.distortion': '{group}：畸變修正 {n}／{total} 張（最大修正 {max:.1f} px）',
})
_EN.update({
    'gui.toggle.distortion': 'Distortion Correction',
    'gui.toggle.clamp': 'Suppress Dark Rings',
    'cli.distortion': 'correct lens distortion when registering (for wide lenses, large offsets between frames, or '
                      'merged optical trains; a similarity transform alone by default)',
    'cli.no_clamp': 'do not clamp the interpolation (by default dark rings around bright stars are removed; '
                    'versions before 0.3 did not do this)',
    'msg.distortion': '{group}: distortion corrected on {n} of {total} frames (largest correction {max:.1f} px)',
})

# 0.5：右側每個選項的滑鼠停留說明（做什麼、調太多或太少的反效果；同 APU Astro Studio 的 tips）
_ZH.update({
    'gui.tip.temp_tol': 'Dark 與 light 的感光元件溫度差在這個範圍內才配對。冷卻相機用 ±1～2°C；'
                        '沒有冷卻的單眼相機溫度變化大，可以放寬。符合的有好幾組時，優先用溫度最接近、張數最多的。\n'
                        '反效果：太小會找不到 dark（跳過並在結果提醒）；太大會配到溫差大的 dark，熱噪聲扣不乾淨。',
    'gui.tip.split_nights': '依拍攝時間分成不同觀測夜，每晚配自己的 flat（每次拆裝器材，灰塵與暗角都會變）。\n'
                            '注意：關掉時所有晚上當成同一晚，只適合器材整段時間都沒拆過。',
    'gui.tip.flat_any_night': '某晚沒有 flat 時，自動借用時間最近那晚的 flat。\n'
                              '反效果：那幾晚之間拆裝或轉過相機的話，灰塵圈與暗角對不上，成品會留下甜甜圈或暗角。',
    'gui.tip.rejection': '同一個位置跟其他張差太多的值要怎麼處理。\n'
                         'Winsorized（建議）：衛星、飛機、熱像素都會去掉，雜訊也低。Sigma：傳統的反覆剔除。\n'
                         '平均：不剔除，衛星軌跡會留下。中位數：最穩，但雜訊約多 25%。',
    'gui.tip.low': '比其他張暗多少 σ 以上就剔除（冷像素、暗的瑕疵）。預設 4。\n'
                   '反效果：太小會連正常的雜訊一起剔除，成品雜訊變多；太大時暗點會留下來。',
    'gui.tip.high': '比其他張亮多少 σ 以上就剔除（衛星、飛機、熱像素、宇宙射線）。預設 3。\n'
                    '反效果：太小會剔除太多正常的值，雜訊變多；太大時衛星軌跡會殘留。',
    'gui.tip.weights': '依每張的 SNR 與星點大小給權重，清晰、沒雲的片貢獻比較多。\n'
                       '注意：關掉時每張一樣重；有幾張明顯比較差時，開著星點比較細。',
    'gui.tip.local_norm': '把每張的大尺度背景（光害梯度）對齊到參考 frame，剔除才不會把梯度差當成離群值。'
                          '多晚拍攝、目標高度變化大時用。\n'
                          '注意：比較慢；成品保留參考 frame 的梯度，後製還是要去光害；過雲的片救不了。',
    'gui.tip.distortion': '對齊時另外修正鏡頭畸變。廣角鏡頭、沒有追蹤或漂移很大、合併不同器材時用。\n'
                          '注意：一般望遠鏡用不到，開了只是比較慢。',
    'gui.tip.clamp': '去掉亮星旁邊因為內插產生的暗環（預設開）。\n注意：關掉時亮星周圍可能出現一圈黑邊。',
    'gui.tip.apply_to': '有多個光學系統時，下面的輸出設定可以每個對齊組分開設；選「所有對齊組」一次套用全部。',
    'gui.tip.scale': '0.5×：整合後縮小一半，檔案小、雜訊看起來比較少。1×：原本的解析度。2×：用 Drizzle 放大兩倍。\n'
                     '注意：2× 需要很多張（20 張以上，越多越好）而且要有 dither，不然會有格紋和空洞；檔案是 4 倍大。',
    'gui.tip.drizzle': '1× 時用 Drizzle 取代一般疊圖。彩色相機直接把每個像素放到自己的顏色，不用解馬賽克。\n'
                       '注意：需要 20 張以上與 dither，張數不夠會有格紋。一般疊圖會另存成 *_stack.fits。',
    'gui.tip.pixfrac': '每個像素投到輸出時縮成多大。小一點比較銳利。\n'
                       '反效果：太小（尤其張數或 dither 不夠時）會出現格紋與空洞、雜訊變多；1.0 最平滑但比較模糊。',
    'gui.tip.fill_holes': 'Drizzle 時沒有任何資料的零星像素，用周圍的值補上。\n注意：關掉時這些像素是 0，後製會看到黑點。',
    'gui.tip.crop': '裁到夠多 frame 都有覆蓋的範圍，去掉邊緣只有少數幾張、雜訊很高的部分。\n'
                    '注意：關掉時保留整個範圍，邊緣比較吵，後製去光害時容易被帶偏。',
    'gui.tip.min_coverage': '裁切時，至少要有這個比例的 frame 覆蓋才保留。\n'
                            '反效果：太高裁得多（畫面變小）；太低會留下雜訊高的邊緣。',
    'gui.tip.merge': '不同光學系統拍的同一個濾鏡疊成一個 master（重新取樣到選定的網格，只留重疊區）。'
                     '適合兩套相同器材同時拍。\n反效果：不同相機或焦長差很多時，可能偏色、星點變大。',
    'gui.tip.grid': '合併時以哪一套器材的像素大小與方向為準。通常選解析度最好（每像素角度最小）的那套。',
    'gui.tip.dual_band': '彩色相機用雙窄帶濾鏡時，另存 Ha（紅）與 OIII（綠、藍）兩個單色 master，可以直接做 HOO 合成；'
                         '彩色 master 照樣輸出。\n注意：只對認得出是雙窄帶的濾鏡名稱有作用（例如 L-eXtreme、Seestar 的 LP）。',
    'gui.tip.bits': '32-bit 浮點（建議）：完整保留疊圖的精度，給後製用。16-bit：檔案小一半，給不支援浮點的軟體。\n'
                    '反效果：16-bit 暗部的層次變少，用力拉伸時可能出現色階斷層。',
    'gui.tip.target': '輸出檔名的開頭，例如 M42 → M42_Ha.fits。空白時自動用 light 的 OBJECT 或資料夾名稱。',
    'gui.tip.gpu': '有 NVIDIA 顯示卡時，整合與 Drizzle 在顯示卡上做，通常快 5～30 倍，結果與 CPU 相同。\n'
                   '注意：顯示卡記憶體不夠時會自動分段處理。',
    'gui.tip.workers': '校正與找星同時處理幾張。預設是核心數減 1。\n反效果：太多會吃光記憶體、電腦變很慢；太少比較慢。',
    'gui.tip.memory': '整合時每次處理多少資料。越大越快。\n反效果：超過實體記憶體會用到硬碟，反而非常慢，甚至當掉。',
    'gui.tip.trial': '按「試跑」時抽樣幾張，先確認設定與結果。\n注意：張數少時剔除與加權不準，成品只能看大概。',
})
_EN.update({
    'gui.tip.temp_tol': 'Darks are matched only when the sensor temperature is within this range of the lights. '
                        'Use ±1–2 °C for cooled cameras; widen it for uncooled DSLRs. When several sets fit, the '
                        'closest temperature with the most frames wins.\n'
                        'Side effect: too small finds no dark (skipped and noted in the result); too large uses '
                        'darks at a different temperature and leaves thermal noise.',
    'gui.tip.split_nights': 'Splits the lights into nights by capture time so each night gets its own flats '
                            '(dust and vignetting change whenever the rig is taken down).\n'
                            'Note: off treats every night as one; only for a rig that was never taken down.',
    'gui.tip.flat_any_night': "When a night has no flats, borrow the nearest night's flats.\n"
                              'Side effect: if the camera was moved or rotated in between, dust donuts and '
                              'vignetting will not match and stay in the result.',
    'gui.tip.rejection': 'What to do with values that differ too much from the other frames at the same spot.\n'
                         'Winsorized (recommended): removes satellites, planes and hot pixels with low noise. '
                         'Sigma: classic iterative clipping.\n'
                         'Average: no rejection, satellite trails stay. Median: most robust, about 25% more noise.',
    'gui.tip.low': 'Rejects values more than this many σ darker than the others (cold pixels, dark defects). '
                   'Default 4.\nSide effect: too low also rejects normal noise and adds noise; too high keeps '
                   'dark specks.',
    'gui.tip.high': 'Rejects values more than this many σ brighter than the others (satellites, planes, hot '
                    'pixels, cosmic rays). Default 3.\nSide effect: too low rejects good values and adds noise; '
                    'too high leaves satellite trails.',
    'gui.tip.weights': 'Weights each frame by its SNR and star size, so sharp, clear frames count more.\n'
                       'Note: off gives every frame the same weight; with a few clearly worse frames, stars are '
                       'smaller with it on.',
    'gui.tip.local_norm': "Matches each frame's large-scale background (light-pollution gradient) to the "
                          'reference frame so rejection does not mistake gradient differences for outliers. Use '
                          'for several nights or large changes in altitude.\n'
                          "Note: slower; the result keeps the reference frame's gradient for post-processing; "
                          'cannot rescue cloudy frames.',
    'gui.tip.distortion': 'Also corrects lens distortion when registering. For wide lenses, untracked or '
                          'drifting frames, or merged rigs.\nNote: telescopes rarely need it; it only makes '
                          'registration slower.',
    'gui.tip.clamp': 'Removes the dark rings that interpolation leaves next to bright stars (on by default).\n'
                     'Note: off may leave a dark edge around bright stars.',
    'gui.tip.apply_to': 'With several optical trains, the output settings below can differ per align group; '
                        '"All align groups" applies them to every group.',
    'gui.tip.scale': '0.5×: downsample after integration; smaller files, noise looks lower. 1×: native '
                     'resolution. 2×: Drizzle at twice the size.\nNote: 2× needs many frames (20+, the more the '
                     'better) with dither, or you get grid patterns and holes; files are 4× larger.',
    'gui.tip.drizzle': 'At 1×, Drizzle replaces normal stacking. On colour cameras each pixel goes straight to '
                       'its own colour, without debayering.\nNote: needs 20+ frames with dither, or grid patterns '
                       'appear. The normal stack is saved as *_stack.fits.',
    'gui.tip.pixfrac': 'How much each pixel shrinks when dropped onto the output. Smaller is sharper.\n'
                       'Side effect: too small (especially with few frames or little dither) gives grid patterns, '
                       'holes and more noise; 1.0 is smoothest but softer.',
    'gui.tip.fill_holes': 'Fills isolated Drizzle pixels that received no data from their neighbours.\n'
                          'Note: off leaves them at 0, which shows as black dots later.',
    'gui.tip.crop': 'Crops to the area covered by enough frames, removing noisy edges covered by only a few.\n'
                    'Note: off keeps everything; edges are noisier and can mislead gradient removal.',
    'gui.tip.min_coverage': 'When cropping, keep only areas covered by at least this fraction of frames.\n'
                            'Side effect: too high crops more; too low keeps noisy edges.',
    'gui.tip.merge': 'Stacks the same filter from different optical trains into one master (resampled to the '
                     'chosen grid, overlap only). Meant for two identical rigs shooting together.\n'
                     'Side effect: different cameras or focal lengths may give a colour cast or larger stars.',
    'gui.tip.grid': "Which rig's pixel size and orientation the merge uses. Usually the one with the finest "
                    'pixel scale.',
    'gui.tip.dual_band': 'With a colour camera and a dual-band filter, also saves Ha (red) and OIII (green, '
                         'blue) mono masters for HOO; the colour master is still written.\n'
                         'Note: only for filter names recognised as dual-band (e.g. L-eXtreme, Seestar LP).',
    'gui.tip.bits': '32-bit float (recommended): keeps the full precision of the stack for post-processing. '
                    '16-bit: half the size, for software without float support.\n'
                    'Side effect: 16-bit has fewer levels in the shadows and may band when stretched hard.',
    'gui.tip.target': 'Start of the output file names, e.g. M42 → M42_Ha.fits. Blank uses the OBJECT of the '
                      'lights or the folder name.',
    'gui.tip.gpu': 'With an NVIDIA card, integration and Drizzle run on the GPU, usually 5–30× faster with the '
                   'same result as the CPU.\nNote: work is split automatically when GPU memory runs short.',
    'gui.tip.workers': 'How many frames are calibrated and measured at once. Default: cores − 1.\n'
                       'Side effect: too many can use up memory and slow the computer down; too few is slower.',
    'gui.tip.memory': 'How much data integration handles at a time. Larger is faster.\n'
                      'Side effect: more than the physical memory spills to disk, which is far slower or may '
                      'crash.',
    'gui.tip.trial': 'How many frames Trial samples to check the settings.\n'
                     'Note: with few frames rejection and weights are rough; judge the result only roughly.',
})

_CATALOG = {"zh": _ZH, "en": _EN}
