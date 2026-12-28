# APU Photons — Technical Specification (v0.2)

> Astrophotography Photons Utility
> 工作流：**APU Pick → APU Photons → APU Processing**（APU Astro 系列；後製軟體原名 APU Astro，2026-10 改名）
> Pick the frames. Collect the photons. Process the image.

本文件依據 2026-09-28 Claude 與 ChatGPT 的三輪審查整理出 MVP（0.1），2026-10-01 依試跑後的討論定案 0.2。
範圍為處理流程、資料結構與 0.2 的介面決定；0.2 的決策理由見 §10。

---

## 1. 產品定位與原則

| 原則 | 說明 |
|---|---|
| 不做另一個 PixInsight | 讓「挑好的幾百張 → 丟進去 → 得到可靠 Master」變簡單 |
| 提醒但不阻擋 | 條件不足（沒 calibration、drizzle 張數不夠）時顯示警告，仍允許執行 |
| 自動判斷，讓使用者決定 | 分類、配對、門檻都先自動處理並顯示結果，使用者可以改；不確定時不靜默套用 |
| 原始檔唯讀 | 永不改寫使用者的 light / calibration FITS |
| 可重現 | 每次輸出附帶 recipe，可重新載入並得到相同結果 |
| 不鎖定 | Pick 的輸出格式公開、可被其他軟體讀取 |

### 1.1 Pick 與 Photons 的分工（核心架構決定）

- **APU Pick**：frame 層級的決策 —「這張要不要留？」輸出原始品質指標。
- **APU Photons**：pixel 層級的決策 — 權重、正規化、剔除、整合。
- Pick 分數 **≠** 疊圖權重。Pick 只做 gate（篩選）；權重由 Photons 以物理量計算。

---

## 2. 範圍

### MVP（0.1，`v0.1.0` 已發布）
- CFA-aware calibration（Bias / Dark / Flat / Flat-dark），皆為 optional
- Cosmetic correction（熱／冷像素）
- 星點偵測 + registration（similarity），含中天翻轉
- 自動參考 frame 選擇（可手動覆寫）
- 全域 normalization（scale + offset）
- 權重計算（物理量為主，Pick 為輔）
- Pixel-level rejection（sigma clip / winsorized sigma clip）
- 標準疊圖（Average / Median / 加權平均）
- CFA (Bayer) Drizzle 1× / 2×
- Downsample 0.5×
- Multi-session：依觀測夜分 session
- 32-bit float 內部流程、分塊串流整合；CPU 多行程與 NVIDIA GPU
- QC 摘要 + Preview（小樣本試跑）
- Recipe / Log 輸出
- 讀取 APU Pick sidecar
- 暗房風格 GUI（繁中／英文）、Windows 與 macOS 打包

### 0.2（2026-10-01 定案）
1. **輸入改成檔案**：light 與校正檔一起加入，自動分類（§3 Stage 0）
2. **多組資料**：光學系統／整合組／校正組三種分組，濾鏡名稱歸併（§3.1）
3. **校正檔自動配對**：可手動修改，支援做好的 master（§3 Stage 1）
4. **合併不同光學系統**（可選）：同濾鏡疊成一個 master（§3.1.3，原列 V2）
5. **預覽放大**（§6.5）
6. **自動裁切改版**與覆蓋率圖（§3 Stage 8）
7. **載入 Recipe**（MVP 遺留項目，§7.2）

追加（2026-10-09，APU Astro 整合版測試後的建議，§10.5）：

8. **壞 frame 不拖垮整個 master**：權重算不出來的排除、對齊後檢查重疊、整合結果沒有有效像素時不輸出（§3 Stage 3、5、6）
9. **建 master 校正檔改用 GPU／多行程**，找熱像素的中位數濾波也上 GPU（§3 Stage 1）
10. **Stage 4 的背景位置在校正與找星時順便算**（工作行程裡，不再對齊後一張一張讀檔）
11. **Local normalization**（選用，預設仍是全域；原列 V1，§3 Stage 4）

### 0.3（2026-11-14，§10.9、§10.10）
- 磁碟管理：暫存檔放快取、清除快取、磁碟空間檢查
- 新版本提醒
- 內插限幅（預設開）、畸變修正（選用）
- Drizzle 加速、參考 frame 用路徑比對、16-bit 輸出記錄縮放
- ruff、打包鎖版本、push 時跑測試

### V1
- ~~Local normalization~~：0.2 做了（選用，§3 Stage 4）
- 3× Drizzle（僅在欠取樣時開放）
- 更多 rejection 演算法（linear fit clipping、ESD 等）
- 進階權重模型
- Channel Separation（RGB → R/G/B；彩色相機＋雙窄帶濾鏡的 Ha/OIII 已在 0.2 做了，§3 Stage 8）
- Dark scaling 進階選項
- 跨專案的校正檔庫

### V2
- 不同光學系統之間的 master 對齊輸出（目前交給 APU Processing）
- Mosaic

### 暫不做
- 自創 calibration 演算法
- 非星點式對齊（行星、月面）
- 後製（屬於 APU Processing）：RGB / HOO / SHO 合成、去梯度、拉伸

---

## 3. Processing Pipeline

```
Stage 0 Ingest（分類、分組）
Stage 1 Master Calibration（自動配對）
Stage 2 Calibrate + Cosmetic
Stage 3 Star Detection + Registration（每個對齊組一張參考）
Stage 4 Normalize（整合組內）
Stage 5 Weight（整合組內）
Stage 6 Integrate (+ rejection metadata)
Stage 7 Drizzle (optional，對齊組統一設定)
Stage 8 Post / Output（對齊組共用裁切範圍）
```

每個 Stage 是**純函數**：輸入 Frame 狀態 + 參數 → 輸出新欄位。結果以 cache key 快取，修改某個參數只重跑其下游 Stage。

### 3.1 分組模型（0.2）

| 分組 | 作用 | 由什麼決定 |
|---|---|---|
| **光學系統** | 同一套相機＋光學；資料的基本單位 | 相機（`INSTRUME`、像素大小 `XPIXSZ`、尺寸、Bayer 排列）＋焦距 `FOCALLEN` |
| **對齊組** | 組內所有 frame 對齊到同一張參考 frame，各 master 像素完全對齊；drizzle、downsample、裁切統一設定 | 預設＝一個光學系統；可選合併多個光學系統（§3.1.3） |
| **整合組** | 平均在一起、輸出一個 master | 對齊組 × 濾鏡（歸併後，§3.1.2） |
| **校正組** | 共用同一套 dark / bias / flat / flat-dark | 依 Stage 1 的配對條件 |
| Session（觀測夜） | flat 配對與 QC 的時間單位 | 以當地正午切分：有 `SITELONG` 時用經度換算地方平時；沒有時用電腦的時區（依拍攝當天的時差，含夏令時間）。0.2.1 以前沒有經度時用 UTC 正午，台灣等於晚上 8 點切換（0.2.2 改，§10.8） |

- 同一個整合組裡，不同觀測夜、曝光、增益／ISO、offset、溫度的片**合併**整合：
  - 曝光、增益不同 → 由正規化（星點亮度比例＋背景偏移）對齊亮度，SNR² 權重讓訊號好的片占比較多；
  - 校正時各用對應條件的 dark / bias；飽和門檻每張各自判斷。
- 正規化、權重、剔除都在同一整合組內進行；跨組不比較亮度。
- 同一對齊組的各濾鏡 master 像素完全對齊，APU Processing 合成時不必再對齊；**不同對齊組之間不對齊**，由 APU Processing 處理。

#### 3.1.1 光學系統的判斷
- FITS：`INSTRUME` + `XPIXSZ` + 影像尺寸 + `BAYERPAT` + `FOCALLEN`。
  **不使用 `TELESCOP`**：常寫的是赤道儀名稱（例如 NGC1499 資料的 `TELESCOP=AM3`）。
- 相機 RAW：rawpy 讀得到焦距與鏡頭型號（`lens.model`），讀不到機身型號 → 以影像尺寸＋Bayer 排列區分相機。
- 缺 `FOCALLEN` 時，同一台相機的片視為同一光學系統。
- 名稱顯示：`<相機> @ <焦距>mm`，例如 `QHY183M @ 250mm`；RAW 用鏡頭型號。

#### 3.1.2 濾鏡名稱歸併
- **自動歸併**：只忽略大小寫與前後空白，例如 `Ha`、`HA`、` ha ` 視為同一個；顯示名稱用出現最多的寫法。
- **手動對應**：拼法不同（`H-alpha`、`Halpha`、`H_alpha`）要使用者指定才合併，避免把不同濾鏡誤合（例如 `L` 與 `L-Pro`）。
  手動對應記在設定裡，下次相同名稱自動套用，也寫進 recipe。
- 沒有 `FILTER` 的片（例如彩色相機 RAW）歸成一組，輸出檔名不加濾鏡。

#### 3.1.3 合併不同光學系統（可選）
- 預設不合併：每個光學系統各自一個對齊組，各自輸出 master。
- 使用者可以把多個光學系統合併成一個對齊組；合併後同濾鏡的片疊成一個 master。適合「兩套相同器材同時拍」。
- 合併時：
  - 參考網格預設用**像素尺度最細**的光學系統（不損失解析度），可以改；
  - 每張以相似變換（含縮放）重新取樣到參考網格；
  - 權重的 FWHM 換算成參考像素（乘上變換的縮放倍率），避免短焦大視野的片被誤判較銳利；
  - 只輸出各光學系統都覆蓋的重疊區域；
  - CFA Drizzle 每張依自己的 Bayer 排列與縮放投射到同一輸出網格；
  - 不同彩色相機色彩響應不同，介面提醒可能偏色。

### Stage 0 — Ingest
- **輸入是檔案**（0.2）：
  - GUI：「加入檔案」可多選、可分多次加入（例如每晚一次）；light 與校正檔一起加入。Tk 沒有原生拖放，0.2 不做拖放
    （Mac 可以把檔案或資料夾拖到 Dock 圖示上）。
  - CLI：直接給檔案（可用萬用字元）；為了相容，給資料夾時等同該資料夾內的所有影像（不往子資料夾找）。
  - 不再掃描資料夾，所以 Pick 的 `rejected/` 等子資料夾不會被誤讀。
- **類型判斷**（light / dark / bias / flat / flat-dark），依序：
  1. FITS `IMAGETYP`（`LIGHT`、`DARK`、`BIAS`、`FLAT`、`DARKFLAT`／`FLATDARK`、`MASTER DARK` 等常見寫法）；
  2. 檔名關鍵字；
  3. 上層資料夾名稱關鍵字（`light(s)`、`dark(s)`、`bias`、`flat(s)`、`flatdark`／`darkflat`／`flat-dark`／`dark flat`，不分大小寫）；
  4. 都判斷不出來 → 標成「未知」，請使用者指定，不參與疊圖。
  - 例外：header 寫 `LIGHT`、但檔名或資料夾名稱明確寫了 dark / flat / bias / flat-dark 時，**以名稱為準**。
    `LIGHT` 是多數拍攝軟體的預設值，用一般序列拍的 flat 也會寫 `LIGHT`（NGC2244 實拍：FLAT 資料夾 280 張都是 `IMAGETYP=LIGHT`）。
- **已經疊好的成品不再疊一次**（2026-10-16）：檔名 `Stacked_` 開頭（Seestar 自己疊的）、header 的 `STACKCNT` 或 `NCOMBINE` 大於 1
  （也包括 Photons 自己的輸出）、或彩色三通道的 FITS → 標成 `rejected(reason=stacked)`，列在「未使用」並提醒一次。
  使用者手動指定類型時照指定的。
- **做好的 master**：
  - 檔名或 `IMAGETYP` 含 `master`（不分大小寫）→ master；
  - 判斷不出來、但同一套校正檔（同類型＋同配對條件）只有一張 → 視為 master；
  - master 直接使用、不再整合；0～1 的浮點 master（Siril、PixInsight 常見）自動 ×65535 換算成 ADU；
  - **做好的 master flat 視為已扣過 flat-dark / bias**，不再扣。
- 讀 header：`IMAGETYP`、`EXPTIME`、`GAIN`、`OFFSET`、`CCD-TEMP`、`XBINNING/YBINNING`、`BAYERPAT`（及 `XBAYROFF/YBAYROFF`）、`DATE-OBS`、`FILTER`、`INSTRUME`、`FOCALLEN`、`XPIXSZ`、`PIERSIDE`、`SITELONG`、`OBJECT`；相機 RAW 讀 ISO、快門、時間、焦距、鏡頭型號。
- 分組：光學系統 → 濾鏡（歸併後）→ 觀測夜；校正組在 Stage 1 配對。
- 讀 Pick sidecar（見 §5），在每個 light 檔案所在的資料夾找；以檔案 hash 對應 frame；hash 不符時警告並忽略該筆 metric。
- 像素尺度（arcsec/px）＝ 206.265 × XPIXSZ(µm) / FOCALLEN(mm)。
  **不乘 binning**：依 SBFITSEXT 慣例（NINA、SGP、ASCOM 相機），`XPIXSZ` 已經是 binning 後的像素大小。
- 驗證：與所屬光學系統的尺寸、binning、Bayer pattern 不一致，或列順序（`ROWORDER`）與多數相反的 frame 標記 `rejected(reason=incompatible)`。

### Stage 1 — Master Calibration
- Master Bias / Dark / Flat-dark：sigma-clipped average（做好的 master 直接使用）。
- Master Flat：每張 flat 減 flat-dark（或 bias），正規化後 sigma-clipped 整合；在 **CFA 資料上以各色通道分別正規化**。
- **自動配對**（0.2），每張 light 依條件找校正檔；條件相同的 light 共用一個校正組：

| 校正檔 | 必須相同 | 容許差距（可調） | 多個候選時 |
|---|---|---|---|
| dark | 相機、增益／ISO、offset、曝光 | 溫度 ±2°C | 溫度最接近，再看日期最接近 |
| bias | 相機、增益／ISO、offset | — | 日期最接近 |
| flat | 相機、光學系統、濾鏡、**同一觀測夜** | — | — |
| flat-dark | 相機、增益、offset、與 flat 相同的曝光 | 溫度 ±2°C | 先找 flat-dark，沒有再找曝光相同的 dark，都沒有用 bias |

- 校正檔先依類型與上表的條件分成「套」（溫度取整數度）；同一套整合成一個 master。
- light 的校正組也依上表的條件分；**溫度只在有同條件（相機、增益、offset、曝光）的 dark 時才分組**。
  沒有 dark 時溫度不影響配對，不製冷的相機（Seestar 一晚在 15～19°C 之間變動）不會被拆成好幾組、每組各提醒一次（2026-10-15）。
  flat 不依曝光分套（天光 flat 常常每張曝光不同）；同一套 flat 的曝光不一致時，flat-dark 無從配對，改扣 bias。
- 有 dark 時 light 不扣 bias（dark 已含偏壓），配到的 bias 列為「未使用：有 dark，不需要 bias」；使用者手動指定時照指定的。
- header 缺某個條件（例如做好的 master 少了 `GAIN`）時視為未知：仍可配對，但排在條件完全相同的候選之後。
  **例外是 flat 的濾鏡**：必須完全相同，沒有濾鏡只配沒有濾鏡。沒有濾鏡輪的拍攝軟體不寫 `FILTER`，
  若當成「未知」，light 會配到任意一個濾鏡的 flat。

- **dark、bias、flat-dark 的配對忽略 `FILTER`**：拍校正檔時濾鏡輪停在哪一格會寫進 header（NGC1499 的 dark / bias 都寫 `FILTER=Ha`），與校正無關。
- **別晚的 flat 預設不自動代用**：某一晚沒有對應的 flat 時，該校正組顯示「沒有 flat」，由使用者選擇改用另一晚的 flat，或不用。
  使用者可以打開「沒有 flat 時用最近一晚的」（命令列 `--flat-any-night`，預設關閉）：缺 flat 的組一律改用同濾鏡、同光學系統、
  日期最近那晚的 flat，並逐組提醒用了哪一晚（2026-10-02 加入；NGC2244 實拍的 flat 都在另一晚）。
- 配不到、或超出容許差距時提醒，不靜默套用；缺的項目跳過並在結果裡提醒（同 0.1）。
- 沒有被任何 light 用到的校正檔列為「未使用」並寫出具體原因，**只是資訊，不列為警告**（整包校正檔庫丟進來時多半有很多套用不到）：
  - flat：「沒有 L 濾鏡的 light」，或「同濾鏡的 light 不是那晚拍的」；
  - dark / flat-dark：「沒有 0.02 秒的 light，也沒有要用的 0.02 秒 flat」，或溫度超出容許差距；
  - bias：「有 dark，不需要 bias」。
- 使用者的指定（後面的優先，都寫進 recipe）：
  1. **個別 light 指定**：在檔案分頁選取任意幾張 light →「指定校正檔…」，選 dark／bias／flat／flat 扣除（自動、不使用或某一套）。
     指定內容相同的 light 自成一個校正組（例如中天翻轉後轉過相機、要用另一套 flat）。
  2. **校正組修改**：在校正分頁逐組改 dark／bias／flat／**flat 扣除**（flat 要扣哪一套 flat-dark、dark 或 bias，或不扣）。
     做好的 master flat 視為已扣過，不能再選。
- 不做 dark scaling（同 0.1）。
- **效能**（0.2）：校正檔用多個執行緒讀進暫存檔，再分段整合：有 NVIDIA GPU 在顯示卡上做，否則分給多個行程（每段最多 32 列，
  小段比較能留在 CPU 快取）；結果與逐張單執行緒的做法逐位元相同。熱像素的中位數濾波有 GPU 時也在顯示卡上做（結果相同）。
  NGC1499 的 master dark（300 s × 40 張，5544×3684）：約 100 秒 → GPU 約 6 秒、CPU 6 核心約 37 秒。
  進度以 `masters` 階段回報（done／total 是這個 master 已整合的列數）。

### Stage 2 — Calibrate + Cosmetic
- `cal = (light − dark) / normalized_flat`（無 dark 時減 bias）。
- **全程在未 debayer 的 CFA 資料上進行。**
- Cosmetic correction：由 master dark 找熱像素 + 局部 sigma 偵測，以同色鄰近像素中位數取代（CFA-aware）。
  - master dark 的熱像素：比**同色鄰近像素的中位數**高 5σ（0.2；0.1 用整張的中位數，amp glow 那一側整片會被當成壞像素，
    QHY183M 右側 17% 的像素被換掉）。
- 輸出：32-bit float 的 CFA 中介檔（cache）。

### Stage 3 — Star Detection + Registration
- 亮度代理圖：CFA 2×2 superpixel（僅供偵測，不作為輸出）；單色相機直接使用原圖。
- 星點偵測：背景估計 → 閾值 → centroid，並記錄 FWHM、flux、偏心率。
- 配對：三角形不變量匹配 + RANSAC。
- 變換模型：預設 **similarity（平移＋旋轉＋等比縮放）**；affine 為選用，且需通過殘差檢查。錯配的風險大於對不上，配對失敗的 frame 標記 `rejected(reason=registration_failed)`。
- 縮放倍率檢查：同一套器材的變換縮放必須在 1 ± 10%；合併不同器材時以兩者像素尺度的比例為準（不知道時只擋 0.2～5 倍以外的）。
  縮放接近 0 時所有星點會擠到同一顆星附近、殘差反而很小，不擋的話會在整合時出現無法反轉的變換（NGC2244 實拍：flat 被當成 light）。
- 重疊檢查（0.2）：frame 與參考影像重疊的面積（除以兩者中較小的面積）不到 30% 時判為對齊失敗——配到別處的星，
  殘差可能很小，但整合時那張整張在範圍外。
- 中天翻轉：允許 ~180° 旋轉解。
- **參考 frame：每個對齊組一張**（0.2）。自動選擇時在整個對齊組（所有濾鏡）裡，以 FWHM 低、偏心率低、星點數多、背景低綜合評分；可手動指定。不同濾鏡的片都對齊到這張。
- Dither 分析：統計 transform 平移分量的小數部分分布，供 drizzle 適用性判斷（每個整合組各自判斷）。
- 覆蓋率：每個整合組計算每個像素被幾張 frame 覆蓋（Stage 8 裁切與覆蓋率圖使用）。

### Stage 4 — Normalize
- 在**整合組內**對正規化參考求每張的 `scale`、`offset`（additive + multiplicative）。
  正規化參考：對齊參考在該整合組時用它，否則用該組裡依 Stage 3 綜合評分最高的 frame（不同濾鏡的亮度不能互相比）。
- **估計時只使用未被污染的像素**：排除星點（依 Stage 3 星表遮罩）、飽和像素、以及 robust 統計下的離群像素（衛星、雲）。
- 使用 robust 估計量（median / MAD 或 biweight）。
- 背景位置（每個通道剔除 5σ 後的中位數）在 Stage 2～3 的工作行程裡順便算（校正完的資料已在記憶體），Stage 4 直接用。
- **Local normalization**（0.2，選用，預設關閉；介面「局部正規化」、命令列 `--local-norm`、`Settings.normalization = "local"`）：
  - 目的：各晚（或同一晚不同高度）光害梯度不同時，全域的 scale＋offset 對不齊，剔除會把梯度差當成離群值。
  - scale 照舊（星點 flux 比）；offset 改成平滑的面：每張在工作行程裡分成格子（128 px，CFA 是每個色版平面的 128 px），
    取每格剔除星點後的中位數；Stage 4 在參考座標的 24×36 個格點上，取「正規化參考的背景 − k × 這張的背景」
    （各自用逆變換回自己的座標、雙線性取樣），以 3 階多項式擬合（反覆剔除 3σ 以外的格點）。
    3 階而不是 2 階：沒有 flat 時暗角乘在天空背景上，天光變化（例如天亮前）時差異集中在角落，2 階補不到
    （Seestar 天亮前 4 張：2 階仍剔除 7～8%，3 階 1～2%；4 階以上沒有更好；NGC 1893 兩者相同）。
    星雲在兩張都有，相減後抵消；成品保留正規化參考那張的梯度，交給 APU Processing 去除。
  - 重疊的格點太少時那張改用全域 offset 並提醒。整合與 drizzle 都在參考座標上算每個像素的 offset。
  - 救不了過雲的片（雲是不均勻的乘法衰減，不是平滑的加法梯度）。
  - recipe 的 `stages.normalize.method` 記 `global` 或 `local`；每張的係數記在 `inputs[].norm.local`。

### Stage 5 — Weight
- 主權重由物理量計算，預設：`w ∝ SNR² / FWHM²`（SNR 由背景雜訊與星點 flux 估計；FWHM 用參考像素，合併光學系統時換算，§3.1.3）。
- Pick 的作用：
  - Gate：Pick 標記為淘汰的 frame 直接排除（`rejected(reason=pick)`）。
  - ~~可選加成 `w' = w × f(pick_score)`~~：2026-10-02 拿掉（與 SNR²／FWHM² 重複計算，有效張數變少，畫質沒有幫助）。
- 權重在整合組內正規化到總和為 1，記錄至 Frame。
- 權重算不出來（不是有限的正數，例如縮放 0 的變換讓 FWHM 變 0、權重無限大）的 frame 排除（`rejected(reason=bad_weight)`）並提醒。
  不排除的話正規化後其他每一張的權重都變 0，整個 master 變成無效值（APU Processing 在 NGC2264 實際遇過，§10.5）。

### Stage 6 — Integrate
- 分塊（tile / row-band）串流讀取，記憶體上限可設定，禁止一次載入全部 frame。
- 非 drizzle 路徑：各 frame debayer（Bayer：RCD＋星點白平衡，0.5 起；X-Trans：色差內插）→ 套 transform（內插，clamp）→ normalize → 加權 rejection 整合。
- Rejection：sigma clip / winsorized sigma clip，低／高各自的 σ 可設。
- 每個整合組各自整合，輸出網格相同（同一對齊組的參考網格）。可用的 frame 少於 2 張的組不輸出並提醒。
- 輸出：
  - Master image（32-bit float）
  - **Per-frame pixel validity / rejection metadata**：遮罩 + 剔除類型（low / high / saturated / out-of-bounds），以參考座標存放（見 §4.4）。
  - 統計：每張 frame 被剔除的像素比例（供 QC 判讀衛星、雲）。
- 整合後檢查：任何一個色版沒有有效像素時，這組不輸出並提醒，不默默存成全 0 的檔案。

### Stage 7 — Drizzle（選用）
- CFA (Bayer) Drizzle：**不 debayer**，每個 CFA 像素依其顏色投入 R / G / B 輸出網格；單色相機為一般 drizzle。
- 參數：scale（1× / 2×）、drop shrink（pixfrac，預設 0.9）。
- **對齊組統一設定**（0.2）：同一對齊組的所有整合組用同一個輸出倍率與 drizzle 開關，各濾鏡 master 才能像素對齊。
- **消費** Stage 4 的 normalization、Stage 5 的權重、Stage 6 的 rejection metadata；Drizzle 不自行做 rejection，也不和 Stage 6 的內部實作耦合。
- 適用性檢查（只警告，**每個整合組各自判斷**，由使用者決定是否仍開啟）：
  - frame 數 < 20
  - dither 不足（次像素位移分布過於集中）
  - 2× 時 FWHM > ~3 px（過取樣，drizzle 效益低）
- 輸出 master + 各通道 weight map（檢查破洞與覆蓋率）。

### Stage 8 — Post / Output
- Downsample 0.5×：對 master 做 2×2 平均（**整合後**才做；UI 名稱為 *Downsample*，不叫 binning）；對齊組統一設定。
- **裁切**（0.2）：
  - 預設裁到「至少 90% 的 frame 覆蓋」的範圍（門檻可調；0.1 是幾乎 100%，多晚有旋轉或 dither 大時會裁掉很多視野）；
  - 找範圍的方法：從整張開始，每次把四條邊裡達標比例最低的那條往內收一格，直到四條邊都有 99.5% 以上的像素達標
    （0.1 分別看每一列、每一行是否 98% 達標；中天翻轉後上下各缺一條、邊緣又略斜時，幾乎每一行都差一點，會裁掉大半張）；
  - 同一對齊組的所有整合組**用同一個裁切範圍**（各整合組範圍的交集），各濾鏡 master 才能像素對齊；
  - 可關閉；需要完整視野（例如之後的 mosaic）時，交給 APU Processing 的非破壞裁切決定。
  - 保留自動裁切的理由：邊緣只被少數 frame 覆蓋，雜訊高、可能有對齊邊界痕跡，會干擾 APU Processing 的去光害梯度與自動拉伸。
- **覆蓋率圖**（0.2）：每個 master 一律另外輸出 `_coverage.fits`（每個像素被幾張覆蓋，裁切後與 master 同尺寸）。
- **雙窄帶濾鏡另存 Ha／OIII**（2026-10-16，預設開；介面「雙窄帶濾鏡另存 Ha／OIII」、命令列 `--no-dual-band` 關閉）：
  彩色相機的整合組，濾鏡名稱認得出是雙窄帶（Seestar 的 `LP`——別家的 LP 多是寬頻光害濾鏡，只在 Seestar 時認；
  名稱含 duo、dual、L-eXtreme、L-eNhance、L-Ultimate、ALP-T、NBZ、Ha-OIII）時，除了彩色 master，另存
  `<目標>_<濾鏡>_Ha.fits`（紅色版）與 `_OIII.fits`（綠與藍依 Bayer 像素數 2:1 加權，同 Siril 的擷取），
  單色、與彩色 master 像素對齊，給 APU Processing 做 HOO 合成。recipe 的 `outputs[].channels` 記這兩個檔名。
- 輸出格式：32-bit float FITS（預設）、16-bit FITS（選用）。
- 輸出的 FITS（master、`_stack`、`_weight`、`_coverage`）一律寫 `ROWORDER`：照參考 frame 的列順序（FITS 沒寫就是 `BOTTOM-UP`，相機 RAW 是 `TOP-DOWN`）。資料不翻轉，只標明方向。
- **輸出位置與檔名**（0.2）：使用者選一個輸出資料夾，每個整合組一個 master：
  - `<目標>_<濾鏡>[_<光學系統>].fits`，例如 `NGC1499_Ha.fits`、`NGC1499_OIII.fits`；
  - `<目標>` 取 light 的 `OBJECT`，沒有時用第一個 light 檔案所在的資料夾名稱；可在介面上修改；
  - 只有一個對齊組時不加光學系統；沒有濾鏡時不加濾鏡；
  - drizzle 時另有 `_weight.fits`；
  - 整個專案一份 `<目標>.recipe.json` 與 `<目標>.log`。

---

## 4. 資料結構

以下為邏輯模型。

### 4.1 Project
```
Project {
  name: string                 // 輸出用的目標名稱，例如 "NGC1499"
  files: InputFile[]           // 使用者加入的所有檔案（light 與校正檔）
  trains: OpticalTrain[]
  align_groups: AlignGroup[]
  calibration_sets: CalibrationSet[]
  filter_aliases: { [name]: string }   // 手動對應，例如 {"H-alpha": "Ha"}
  settings: PipelineSettings
  recipe_version: string
}
```

### 4.2 OpticalTrain、AlignGroup、IntegrationGroup
```
OpticalTrain {
  id: string                   // 例如 "QHY183M @ 250mm"
  camera: string, focal_mm?: float, lens?: string
  pixel_um?: float, shape: [h, w], bayer?: "RGGB"|"BGGR"|"GRBG"|"GBRG"
  pixel_scale_arcsec?: float
}

AlignGroup {
  id: string
  trains: OpticalTrain[]       // 預設一個；合併光學系統時多個
  reference_frame_id?: string  // null = 自動
  grid_train?: string          // 合併時的參考網格，預設像素尺度最細者
  output: { drizzle: 0|1|2, pixfrac: float, downsample: bool,
            crop: { enabled: bool, min_coverage: float } }   // 預設 0.9
  groups: IntegrationGroup[]
}

IntegrationGroup {
  filter?: string              // 歸併後的濾鏡名稱；無濾鏡為 null
  frames: Frame[]              // 可跨觀測夜、曝光、增益
  output_name: string
}
```

### 4.3 CalibrationSet
```
CalibrationSet {
  id: string
  kind: "dark" | "bias" | "flat" | "flat_dark"
  is_master: bool              // 做好的 master（§3 Stage 0）
  files: FrameRef[]
  conditions: { camera, gain, offset, exptime, temp, filter?, night?, train? }
  master_path?: Path           // cache 中的 master
  used_by: string[]            // 哪些校正組用到；空 = 未使用（附原因）
}
```
- Light 的校正組＝ `{dark?, bias?, flat?, flat_dark?}` 四個 CalibrationSet 的組合；自動配對或使用者指定（記錄來源 `auto` / `user`）。

### 4.4 Frame
```
Frame {
  id: string
  path: Path
  hash: string            // sha256，用於 Pick 對應、cache、Load Recipe 比對
  kind: "light" | "dark" | "bias" | "flat" | "flat_dark" | "unknown"
  kind_source: "header" | "filename" | "folder" | "user"
  header: { exptime, gain, offset, temp, binning, filter, date_obs, pier_side, object, ... }
  train: string
  night: string
  bayer?: string
  pick_metrics?: {        // 來自 APU Pick sidecar，可能缺
    fwhm_px, fwhm_arcsec, eccentricity, star_count, background, snr, score, verdict, group
  }
  calibration?: { dark?, bias?, flat?, flat_dark?, source: "auto" | "user" }
  stars?: Star[]          // x, y, flux, fwhm, ecc
  transform?: Mat3x3      // frame → 對齊組的參考
  registration_residual_px?: float
  norm?: { scale: float, offset: float }  // per channel for OSC
  weight?: float
  rejection_ref?: Path    // Stage 6 的 per-frame validity metadata
  rejected_pixel_fraction?: float
  status: "pending" | "accepted" | "rejected"
  reject_reason?: "pick" | "incompatible" | "registration_failed" | "user" | "qc"
}
```

### 4.5 Rejection Metadata
- 每張 frame 一個檔案，在**參考座標**下記錄每個像素的狀態碼：
  `0 = valid, 1 = low, 2 = high, 3 = saturated, 4 = out_of_bounds, 5 = cosmetic`
- 附帶描述：產生它的 rejection 演算法名稱、版本、參數。
- Drizzle 以反向變換查詢；未來更換 rejection 演算法時，Drizzle 不需改寫。

### 4.6 Cache
- Cache key = `hash(stage_name, algorithm_version, params, upstream_keys, input_file_hash)`。
- **演算法版本必須包含在 key 中**；升級演算法後，舊 cache 自動失效。
- 位置：輸出資料夾的 `.photons_cache`（CLI 可用 `--cache` 指定），可一鍵清除（介面按鈕或 `apu-photons clear-cache`，§10.9）；同一套條件的 master 跨次執行共用。

---

## 5. APU Pick → Photons 資料交換

> **狀態（2026-10-01）**：Photons 讀取端已完成並保留；**Pick 端暫不輸出，優先度低**。
> 理由：sidecar 不提升畫質也不提升速度（Photons 仍會自己找星、量測，被淘汰的片用 Pick 搬到 `rejected/` 效果相同），
> 好處只在流程（不用搬檔、可反悔）與紀錄。0.2 改成輸入檔案後，使用者直接不加入被淘汰的片即可。

- 格式：每個 light 資料夾一份 sidecar，與 light frames 同目錄；同一資料夾的多個分組寫在同一份，以 `group` 區分。
  - `apupick.json`：完整結構（主要來源）
  - `apupick.csv`：扁平版本，給人看或給其他軟體讀；沒有 JSON 時才讀
- 不寫入 FITS header（原始檔唯讀）。

### 5.1 `apupick.json` schema（v1）
```json
{
  "schema": "apupick/1",
  "pick_version": "x.y.z",
  "created": "2026-09-28T21:00:00+08:00",
  "metric_definitions": {
    "fwhm_px": "median star FWHM in pixels",
    "fwhm_arcsec": "fwhm_px × pixel_scale",
    "eccentricity": "median, 0 = round",
    "background": "median ADU per second",
    "snr": "estimated star SNR",
    "score": "0–100, group-relative"
  },
  "pixel_scale_arcsec": 1.23,
  "frames": [
    {
      "file": "Light_M31_300s_0001.fits",
      "sha256": "…",
      "group": "Ha 300s",
      "fwhm_px": 2.31, "fwhm_arcsec": 2.84,
      "eccentricity": 0.41, "star_count": 812,
      "background": 0.62, "snr": 18.7,
      "score": 92.4, "verdict": "keep"
    }
  ]
}
```
- `schema` 必須完全等於 `"apupick/1"`，否則整份略過並提醒。

### 5.2 CSV
```
file,sha256,group,fwhm_px,fwhm_arcsec,eccentricity,star_count,background,snr,score,verdict
```

### 5.3 規則
- `sha256` 是唯一的對應依據（整個檔案的 SHA-256，小寫十六進位）；沒有 `sha256` 的列略過。
- `score` 只在 Pick 的同一分組內有意義；**跨組比較一律使用物理量**（`fwhm_arcsec`、`background`（ADU/s）、`snr`）。
- `verdict ∈ {keep, reject}`：Photons 把 `reject` 當作 gate；必須反映 Pick 的手動覆寫。
- 缺少 sidecar 時，Photons 仍可獨立運作，由 Stage 3 / 5 自行計算指標。
- **列出哪些 frame**：只列出輸出當下仍在 light 資料夾內的 frame。已被 Pick 搬到 `rejected/` 的不列出。
- **像素尺度**：與 Photons 相同，不乘 binning（§3 Stage 0）；header 缺 `XPIXSZ` 或 `FOCALLEN` 時 `pixel_scale_arcsec` 與 `fwhm_arcsec` 留空（JSON 為 `null`，CSV 為空白）。

### 5.4 Photons 端的整合掛勾
- Pick 的分組（濾鏡、曝光、增益）是為了在同條件下比較品質；Photons 的整合組（濾鏡）是為了把相同訊號疊在一起，不同曝光會合併。
  兩邊分組不必相同；sidecar 的分組只存成 `Frame.pick_metrics.group`，不拿來決定 Photons 的分組或校正配對。
  兩邊只需對齊**濾鏡名稱的比對規則**（§3.1.2）。
- 讀取介面集中在 `apu_photons/integrations/pick.py`：
  `load_pick_sidecar(folder) -> dict[sha256, (file, PickMetrics)] | None`；找不到 sidecar、schema 不認得、hash 對不上時一律回傳 `None` 或略過該筆，並寫入 QC 警告，不中斷流程。
- 使用點只有兩處：Stage 0 填入 `Frame.pick_metrics`、Stage 5 套用 gate（`verdict == "reject"`）。其他 Stage 不得直接讀 Pick 的資料。
- 將來可共用的程式碼（FITS/RAW 讀取、CFA super-pixel、星點量測、暗房介面元件）先各自實作、介面保持相容；等兩邊穩定後再考慮抽成共用套件。

---

## 6. QC、Preview 與介面

### 6.1 執行前摘要
- 加入的檔案依類型分類的結果（含「未知」）
- 光學系統、對齊組、整合組與各組張數
- 濾鏡名稱：自動歸併了哪些、有哪些名稱可能需要手動對應
- 各校正組配到的校正檔、缺哪些、超出容許差距的、未使用的校正檔
- 相容性問題、Pick 淘汰數

### 6.2 Registration 後
- 對齊成功數／失敗數（附原因），每個對齊組的參考 frame
- FWHM（arcsec）分布
- Dither 評估、drizzle 適用性（每個整合組）
- 覆蓋率與預計裁切範圍

### 6.3 整合後
- 每張 frame 的剔除像素比例（異常高 → 可能有衛星或雲）
- Drizzle weight map 覆蓋率
- **建議**（2026-10-16，結果分頁與命令列；只是提示，不自動排除、不改設定；recipe 的 `qc.groups[].advice`）：
  - 剔除特別多的片分原因：星點亮度只剩正規化參考的一半以下 → 雲或霧，建議排除；
    剔除遮罩分 8×8 格，5% 以上被剔除的格子占 10% 以上 → 大片（背景梯度或天光變化，例如天亮、月光），
    建議打開局部正規化，已經開了就建議排除；其他 → 衛星或飛機的細線，已經剔除、不用處理；
  - 彩色相機、張數與 dither 足夠、沒開 Drizzle → 提示 Drizzle 1× 就能避開解馬賽克的模糊；
  - 裁切後剩不到原本的 85% → 提示可以調低裁切的覆蓋門檻。

### 6.4 試跑（Preview run）
- 每個整合組抽樣 N 張（預設 20，依權重分層抽樣）跑 Stage 0–6，快速產生預覽 master。
- 與完整執行共用同一套 cache。

### 6.5 結果預覽放大（0.2）
- 比照 APU Processing：滾輪縮放 25%～400%、拖曳平移、一鍵「適合視窗」與 100%。
- 放大時才從輸出 FITS（memmap）讀出可見區域；拉伸參數用整張圖算一次後固定，縮放時亮度不跳。
- 「一般疊圖／Drizzle」切換時保持同一位置與倍率，直接比較細節。
- 用下拉選單切換各整合組的 master；同一對齊組切換時保持位置（像素對齊，可直接比較 Ha / OIII）。

### 6.6 介面（0.2）
- **檔案分頁**（取代 0.1 的 Light 分頁）：
  - 「加入檔案」（多選，可分多次）、移除選取；
  - 顯示方式可切換：**依組顯示**（光學系統 → 整合組 → 檔案；校正檔依類型與條件）或**全部列表**；
  - 每個檔案顯示類型（可改）、濾鏡、曝光、增益、溫度、觀測夜；類型「未知」的醒目標示。
- **校正分頁**（取代 0.1 的四個資料夾欄位；右側面板太窄，放不下校正組的條件）：
  - 上半：每個校正組自動配到的 dark / bias / flat / flat 扣除，選一組後在下方的下拉選單改，或「還原自動」；
    個別 light 指定的組，來源欄顯示「手動指定」；
    缺 flat 的觀測夜在這裡選要用哪一晚的 flat 或不用；
  - 下半：所有校正檔（每套的類型、張數、是否 master、使用中或沒用到的原因）。
  - 右側面板的「校正」只放摘要、溫度容許差距與「依觀測夜分組」。
- **濾鏡名稱對應**：檔案分頁的「濾鏡名稱…」，列出 header 裡出現過的寫法，可手動指定合併到哪個名稱（會記住）。
- **輸出設定**：右側面板「輸出」。有多個對齊組時上方多一個「設定套用到」（所有對齊組／某一個），
  drizzle、pixfrac、downsample、裁切與覆蓋門檻可以每組不同；只有一個對齊組時與 0.1 外觀相同。
  有兩個以上光學系統時多一個「合併不同光學系統」開關與參考網格選擇。
- **設定**：溫度容許差距（預設 ±2°C）、裁切覆蓋門檻（預設 90%）、輸出資料夾與目標名稱。
- **載入 Recipe**：Mac 在選單列「檔案 → 載入 Recipe…」；Windows 不放原生選單列（沒辦法變成深色），按鈕在檔案分頁。
- 結果分頁：整合組下拉選單、Drizzle／一般疊圖、適合視窗／100%、預覽放大（§6.5）。

---

## 7. Recipe

### 7.1 格式（`apuphotons-recipe/2`，0.2）
整個專案一份 `<目標>.recipe.json`，記錄重現所有輸出所需的全部資訊：

```json
{
  "schema": "apuphotons-recipe/2",
  "photons_version": "0.2.0",
  "created": "…",
  "target": "NGC1499",
  "settings": { "rejection": "winsorized", "low": 4.0, "high": 3.0, "weighting": true,
                "temp_tolerance_c": 2.0, "bits": 32 },
  "filter_aliases": { "H-alpha": "Ha" },
  "optical_trains": [
    { "id": "QHY183M @ 250mm", "camera": "QHY183M", "focal_mm": 250.0, "pixel_um": 2.4,
      "bayer": null, "pixel_scale_arcsec": 1.98 }
  ],
  "calibration_sets": [
    { "id": "dark-300s-g20-o40", "kind": "dark", "is_master": false,
      "conditions": { "exptime": 300.0, "gain": 20, "offset": 40, "temp": -10.0 },
      "files": [{ "file": "…", "sha256": "…" }] }
  ],
  "align_groups": [
    { "id": "QHY183M @ 250mm", "trains": ["QHY183M @ 250mm"], "reference_frame": "…",
      "output": { "drizzle": 0, "pixfrac": 0.9, "downsample": false,
                  "crop": { "enabled": true, "min_coverage": 0.9, "box": [0, 0, 5544, 3684] } } }
  ],
  "inputs": [
    { "file": "…", "sha256": "…", "kind": "light", "kind_source": "header",
      "train": "QHY183M @ 250mm", "filter": "Ha", "night": "2024-11-09",
      "calibration": { "dark": "dark-300s-g20-o40", "bias": "…", "flat": null, "flat_dark": null, "source": "auto" },
      "status": "accepted", "weight": 0.051 }
  ],
  "stages": {
    "registration": { "algorithm": "triangle-ransac", "version": "1", "model": "similarity" },
    "normalize":    { "algorithm": "star-flux-scale+background-offset", "version": "1", "method": "global" },
    "weight":       { "formula": "snr2_over_fwhm2" },
    "integrate":    { "method": "weighted_average", "rejection": "winsorized_sigma", "low": 4.0, "high": 3.0 },
    "drizzle":      { "version": "drizzle-1" }
  },
  "outputs": [
    { "align_group": "QHY183M @ 250mm", "filter": "Ha", "frames": 20,
      "file": "NGC1499_Ha.fits", "coverage": "NGC1499_Ha_coverage.fits" }
  ],
  "warnings": ["…"]
}
```

### 7.2 載入 Recipe（0.2）
- **套用設定**：把設定、濾鏡名稱對應、各對齊組的輸出設定套用到目前加入的檔案；校正配對依目前的檔案重新自動配對。
- **完全重現**：依 `inputs` 的路徑重新加入檔案；以檔案大小比對，有記錄 sha256 時（讀過 Pick sidecar 的 light）再比 sha256；
  找不到或內容不同的檔案列出來，其餘照 recipe 的類型、校正配對、參考 frame 執行。
  裁切範圍不另外保存：同樣的資料與設定會算出同樣的範圍。
- 0.1 的 recipe（`apuphotons-recipe/1`）只能「套用設定」。

---

## 8. 非功能需求

| 項目 | 要求 |
|---|---|
| 數值精度 | 內部全程 32-bit float；只有最終輸出可降為 16-bit |
| 記憶體 | 分塊串流整合；可設定上限；300 張 6248×4176 OSC 需能在 16 GB RAM 完成 |
| 效能 | Stage 2~3 多行程平行；Stage 6、7 依列分段，CPU 多行程或 NVIDIA GPU（CuPy，可選，沒有就自動退回 CPU）。同一份程式碼透過 `backend.py` 切換 numpy / cupy；Mac 的 Metal 後端暫不做。實測（7 張 6024×4024 ARW、2× CFA Drizzle）：優化前 392 s、CPU 11 行程 173 s、RTX 3090 48 s |
| 穩定性 | 單張 frame 失敗不中斷整體流程，標記後繼續 |
| 可中斷 | 中斷後可由 cache 續跑 |
| 可測試 | 每個 Stage 有合成資料單元測試（已知位移、已知熱像素、人工衛星軌跡）；0.2 另加多濾鏡、多曝光、多光學系統、多晚 flat 的合成資料測試，以及 NGC1499 實拍驗收（§10.3） |

---

## 9. 待決事項

1. ~~實作語言與框架~~ **已定**：Python ≥ 3.10，與 APU Pick 相同的套件（numpy、scipy、astropy、photutils、rawpy），GUI 沿用 Pick 的 Tk 暗房主題
2. ~~Debayer 演算法選擇~~ **已定**（0.5）：Bayer 用 RCD＋星點白平衡，X-Trans 用色差內插（§10.11、§10.14）
3. ~~RAW 是否納入 MVP~~ **已定**：納入，讀取方式比照 APU Pick 的 `rawfile.py`（rawpy，扣黑位後當 CFA）
4. Rejection metadata 的具體壓縮格式
5. Seestar 資料的特殊處理（已內建疊圖、檔案格式差異）
6. ~~Multi-session 的 Flat 共用規則~~ **已定（2026-10-01）**：不自動跨夜代用；缺 flat 的觀測夜由使用者選擇改用哪一晚的 flat 或不用
7. 相機 RAW 的機身型號：rawpy 不提供，0.2 以影像尺寸＋Bayer 區分；需要時再加 EXIF 套件

---

## 10. 決策紀錄

### 10.1 0.1 試跑後的討論（2026-09-29）
- 預覽要能放大 → §6.5
- 單色相機＋濾鏡（LRGB、Ha / OIII / SII）會被疊在一起 → §3.1
- 自動裁切裁掉太多視野 → §3 Stage 8

### 10.2 0.2 定案（2026-10-01）
| 項目 | 決定 | 理由 |
|---|---|---|
| 分組 | 光學系統／對齊組／整合組／校正組（§3.1） | 「哪些可以平均」（訊號）與「用哪套校正檔」（感光條件）是兩件事；同濾鏡不同曝光、增益可以疊在一起，但各用對應的 dark |
| 不同光學系統、同濾鏡 | 預設各自輸出 master；可選合併 | 合併要重新取樣、換算 FWHM、只留重疊區，彩色相機還會偏色；預設保守 |
| 對齊參考 | **每個對齊組一張**，組內各濾鏡共用 | 同一套器材的各濾鏡 master 像素對齊，APU Processing 直接合成；不同器材若硬對齊到同一張參考，像素較細的一組會損失解析度 |
| Drizzle | 對齊組統一設定，適用性每個整合組各自提醒、使用者決定 | 同組各濾鏡 drizzle 倍率不同會對不齊 |
| 裁切 | 對齊組共用裁切範圍，預設 90% 覆蓋、可調、可關，一律輸出覆蓋率圖 | 保留視野，又不讓邊緣的高雜訊干擾後製；共用範圍才能對齊 |
| 輸入 | 檔案，不掃資料夾 | 使用者直接控制要疊哪些片；Pick 的 `rejected/` 不會被誤讀 |
| 校正檔 | 一起加入、自動配對、可手動修改 | 多組資料時每組手動指定太繁瑣 |
| 做好的 master | 名稱辨識；辨識不出來但只有一張就是 master | 不必每次附全部原始校正檔 |
| 濾鏡名稱 | 大小寫與前後空白自動歸併，其他手動對應並記住 | 避免把 `L` 與 `L-Pro` 這類不同濾鏡誤合 |
| 別晚的 flat | 讓使用者選擇 | 相機轉動、灰塵移動與否只有使用者知道 |
| 門檻（溫度、覆蓋率） | 可調，預設 ±2°C、90% | 讓使用者決定 |
| 介面 | 依組顯示／全部列表可切換 | 讓使用者選擇 |
| 輸出 | 一個資料夾，`<目標>_<濾鏡>[_<光學系統>].fits`，專案一份 recipe | |
| Pick sidecar | 讀取端保留，Pick 端暫不輸出 | 不提升畫質與速度（§5） |

### 10.3 0.2 實拍驗收資料：`E:\AstroPhotography\NGC1499`
- QHY183M 單色、焦距 250 mm、像素 2.4 µm（1.98″/px）、5544×3684；同一晚（2024-11-09）。
- LIGHT 32 張：**Ha 20、OIII 12**，皆 300 s、增益 20、offset 40、−10°C。
- DARK 120 張：300 s、0.2 s、1 s 各 40；BIAS 40 張。**沒有 flat**（使用者忘了拍，純測試用）。
- 預期結果：
  - 一個光學系統、一個對齊組、兩個整合組（Ha 20、OIII 12）；
  - Ha、OIII 都配到 300 s dark（雖然校正檔 header 寫 `FILTER=Ha`，OIII 照樣配得到）；bias 列為未使用（有 dark）；
  - 0.2 s、1 s dark 列為未使用（沒有 flat 可配）；提醒沒有 flat；
  - OIII 若開 drizzle，提醒張數 < 20；
  - 輸出 `NGC1499_Ha.fits`、`NGC1499_OIII.fits` 與各自的覆蓋率圖，兩者尺寸相同、像素對齊。
- 實測（2026-10-02，0.2.0.dev0，RTX 3090）：以上全部符合；兩個 master 都是 5450×3597，互相對齊的殘差 0.06 px、旋轉 0.0004°；熱像素 69,591 個（0.1 的整張門檻是 478,282 個，多的是 amp glow）；全程 167 秒。試跑（每組 5 張，跨中天翻轉）時發現 0.1 的裁切法只留 2236 px 寬，改成往內收邊後是 5470 px。
- flat、多晚、多光學系統、彩色相機 RAW 混入等情況用合成資料測試。

### 10.4 0.2.0.dev0 實測問題（2026-10-02，`G:\NGC2244`，SHO：H 24、O 56、S 54，dark 313，flat 280，無 bias）
- 使用者實測時整合出錯（`Singular matrix`），master 先退回 0.1.0，0.2 在 `v0.2` 分支修正：
  - FLAT 資料夾的檔案 header 都是 `IMAGETYP=LIGHT` → 被當成 light 疊進去 → 改成名稱優先（Stage 0 例外規則）；
  - 某張 flat「對齊」成功但縮放接近 0 → 整合時反轉變換失敗 → 加上縮放倍率檢查（Stage 3）；
  - 視窗只顯示一行錯誤 → 完整的錯誤經過寫進紀錄檔與紀錄分頁。
- 修正後同一組資料（使用者先用 APU Pick 淘汰 14 張，剩 120 張）：H 21、O 51、S 44 張整合，3 個 master 5368×3141，367 秒；
  flat 是 2/15 拍的、light 是 2/12～2/13，依規則不自動使用，提醒可手動選。
- 使用者回饋（同日）：FLAT 裡有其他濾鏡的 flat（L、R、G、B）、DARK 裡有 flat 用的短曝光 dark，別人也會這樣放；
  希望能自己指定哪些 light 用哪些校正檔。因此加入：
  - 「沒有 flat 時用最近一晚的」（預設關）；開啟後 H／O／S 用 2/15 的 flat，各扣 2 s／1 s／2.5 s 的 dark，暗角消失（816 秒）；
  - flat 的濾鏡必須完全相同；沒用到的校正檔改成資訊並寫出具體原因（警告從 12 條降到 5 條）；
  - 校正分頁可改 flat 扣除；檔案分頁可對個別 light 指定校正檔。

### 10.5 APU Astro 整合版的建議（2026-10-09）
APU Astro 整合版（Qt，直接呼叫 `apu_photons`）用 0.2.0.dev1 實測後提了 4 項，全部做了（§2 的 8～11）：
- **master 整張是 0**：原因是 Stage 5 的權重。縮放 0 的變換讓 FWHM 變 0、那張權重無限大，正規化後其他每張的權重都變 0，
  整合時分母是 0，每個像素都是 NaN，存檔變 0。APU Processing 在 NGC2264（`E:\AstroPhotography\Christmas Tree`，
  Ha 13／OIII 24／SII 15，只有 light）遇到。0.2.0.dev1 重跑已不重現（縮放檢查擋掉，§10.4），仍加三道防呆：
  權重算不出來的排除、與參考重疊不到 30% 判對齊失敗、整合結果沒有有效像素的組不輸出。
- **Stage 4 很慢、沒有進度**：背景位置改在工作行程裡算；NGC2264 52 張的 scale、offset、權重與改之前完全相同。
- **建 master 校正檔太慢**：見 Stage 1 的效能。NGC1499（20 + 12 張，dark 40 張）整次 167 秒 → 86 秒。
- **Local normalization**（選用，預設關閉）：
  - 合成資料（每張加不同方向的線性梯度，約 8σ）：成品的左右梯度 −170 → −2（對齊到參考 frame 的無梯度背景），
    平均剔除比例 2.4% → 0.6%（CFA＋drizzle：5.2% → 2.1%）。
  - 實拍沒有看到差別：NGC2264（一晚）與 NGC 1893（`E:\AstroPhotography\NGC 1893`，ASI183MC，四晚 114 張）
    的每晚剔除比例、成品雜訊都幾乎相同。NGC 1893 各張的 offset 面起伏 30～160 ADU，約在單張雜訊的 1σ 以內，
    全域正規化的剔除本來就沒有被梯度誤導。所以**預設維持全域**；梯度差到數個 σ（強光害、月光、不同季節）時才會有差。
  - NGC2264 剔除 35～70% 的是過雲的片（星點只剩參考的 1/4～1/21），局部正規化救不了；這些片的權重已自動降到 0.0002 以下。
  - 還沒在 `G:\NGC2244`（兩晚 SHO）上試：當時 G: 沒有接上。
- 進度：沒有加新的階段。`masters` 階段現在帶 done／total（這個 master 已整合的列數）；介面的剩餘時間在同一階段重新開始時重新計時。

### 10.6 Seestar 的優化（2026-10-15）
- 測試資料：`C:\Users\justi\Downloads\M63_339_20s_IRCUT_S50`（Seestar S50，IMX462，1080×1920 直式，GRBG，2.39″/px，
  20 s × 339 張、赤道儀模式，沒有 dark／flat）；使用者先用 APU Pick 淘汰 99 張，剩 240 張。
- 原本就正常：顏色正確（`BAYERPAT=GRBG`、沒有 `ROWORDER`）、背景沒有熱像素殘留或 walking noise（每張之間飄 ±100 px，等於自帶 dither）。
- 改了（成品與改之前**逐位元相同**）：
  1. 沒有 dark 時不依溫度分校正組：4 組、8 條重複提醒 → 1 組、2 條（Stage 1）；
  2. 對齊分給多個行程（`register.register_many`，每張用相同的隨機數種子）；
  3. 解馬賽克改用跨步切片取各色像素，不再每次在 CPU 上建整張的顏色遮罩（GPU 上每段每張 25 ms → 0.7 ms）；
  4. 單張熱像素修正的 3×3 中位數改用比較網路（與 scipy 結果相同，快約 4 倍）；背景位置也改用跨步切片取樣（順序不變）。
- 時間（240 張、Drizzle 1×、RTX 3090）：

| 階段 | 之前 | 之後 |
|---|---|---|
| 校正與找星 | 39 秒 | 21 秒 |
| 對齊 | 29 秒 | 6 秒 |
| 整合 | 31 秒 | 15 秒 |
| Drizzle | 22 秒 | 9 秒 |
| 總計 | 123 秒 | 53 秒 |

- 校正與找星剩下的時間主要是找星（photutils，每張約 150 ms）與行程啟動（3～5 秒），6 核心的電腦開到 6 個行程以上就不會再快。
- 2026-10-16 接著做了（不只 Seestar，任何相機都適用）：
  - 已經疊好的成品不再疊一次（Stage 0；沒有 Seestar `Stacked_*.fit` 的樣本，依檔名與 `STACKCNT`／`NCOMBINE`／三通道判斷）；
  - 結果裡的建議（§6.3）：這組的天亮前 4 張判為「大片被剔除」，建議開局部正規化；開了以後（3 階）這 4 張的剔除從 8～21% 降到 1～2%，
    不再列為可疑，全部的平均剔除 1.45% → 1.25%；另外提示適合 Drizzle 1×、裁切後只剩 81%；
  - 局部正規化改用 3 階多項式（Stage 4）；
  - 雙窄帶濾鏡另存 Ha／OIII（Stage 8；原列 V1 的 Channel Separation 的一部分）。還沒有 LP 實拍資料驗證，只用合成資料測過數值。
  - 「載入 Recipe…」移到上方標題列（檔案分頁的工具列太擠，「加入」被擠掉、「載入 Recipe」被截成「載入 Rec」）。

### 10.7 0.2.1：打包版 GPU 建 master 失敗（2026-10-26）
- APU Astro 整合版（內含 Photons）的使用者開 GPU 疊圖，建 master dark 時失敗，畫面只顯示
  `PermissionError: [WinError 32] … apu_photons_*.npy`。整合版 0.1.4 先修好，交接過來（Photons 0.2.0 有同樣的問題）。
- 原因一：CuPy 14 用 NVRTC 編譯 kernel 時要 CUDA 標頭檔（用 `cuda.pathfinder` 找：site-packages → conda → `CUDA_PATH` → 探測系統），
  打包版只包了 DLL（NVRTC 12.9）沒包標頭檔：
  - 使用者裝了比 12.8 舊的 CUDA Toolkit → 用到舊標頭檔，編譯失敗（`__nv_fp8_e8m0` incomplete type，42 個錯誤）；
  - 沒裝 CUDA Toolkit → 最後一步「探測系統」開子行程，打包版的子行程是 Photons 自己的 exe，10 秒後逾時失敗（2026-10-26 在這台重現）；
  - 不只建 master：只有 light 時，GPU 整合第一次編譯 kernel 也一樣失敗（用 0.2.0 的 exe 只給 light 重現，錯在 `integrate.warp_band`）。
    也就是 0.2.0 在 Windows 上，只要開 GPU、電腦沒裝 12.8 以上的 CUDA Toolkit，疊圖都會失敗；暫時的解法是關掉「使用 GPU」；
  - 這台裝了 CUDA 12.9（與 NVRTC 同版），所以發布前的冒煙測試沒抓到。
- 原因二：失敗時 traceback 還抓著暫存 memmap，Windows 刪不掉暫存檔，`WinError 32` 蓋掉真正的錯誤。
- 修正（與整合版相同）：打包時把 `nvidia/cuda_runtime/include`（約 4.5 MB，與 NVRTC 同版）包進去，啟動時 `CUDA_PATH` 指過去；
  建 master 出錯時先 `traceback.clear_frames` 放掉 memmap 再刪暫存檔。
- 冒煙測試加強：合成資料加 dark、flat（要建 master），而且在模擬沒有 CUDA Toolkit 的環境跑（`CUDA_PATH` 指到空資料夾、PATH 拿掉 CUDA、
  `CUPY_CACHE_DIR` 用全新資料夾），GPU 那次必須新編出 kernel 才算通過。打包進入點另加 `--cli`，可以用打包好的程式跑命令列。
- 驗證：0.2.0 的 exe 在這個環境重現失敗；0.2.1 的冒煙測試 CPU／GPU 各建 2 個 master、新編 108 個 kernel；
  用 0.2.1 的 exe 在同樣環境開 GPU 疊 NGC1499（40 張 dark），master dark 建成、新編 81 個 kernel，全程 95 秒。


### 10.8 0.2.2：Mac 實機測 0.2.1 的回報（2026-10-31）
Mac 機用 Release `v0.2.1` 的 macos-arm64 實測（2026-10-27），回報 6 項，都對照程式碼確認後修正：
- **沒有經度時觀測夜在 UTC 中午切**：台灣等於晚上 8 點切換，晚上 7 點拍的 flat 算到前一晚、配不到 light，8 點前開拍的 light 也會拆成兩晚。
  改成 `SITELONG` → 沒有時用**電腦的時區**（依拍攝當天的時差，夏令時間也對）。不採用「24 小時內算同一晚」：連續兩晚的 flat 會混在一起。
  限制：在其他時區拍、又沒寫經度的資料會算錯（少見）。附帶影響：沒有經度的資料觀測夜可能和以前不同，舊 recipe 對這些校正組的手動修改可能對不上。
  測試一律固定時區（`tests/conftest.py`），不依賴跑測試那台的時區。
- **Mac 上清單捲動慢**：Treeview 用 Tk 內建捲動，Mac 的 delta 很小。Mac 上照 delta 大小捲（與右側面板同一套），Windows 不變。
- **換語言後檔案清單的分組全部收合、選取消失**：重建前存下展開的分組與選取，重建後還原；平常重新整理清單時也保留選取。
- **Mac 中文介面時系統文字是英文**：Tk 的語系跟著介面語言（`::msgcat::mclocale`）。Tk 內建只有簡體，而且「&Yes」翻成「确定」，
  所以繁中的對話框按鈕自己補。蘋果選單（Services、Hide、Quit）是否跟著要 Mac 確認（可能跟系統語言走）。
- **Mac 下拉選單展開時箭頭是白方塊**：`Dark.TCombobox` 補 pressed／active／disabled 狀態的背景與箭頭顏色。
- **資料很小時比 dev1 慢**：開行程池（spawn）本身要 1～2 秒。只有 1 段時直接在主行程做（建 master、整合、drizzle）；
  效能設成自動、張數 × 像素少於 40 MP 時，校正與找星不開行程池。手動指定行程數時照指定的（冒煙測試與 test_backends 仍測得到多行程）。

### 10.9 磁碟管理與新版本提醒（2026-11-13，0.3.0）
檢查專案後做的兩項（其他建議見對話紀錄，尚未做）：

**磁碟管理**（`cache.py`）
- **建 master 的暫存檔改放快取的 `tmp/`**：以前放系統暫存資料夾（通常是 C 槽），整疊校正檔是一個 memmap（313 張 dark 約 20 GB 以上）；
  檔名又用每次啟動都不同的 `hash()`，被強制結束後留下的檔案不會被覆蓋。現在用 `mkstemp` 取名、放在輸出資料夾那顆磁碟。
- **清掉中斷留下的暫存檔**：每次開跑清快取 `tmp/` 與系統暫存資料夾裡舊版的 `apu_photons_*.npy`，只刪超過 6 小時沒動的
  （Mac 上刪掉另一個執行中的 Photons 正在用的檔案會讓它的工作行程開不了檔）。
- **清除快取**：介面「輸出」那組的「清除快取」按鈕與大小（正式疊圖與試跑的快取一起算），CLI `apu-photons clear-cache -o 輸出資料夾`。
  只刪 Photons 建立的子資料夾（calibrated、masters、groups、tmp）：`--cache` 可能指到使用者自己的資料夾。
  大小只在換輸出資料夾、疊圖結束、清除後重算。
- **磁碟空間檢查**：寫 master 暫存檔、校正後的 frame（只算還沒有快取的）、整合工作檔（master＋剔除遮罩）、Drizzle 工作檔之前，
  空間不夠（另留 200 MB）就報錯並說明需要多少、剩多少。這裡不照「只提醒、照樣執行」：寫到一半才滿，錯誤訊息看不出原因，還留下半成品。

**新版本提醒**（`update.py`，照 APU Processing 移植，APU Astro 的那份相同）
- 開啟 1.5 秒後在背景查 GitHub 最新的 Release（不含預覽版），一天最多連一次，結果存在設定檔；沒網路、被擋都安靜略過。只查、不自己下載。
- 有新版時頂部版號旁出現藍色「↓ 新版 vX.Y.Z」，按一下用瀏覽器下載這台電腦對應的 zip（Release 上還沒有就開 Release 頁面）。
- 開關：Windows 沒有選單列，按一下版號跳出小選單（開啟時檢查新版本、下載頁面）；Mac 另外在「輔助說明」選單。設定 `check_updates=false`。
- `check_for_updates()` 由獨立版的 `main()` 呼叫；嵌在 APU Astro 裡時不會自己查。版本號不是純數字（例如 `.dev1`）時不提醒。

### 10.10 0.3.0（2026-11-14）
§10.9 的兩項加上以下各項，一起發布成 0.3.0。

**修正**
- **參考 frame 用路徑比對**：`Settings.reference` 接受完整路徑或檔名，先比路徑；不同晚的資料夾有同名檔（相機 RAW 的 `IMG_0001.CR2`）時
  只比檔名會指到別張。recipe 的 `align_groups` 多一個 `reference_path`（`reference_frame` 照舊是檔名），載入時優先用路徑；0.2 的 recipe 只有檔名，照樣可用。
  可疑片（`suspicious_frames`）在同一組裡有同名檔時寫成「資料夾/檔名」。
- **16-bit 輸出記錄縮放**：header 加 `LINMIN`、`LINMAX`，線性值 = LINMIN + 像素值 × (LINMAX − LINMIN) / 65535。像素資料與以前相同。
- 英文介面「目標名稱」的說明太長被切掉：改成換行。

**Drizzle**
- **每張只累加一次**：以前每個 drop 位移 (dy, dx) 各做兩次 `bincount`，每次都配置並掃過整條輸出；現在先收集再累加一次。
  另外只看 drop 碰得到的格子（pixfrac 0.9、2× 時是 3×3，以前看 5×5）。
  實測一條 1200 列的輸出（8 張 3000 寬）：CPU 2× 彩色 20.0 → 8.6 秒、1× 彩色 7.5 → 5.5 秒、2× 單色 12.2 → 7.6 秒；GPU 0.47 → 0.28 秒。
  結果與以前差在浮點誤差（相對 4×10⁻⁷ 以內）。每個輸入像素的暫存估計從 150 改成 400 bytes（記憶體上限相同時每條列數較少）。
- **輸出階段少留幾份**：weight 先存檔放掉、補洞直接改在原本的陣列上、`write_fits` 不再多複製一次。大感光元件 2× 彩色的峰值記憶體會降低，沒有實際量過。

**內插限幅（預設開，會改變輸出數值）**
- 三次樣條在很陡的地方會衝到比周圍低。合成資料量到的（背景雜訊 15 ADU）：欠取樣的星（FWHM 1.5 px）旁低於天空 509 ADU（34σ）、
  飽和星 160 ADU（11σ）、殘留的熱像素 413 ADU；取樣足夠的星（FWHM 3 px）沒有。疊起來就是亮星旁一圈暗環。
- 做法（`integrate._clamp_floor`）：亮星、熱像素附近，內插結果不低於來源 3×3 鄰近像素的最小值。只限低的那一側，峰值不被削。
  「附近」的判斷：約 10×10 像素內的最大 − 最小超過背景雜訊的 8 倍（在 2×2 合併的半解析度上算）。雜訊用找星時量的（整張一個值，結果才與怎麼分段無關）。
- 不能整張都限：一開始這樣做，解馬賽克後的彩色資料連背景都被墊高，各張的剔除比例變多。現在只有雜訊的背景完全不動（測試有驗）。
- 影響：有軌跡的那張剔除比例略降（軌跡兩側的過衝以前被當成低端離群值）；欠取樣的星總亮度會多幾個百分點（負的那圈沒了）。
  CPU 的變形步驟慢約三成（6000×1000 的一段：單色 0.60 → 0.80 秒、彩色 1.62 → 2.25 秒）。
- 可以關：`Settings.clamp=False`、CLI `--no-clamp`、介面「疊圖」的「抑制亮星暗環」。載入 0.2 的 recipe「完全重現」時自動關。
- Drizzle 不做內插，不受影響。

**畸變修正（選用，預設關；只用合成資料驗證過）**
- 相似變換之外再加 2～3 階多項式（`register.fit_distortion`）：frame → 參考 = m·p + 多項式(p)。
  用途：廣角鏡頭而各張位移很大（沒導星的漂移、拼接）、合併不同光學系統。同一套器材、位移只有幾十個像素時用不到。
- 用配對到的星擬合，每擬合一次能多配到角落的星，重複 4 次；第一次只用 2 階（星只在中間時 3 階外插不穩），配對 40 顆以上才用 3 階，20 顆以下不做。
  沒有比相似變換好、修正量超過對角線 5%、反向對不回來（0.25 px）時不用，那張照舊只用相似變換。
- 整合用反向的多項式逐點取樣（`map_coordinates`，比仿射慢，只有有修正的 frame 這樣做）；drizzle 用正向的。讀檔範圍多讀最大修正量的 1.5 倍。
  `Frame.transform` 仍是相似變換（重疊、裁切、局部正規化、權重都用它）。
- 合成資料（徑向畸變 2%、位移約 40 px）：對齊殘差 0.52～0.67 → 0.09～0.12 px，配對數相同或略多。**還沒有實拍的廣角資料驗證。**
- `Settings.distortion`、CLI `--distortion`、介面「疊圖」的「畸變修正」。recipe 的 `stages.registration.model` 是 `similarity+polynomial`。
- 開啟時對齊階段的殘差門檻先放寬到配對半徑（2 px），修正後再用原本的 1 px 把關。

**工程**
- `ruff`（`pyproject.toml`：E、F、W、I、B；不檢查行寬，ruff 把中文字算兩格）。掃出並修掉：未使用的 import 與迴圈變數、import 排序。
- `packaging/constraints.txt`：打包與測試用的套件版本（Windows 開發機測過的）；兩個打包 workflow 與測試 workflow 都用 `-c`。
  rawpy 不鎖（0.27.1 沒有 Intel Mac 的 wheel）。
- `.github/workflows/test.yml`：推上 master 或開 PR、而且改到程式／測試／套件設定時，在雲端 Linux 跑 ruff 與核心測試（不含視窗與 GPU）。

**檢查時看到、還沒處理的**
- `run()` 的預設 `echo=print` 在 cp950 主控台會因為「″」等字元編碼失敗（CLI 與介面不受影響，直接呼叫引擎時要自己給 echo 或設 `PYTHONUTF8=1`）。
- 剔除代碼 `SATURATED`、`COSMETIC` 有定義但沒有用到。

### 10.11 富士 X-Trans（2026-11-18）
以前讀到不是 2×2 的 RAW 就報錯。實拍資料：`D:\Astro\Fuji`，Fujifilm X-E5（X-Trans 5，7752×5178）＋ XF23mm F2.8，
51 張 20 秒 ISO 1600，沒有校正檔；同一資料夾有 PixInsight WBPP 的結果可對照。

**排列的表示**：`BAYERPAT` 寫 36 個字（列優先，例如 `GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG`，與 PixInsight 紀錄的相同），
`XBAYROFF`／`YBAYROFF` 以 6 取餘數。共用工具在 `cfa.py`（週期、通道表、同色鄰點、3×3 合併的起點）。Bayer 的每一條路徑都沒改，輸出逐位元相同。

**解馬賽克：色差內插（`debayer.xtrans_colordiff`）**
- 先用 3×3 正規化卷積內插完整的綠（每個 3×3 都有綠），再用 7×7 正規化卷積內插 R−G、B−G，加回綠；原本是這個顏色的像素保持原值。
  核是可分離的二項式，CPU 與 GPU 共用（GPU 與 CPU 差 2×10⁻⁴ ADU 以內）。
- **內插前先套相機白平衡、內插後除回去**（RAW 的 `camera_whitebalance` 記成 header `WBGAINR`／`WBGAINB`，只給解馬賽克用，輸出仍是原始色彩；
  LibRaw 也是先套白平衡才解馬賽克）。不套時，原始資料的紅只有綠的 0.45 倍，R−G 在星點是陡的負峰，平滑後紅藍比綠窄，
  疊好的亮星周圍有一圈綠（實拍第一次疊就看到）。FITS 沒有這兩個欄位時不調整（會有輕微綠圈）。
- 比較（X-E5 一張、約 3000 顆星；全部都套白平衡、在白平衡後的空間量；數值越小越好）：

  | 做法 | 星點寬度（動差） | 星點色彩形狀誤差 | 背景亮度雜訊 | 背景彩色雜訊 R−G／B−G |
  |---|---|---|---|---|
  | 各色分別正規化卷積 5×5 | 5.84 | 0.359 | 20.9 | 42.6／37.8 |
  | 色差內插，不套白平衡 | 5.95 | 0.379 | 36.1 | 40.6／30.0 |
  | **色差內插＋白平衡（採用）** | 5.86 | 0.249 | **28.2** | **30.4／25.8** |
  | LibRaw VNG＋白平衡 | 6.03 | 0.227 | 35.5 | 32.6／28.7 |
  | LibRaw Markesteijn 3-pass＋白平衡 | 5.90 | **0.223** | 30.7 | 35.5／31.0 |

  與 Markesteijn 互有勝負：一樣銳利、雜訊較低、背景沒有迷宮紋；星點的色彩形狀 Markesteijn 好約一成。
  （一開始的比較沒套白平衡，用的色邊指標會把原始色彩本身的差異算進去，誤以為色邊只有 Markesteijn 的一半，已更正。）
  LibRaw 可以吃校正後寫回的資料（試過可行），但只有 CPU、要重讀 RAF、要壓成 16-bit 整數，不用。
  Markesteijn 的程式只存在 dcraw／LibRaw／darktable／RawTherapee（GPL 等），自己移植有授權問題；色差內插是通用做法。
  之後若要再提升星點色彩，方向是在色差內插加上方向判斷（不是換成 Markesteijn）。

**其他各段**
- 熱像素（`calibration._cosmetic_xtrans`、`_hot_from_dark_xtrans`）：每個 6×6 位置一個平面，鄰點是 5×5 內的同色像素
  （紅藍 4～6 個、綠更多）。不能像 Bayer 在平面上取 3×3：同位置相隔 6 像素，星點核心會被當成熱像素。邊緣用「最靠邊的週期平移複製」補，顏色不錯位。
- 找星：3×3 合併（6×6 切成的四個 3×3 都是 2 紅 5 綠 2 藍），起點依排列找（`cfa.bin_origin`）。合併讓 FWHM 偏大（3 會量成約 3.6），
  X-Trans 扣回合併增加的變異數 (k²−1)/12；Bayer 2×2 的偏差照舊不扣（既有的 FWHM 與權重不變）。內插限幅的雜訊門檻乘 3（Bayer 乘 2）。
- 平場正規化、背景位置、局部正規化的背景格點：照顏色（或 36 個位置）分開算；格子約 256 原始像素，與 Bayer 相同。
- 整合讀檔的起點對齊 6；CFA Drizzle 的顏色查表改成 6×6。雙窄帶的 OIII 依感光元件上的像素數加權（Bayer 2:1、X-Trans 20:8）。

**實拍驗收（`D:\Astro\Fuji_APUPhotons`，CFA Drizzle 1×）**
- 預設（只用相似變換）：51 張只有 5 張對上，其餘殘差 1.04～1.35 px 超過 1 px 門檻。沒追蹤的 23mm 廣角，18 分鐘內天空漂移約 600 px，
  廣角的畸變讓相似變換對不準（不是 X-Trans 的問題）。
- `--distortion`：51 張全部對上，殘差 0.51～0.58 px，171 秒（RTX 3090，校正已快取）。這也是畸變修正第一次用實拍廣角資料驗證。
  之後可考慮：相似變換對不上而殘差只略超過門檻時，提醒使用者開畸變修正。
- 找星精度：同兩張用 3×3 合併找星對齊殘差 0.71 px，改用全解析度亮度反而 1.13 px，所以維持 3×3。
- 與 PixInsight WBPP 的成品（VNG 解馬賽克、投影變換、沒有畸變修正）比，同一批約 2800 顆配對星的 FWHM：
  一般疊圖是 PI 的 1.022 倍、Drizzle 1× 是 1.037 倍。星點峰值 SNR：PI 72、一般疊圖 69、Drizzle 80。
  （沒套白平衡那次的一般疊圖是 0.951 倍：紅藍被內插得太窄，看起來較銳利，其實是綠圈的來源。）

**沒做的**
- 對焦像素（PDAF）：收光略少，扣 dark／bias 後中央可能出現方形（Siril 有 `-fix_xtrans`，要逐機型座標，論壇說只支援到 X-Trans III）。
  這組 light 51 張平均後，列與欄的平均在約 1% 雜訊下沒有 6σ 的異常；沒有 X-E5 的 dark／bias 可以驗證，等有資料再用資料偵測。
- 已解馬賽克的 DNG、其他非 2×2／6×6 的排列，照舊報錯。

### 10.12 畫質評測工具（2026-11-19）
`python -m apu_photons.benchmark 參考.xisf 成品.fits [...] --labels … --json …`（`benchmark.py`，開發用，不在 GUI、不進打包）。
第一張是參考（通常是 PixInsight WBPP 的 master），其餘逐張與它比。讀 FITS 與 XISF（不壓縮、zlib、zlib+sh；lz4 要先在 PI 存成不壓縮）。

**做法**
- 背景：16×16 區塊中位數 → 5×5 中位數 → 雙線性放大。不用「每 8 點取一點、區塊複製」：取樣點的雜訊會原封不動進到合併後的雜訊
  （合併 8×8 的雜訊被高估約 40%），區塊台階會被當成橫線直線。
- 星點遮罩只遮點狀光源（四個方向二次微分的最小值；直線沿線方向是平的，不會被遮），依亮度遮圓。
  用門檻遮亮處時，2～3σ 的直線會碎成小段被遮掉，越亮的線反而分數越低。
- 星點：峰值 ≥30σ、低於最亮的一半，從各亮度均勻抽最多 4000 顆；FWHM 用與引擎相同的自適應高斯加權二階矩，偏心率由同一組二階矩去掉窗的影響。
- 配對：最亮 300 顆用三角形配對求相似變換（會試上下翻轉，Drizzle 2× 也行），再擬合 3 階多項式容忍兩邊畸變處理不同，2 px 內配對。
  FWHM 換成參考的像素；亮度比例用配對星的光通量（表面亮度，除以像素面積比）。
- 雜訊兩種：逐像素，與 **8×8 合併後**（換回單一像素尺度；不相關雜訊時兩者相同）。內插讓相鄰像素雜訊相關，逐像素雜訊與星點峰值 SNR 會被高估。
  半像素雙線性平移：逐像素 0.50 倍、合併後 0.93 倍（理論 0.94），所以合併後的才是暗弱細節真正看到的。
- 熱像素殘留：比「FWHM 一半的高斯星點」還尖的 10σ 尖點；其中另外兩個色版都 <3σ 的（只在單一色版）；10σ 的負向孤立點。
  只看單一色版會把發射星雲的小結算進來，所以也要求比星點尖。JSON 的 `examples` 列出各類最明顯的 10 個位置。
- 振鈴：最亮 40 顆星（含飽和）的方位角中位數輪廓，最低點低於背景幾個 σ（負值＝沒有暗環）。
- 直線：遮星後縮小 4 倍，每 1° 沿直線加總，顯著度＝去掉緩慢起伏後的 robust z。斜線（衛星軌跡）與水平／垂直（±2°，條紋或裁切邊）分開。
  合成資料：乾淨 4.9～6.6；每像素 1σ 寬約 2.5 px 的線 9.7、2σ 19；整欄 +2.5σ 26。JSON 有線上一點的座標，可回頭看是什麼。
- 測試：`tests/test_benchmark.py` 12 個（同圖比值為 1、模糊、Drizzle 2×＋平移＋翻轉＋亮度單位、雜訊、熱冷像素、暗環、軌跡位置、條紋、
  內插平滑、XISF 讀檔、命令列）。

**實拍重現（同一批配對星，參考＝PI WBPP master）**

| 資料 | 成品 | FWHM ÷ PI | 星點峰值 SNR ÷ PI | 逐像素雜訊 ÷ PI | 合併 8×8 雜訊 ÷ PI |
|---|---|---|---|---|---|
| NGC 1893（ASI183MC 114 張） | PI Drizzle 1× | 1.027 | 0.92 | 1.03 | 1.03 |
| | Photons 一般疊圖 | **1.054** | 1.44 | 0.61 | **0.94** |
| | Photons Drizzle 1× | 1.008 | 0.96 | 1.01 | 1.02 |
| | 一般疊圖、不加權 | 1.101 | 1.26 | 0.64 | 0.98 |
| | 一般疊圖、權重 FWHM⁴（實驗） | 1.047 | 1.43 | 0.62 | 0.95 |
| 富士 X-E5（51 張，`--distortion`） | Photons 一般疊圖 | **1.022** | 1.19 | 0.80 | 0.99 |
| | Photons Drizzle 1× | 1.046 | 1.08 | 0.87 | 1.00 |

- 一般疊圖的 FWHM 比值與之前手動比的相同（1.054、1.101、1.047、1.022）。Drizzle 與之前不同（NGC 1893 0.983 → 1.008、富士 1.037 → 1.046）：
  之前從 Photons 這邊選星、在 PI 的對應位置量，也沒排除邊緣與很亮的星；現在兩邊各自找星再配對。以新工具的數字為準。
- **更正**：之前說一般疊圖的星點峰值 SNR 是 PI 的 1.41 倍，那主要是內插把逐像素雜訊壓低（逐像素雜訊只有 PI 的 0.61 倍）。
  合併 8×8 後雜訊是 PI 的 0.94 倍，而半像素雙線性平滑本身就會讓這個數字變成約 0.93 倍，所以**實際雜訊與 PI 大致相同，沒有明顯優勢**。
- 斜線與水平／垂直線的顯著度在 PI 與 Photons 都很高，而且差不多：NGC 1893 的斜線 23～29，各成品是天空的同一條（PI 28°，
  Photons 的影像上下翻轉又裁切，換算後是同一位置）；富士的水平／垂直線 95～99（位置沒有記錄，沒確認是否同一條）。
  是資料本身的結構（星雲、所有軟體都沒剔除掉的軌跡、感光元件條紋），不是 Photons 造成的。這兩項只適合比相對大小。
- 熱像素類的計數：NGC 1893 單一色版的尖點各成品都是 0（改規則前 Photons 有 1.4／MP，看位置是紅色版的星雲小結，不是熱像素）；
  比星點尖的尖點 Photons 一般疊圖 1.9／MP、PI 1.0／MP，**是什麼還沒逐一確認**。
  富士的尖點數（PI 141、Photons 398、Drizzle 1226／MP）不可靠：星點拖成長條（偏心率 0.92），Drizzle 51 張的雜訊又不是高斯分布。**還沒逐一確認**。
- 振鈴：都沒有明顯暗環（最深 0.3σ 左右）。

### 10.13 0.4.1：同分時的參考張選擇改為固定規則（2026-11-21）

APU Astro Studio 的契約測試在雲端 macOS（ARM）與 Windows（x86）疊同一組合成資料，發現選參考張的排名（`engine._rank_frames`）
在同分時不固定：各項名次用兩次 `np.argsort`（預設的不穩定排序）算，同值的名次依排序實作而定，numpy 在 x86 與 ARM
用的排序實作不同。0.4.1 改成：

- **選參考張**：同一個值同一個名次（比它好的有幾張）；總分同分時依序比 FWHM → 檔名 → 完整路徑。結果跟輸入順序、排序演算法都無關
- **找星**（`stars.detect`）：由亮到暗排序時，同亮度的星依 y、x 排（以前 astropy `Table.sort` 不穩定），
  影響量 FWHM 用的前 `SHAPE_STARS` 顆與對齊用的三角形
- **三角形頂點**（`register._triangles`）：對邊一樣長（等腰）時頂點順序固定（穩定排序）
- **合併器材時的參考網格**（`engine._grid_train`）：像素尺度／焦長同分時依光學系統編號，不依清單順序
- 評測工具（`benchmark.py`）的星點排序也改成穩定排序

檢查過、不用改的：`np.argmax`／`np.argmin`（同分時固定取第一個，順序本身已固定：`register` 的投票、`_crop_box` 的邊）、
`combine.py` 的 `sort`（排的是像素值，同值對調結果一樣）、ingest／GUI 的 `sorted`（鍵都含檔名或編號）。

沒有同分時結果不變；同分時（例如兩張品質完全一樣）可能選到跟 0.4.0 不同的參考張。測試：`tests/test_rank.py`（5 個，
故意做出同分，每種輸入順序都要選到同一張；0.4.0 的程式 5 個都失敗）。
跨平台（ARM 對 x86）不可能逐位元相同：Background2D 的 sigma clipping 與 FWHM 疊代（收斂門檻 1e-3）會把浮點最後幾位的差
放大到背景、FWHM 相對 5e-4～1e-3，master 星核最大差約峰值的 1e-3；離散的決定（參考張、配對星數、排除像素數）兩邊相同。

### 10.14 0.5.0：RCD＋白平衡解馬賽克、dark 配對、熱像素門檻（2026-11-24～25）

起因：彩色資料一般疊圖 FWHM 是 PixInsight WBPP 的 1.054～1.150 倍，單色只有 1.022 倍 → 主因是 bilinear 解馬賽克。
研究紀錄（9 組實拍、71＋9 次疊圖）在 `D:\Astro\Photons_research\RESULTS_2026-11-22.md`。

**解馬賽克（`debayer.py`）**：Bayer 改成 RCD（Ratio Corrected Demosaicing v2.3），X-Trans 照舊用色差內插。
- **先乘星點白平衡、解馬賽克、再除回去**（`bayer_wb`）。白平衡由每張 frame 的星點測光算 G/R、G/B（`star_white_balance`，
  在 prepare 的工作行程算，存在 `Frame.star_wb`）。Photons 的 flat 是每色各自正規化，保留了感光元件原本的色彩比例；
  DSLR 這種紅只有綠 1/4 的資料直接做色差類解馬賽克會改星色（IC434 紅 ×1.85），而且每張剔除比例的中位數變成兩倍
- RCD 內部的比例用固定尺度 65535，分段讀取時多讀 `RCD_RADIUS`＝10 px 邊界 → 分段方式不影響結果
- 之前試的 Hamilton–Adams（HAlow，§ 分支前兩個 commit）已拿掉：它的「雜訊 0.75 倍」與剔除 ×1.89 都是沒加白平衡造成的
  （同一份分支程式只換回 bilinear 時，QC 與 0.4.1 完全相同 → GPU 分段等其他改動對結果沒有影響）
- **會改變輸出數值**（彩色資料），單色與 X-Trans 不變

**dark 配對（`ingest._rank`）**：曝光在容許範圍（0.5%）內、溫度（取整數 °C）相同時，優先張數多的一組。
Cygnus：300 秒 9 張與 301 秒 30 張都算吻合，以前 34 張 light 有 32 張配到 9 張的 master；現在都用 30 張那組。

**master dark 的熱像素門檻（`calibration._dark_sigma`）**：殘差 > 5σ。整數 RAW 合成後殘差大多剛好是 0，MAD 會低估甚至等於 0
（RedCat 的 302 秒 master 標了 303 萬個＝12.5%）。現在 MAD 小於「剔除極端值後的標準差」的一半時改用後者，下限是量化步長；
MAD 正常時逐位元不變。`ALGO_VERSION` 升為 `calib-3`，舊的校正快取會重建。

**評測工具（`benchmark.py`）**：高通背景只用有效像素算（以前有效範圍邊界會量出一排假的冷像素）。

**實拍驗證**（÷ WBPP master；L＝色彩比例對齊後的亮度 8×8 合併雜訊；剔除＝QC 每張剔除比例的中位數）：

| 資料 | FWHM bilinear → 分支 | L 雜訊 | R/G/B 雜訊 | 剔除 bilinear → 分支 |
|---|---|---|---|---|
| IC434（DSLR） | 1.150 → 0.964 | 0.985 | 0.99/1.07/1.20 | 0.52 → 0.41% |
| Cygnus | 1.121 → 0.938 | 1.220 → 1.064 | 1.05/1.19/1.23 | 1.14 → 0.79% |
| RedCat | 1.097 → 0.953 | 1.030 → 1.028 | 1.04/0.95/1.32 | 0.39 → 0.33% |
| IC405 | 1.133 → 1.007 | 1.033 | 1.08/1.00/1.11 | 0.95 → 0.61% |
| NGC1893 | 1.055 → 0.977 | 0.999 | 1.07/1.01/1.02 | 1.31 → 0.85% |
| SH2-308 | 1.100 → 0.965 | 1.026 | 1.00/1.03/1.11 | 2.51 → 2.07% |
| SH2-308G | 1.082 → 0.958 | 1.022 | 1.03/1.04/1.09 | 0.96 → 0.75% |
| M45 | 1.089 → 0.977 | 1.007 | 1.20/1.02/1.04 | 0.83 → 0.65% |
| ZTF | 1.087 → 0.965 | 0.968 | 0.99/1.09/1.20 | 0.94 → 0.71% |

- FWHM 9 組有 8 組比 WBPP 細（0.938～0.977），IC405 1.007；剔除全部變少
- 背景色偏（`bgshape.py`，跟 bilinear 比 |R−G|、|B−G| 的 p95）：最多多 0.3 個百分點（RedCat R−G 3.10 → 3.32%），門檻 0.5，全過
- 熱像素（sharp／single-channel peaks）全部 ≤ WBPP；RedCat 熱像素 303 萬 → 63 萬，藍色雜訊 1.69 → 1.32
- 分支內建的結果與研究時執行期替換的 rcd＋wb 幾乎相同（差 ≤0.002；Cygnus、RedCat 另外吃到 dark 配對與熱像素門檻的改善）
- 單色資料沒有解馬賽克，不受影響

**還沒解決**：
- 紅或藍單色雜訊仍是 WBPP 的 1.1～1.3 倍（IC434／ZTF 藍、M45 紅、Cygnus／RedCat 藍），亮度雜訊與 WBPP 相同 → 可能是色版各自的剔除或權重，沒查
- RedCat 冷像素 19.1／MP，WBPP 14.3（新量法；多在亮核心）
- Cygnus 亮度雜訊仍多 6%：推測 WBPP 把兩組 dark（39 張）合成一份 master；另 1 張 gain 640 的 light 沒有 dark
- APU Astro 的契約測試要加彩色合成資料

### 10.15 RAW light 配含黑階的 master（2026-12-08，0.5.1）

- 問題：`imageio._load_raw` 讀相機 RAW 時扣掉黑階，但做好的 master（PixInsight、Siril 從 RAW 建）讀進來不扣。
  light 會被多扣一次黑階再除以 flat。IC434（Sony ARW，黑階 512）用 WBPP 的 master 實跑：59 張只對齊 1 張，
  整個疊圖失敗（「沒有任何一組有足夠的 frame 可以整合」），看不出原因。
- 修正：light 是 RAW 時讀出每個像素的黑階（`imageio.raw_black_map`），`MasterBuilder.get(..., black=)`：
  bias／dark 不是 RAW、尺寸相同、中位數有黑階的一半以上 → 扣掉黑階並記 `msg.master_black`。
  RAW 的校正檔（讀進來已扣過）不動；RAW flat 要扣的 bias／dark 用扣過黑階的；FITS flat 配 FITS bias 照舊（黑階本來就抵消）。
- `ALGO_VERSION` 升為 `calib-4`（校正快取重建一次）。測試 `tests/test_raw_black.py`（6 個）。
- 研究背景：紅／藍雜訊 1.1～1.3 倍 WBPP 已查明是評測方式的假象（WBPP VNG 不加白平衡改星色，用星點定比例時放大 Photons 的雜訊；
  改用星雲背景定比例後各色都跟綠一致），不是 Photons 的問題；細節在 `D:\Astro\Photons_research\RESULTS_2026-11-22.md` 12-08 各節。

### 10.16 對外介面、設定檔、深空介面（0.5.1，2026-12-28）

來源是 APU Astro Studio 的交接第 10～13 項，加上使用者要求的介面重新設計。疊圖結果不變。

- **`api.py`**：給其他程式用的固定介面，不引用 tkinter。列出的名稱、參數、回傳欄位要改就升 minor 版號並寫進更新說明。
- **設定檔**：先寫 `settings.json.tmp`、fsync、再 `os.replace`；寫到一半當機，原本的檔案還是完整的。
- **載入紀錄不改使用者的設定**：套用期間不存；之後只存使用者自己改到的那幾項（`_known_params` 比對），濾鏡名稱同樣處理（`_save_aliases`）。
  面板上方顯示「目前用的是紀錄裡的設定」與「恢復我的設定」；恢復時檔案與校正配對不變。
- **介面**：左側步驟欄（檔案／校正／結果／紀錄，取代上方分頁標籤，照 APU 設計系統 §2 的骨架）、狀態列的階段進度（七格對應 `STAGES`；
  校正與整合一組一組重複，格子可能往回退）、面板改成卡片、自畫滑桿（有填色、可用左右鍵）、沒有檔案時的星空畫面。
  色票在 `darkroom.Darkroom`：底色帶低彩度的藍，**影像底仍是純黑**，文字對比都在 4.5:1 以上（停用的文字除外）。
- **與共用設計系統的差異**：`tokens.json` 是中性灰，這裡的底色與 accent（`#56c8f5`）不同，是使用者 2026-12-28 指定 Photons 先改。
  Pick／Processing／Studio 要不要跟進由使用者決定；元件的類別名稱與既有參數沒有改，移植時換色票即可。
