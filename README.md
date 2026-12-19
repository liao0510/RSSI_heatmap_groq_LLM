# RSSI Heatmap · GitHub Pages + Colab + Groq LLM（v7 Chat 完整地圖版）

## 架構與作業需求
- **GitHub Pages**：`index.html` 和 `assets/` 提供靜態地圖、RSSI 與覆蓋率計算、左側 Groq Agent 對話。
- **Colab FastAPI**：`backend/main.py` 接收完整前端地圖，在伺服器驗證合法位置、計算 RSSI 摘要，**上方單顆推薦傳精簡 JSON，下方 Chat 會附加完整無省略的矩形壓縮地圖**。
- **Groq**：`openai/gpt-oss-20b` 由 LLM 選 AP 候選 ID、回答地圖問題；Python 不做 Greedy 選址。
- **AI_AGENT_STYLE.md**：推薦固定三行，理由／備註各最多 20 字；先考慮全部剩餘 AP 的規劃。

## v7 修正重點（解決 Chat「缺少合法候選點」）
- **任何 `/api/chat` 請求都包含完整 `map_state` 與 `complete_layout`**，不再從 JSON 排除 `candidates`。
- `complete_layout` 的 `walls_rect`、`forbidden_rect`、`indoor_rect` 是**無損矩形編碼** `[x0,y0,x1,y1,value]`，完全重建原本 100×100 牆／禁放／室內矩陣，不會像 48 段摘要一樣省略牆壁。
- 如果輸入「目前AP1:(51,35)、AP2(21,35) 幫我分析剩餘三個AP的位置」，本次分析會使用明示的 AP 座標；若未指定則讀取前端實際已放的 AP。
- 多顆 AP 規劃自動使用專用嚴格 JSON Schema，Groq 一次選 `remaining` 個不同合法候選 ID，後端確認合法及不重複，再逐顆輸出 AP3/AP4/AP5 位置、理由、備註；不再受一般對話 100 字截斷限制。
- `POST /api/chat-map-state` 可在不呼叫 Groq 的情況下取得 Chat 真正附帶的完整地圖 JSON，方便檢查。
- Colab log 增加 `[Groq ChatMap]`，會顯示這次聊天確實附上候選點、AP 數和布局矩形數；成功 Groq 呼叫仍記錄 Token 數。

## 延續 v6 的 Token 精簡設定（上方單顆推薦）
- LLM 地圖用 `map=[寬,高,格長]`、`budget=[總,已放,剩餘]`、`aps=[[x,y],...]` 等短鍵結構。
- RSSI／牆壁 100×100 矩陣 **不直接傳給 LLM**：改為 10×10 的 100 組分區摘要，每組 `[牆%,合法可放%,弱訊號抽樣%]`。
- 牆體只傳最長、較具結構資訊的最多 48 段（`walls_partial` 說明省略情況）；**不是無損還原的完整牆體圖**，特殊細碎障礙可能被省略。
- 合法候選由 7×7（最多 49）減為 6×6（最多 36）個區域候選，不評估最佳分數；由 Groq 選最終 ID。
- 省略候選中的重複欄位，對話歷史最多最近 2 筆；**v7 聊天室不再省略候選清單**。
- Groq 每次成功回傳會記錄 `input / output / total / cached` Token；429 會顯示 `retry-after`（若 API 有提供）。

## 部署步驟
1. 將 ZIP 解壓後**內容**上傳到 `https://github.com/liao0510/RSSI_heatmap_groq_LLM` 根目錄，覆蓋舊版。不要將任何 API Key 上傳 GitHub。
2. GitHub Repo → Settings → Pages → Deploy from branch → `main` / `(root)`。
3. 開啟 `Colab_Run.ipynb`，Secrets 加入 `GROQ_API_KEY` 與 `NGROK_AUTHTOKEN`，允許 Notebook 讀取。
4. 執行 Notebook 第一格下載 GitHub 的新程式，再執行第二格啟動 FastAPI 與 ngrok。
5. 前端網址：`https://liao0510.github.io/RSSI_heatmap_groq_LLM/`。輸入第二格印出的 ngrok HTTPS URL →「連線」。
6. 放置 AP 或聊天後執行 Notebook 的「**查看 Groq Token 用量**」程式格，輸出如：`[Groq Tokens] model=... input=... output=... total=... cached=...`。

## 重要限制
- Token 以 Groq 實際 `response.usage` 為準；**JSON 縮小不代表每次必定減少相同數量 Token，也無法保證不再遭遇 429／413**。
- 模型仍可選錯適宜位置，或受到摘要資訊限制；後端會擋下非法座標，但不保證推薦達成全域最佳。
- 後端只提供 `/api/*` 和 `/docs`，ngrok 根路徑 `/` 預期回傳 404；前端只能從 GitHub Pages 開啟。
- 網頁可長期顯示，但 Colab 停止後 AI 離線；公開 ngrok 網址不具 API 存取控制，需留意 Groq 額度。
- Colab 重新執行第一格會刪除並重新 clone `/content/rssi_heatmap_project`；有本機修改請先備份。

## API 與離線測試
- `GET /api/health`
- `POST /api/map-state`：展示上方單顆推薦使用的**精簡**地圖 JSON（不耗 Groq Token）。
- `POST /api/chat-map-state`：展示下方聊天使用的完整無省略布局及合法候選點（不耗 Groq Token）。
- `POST /api/recommend`：LLM 依合法候選選址，回三行。
- `POST /api/chat`：一般問答也附上完整地圖；多 AP 問題使用專用規劃模式，一次輸出剩餘 AP。

```bash
pip install -r backend/requirements.txt
python -m backend.test_smoke
python -m backend.test_v7_chat
python -m uvicorn backend.main:app --port 8000
```

測試使用 Mock Groq 回應，不會消耗真正的 API 額度。

## 重要：更新 Colab 後端才能生效
此 ZIP 內的 `Colab_Run.ipynb` 第一格會從指定 GitHub Repo 重新 clone，因此**必須先把本 ZIP 內容覆蓋上傳到 Repository**，再重跑 Colab 第一格及第二格。只更新 GitHub Pages 的 HTML 或只更新 MD 都不能修正後端候選點缺失。

## 測試建議
1. 地圖選預設 `example1.json`，總 AP 設 5，放置 AP1 `(51,35)`、AP2 `(21,35)`。
2. 下方輸入「幫我分析剩餘三顆 AP 的位置分別要放哪裡」。
3. 應出現 AP3、AP4、AP5 各一組「位置、理由、備註」，而非「缺少候選清單」。
4. 亦可不在畫面上放置 AP，直接輸入「目前AP1:(51,35)、AP2(21,35)，幫我分析剩餘三顆AP位置」，此請求會使用明示座標，但不改動畫面。
5. 如出現 Groq API 429／413 或模型格式錯誤，屬於上游額度／生成限制，與是否已附上地圖是不同問題。**不承諾 Groq 在任何帳號限額、複雜地圖條件下都能成功產生結果。**
