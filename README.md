# RSSI Heatmap · GitHub Pages + Colab + Groq (v5)

## 架構
- **GitHub Pages**：根目錄 `index.html`、`assets/app.js`、`assets/style.css`、`assets/example1.json`。即使後端離線，RSSI 熱圖仍可使用。
- **Google Colab / Python FastAPI**：`backend/main.py`，接收地圖 JSON、做 RSSI 計算及合法性檢查，向 Groq 呼叫 LLM。
- **Groq**：`openai/gpt-oss-20b`。由 LLM 選擇下一顆 AP；Python 不使用 Greedy 決定位置。
- **規則檔**：`AI_AGENT_STYLE.md` 由 Python 在每次呼叫讀取。推薦固定三行，聊天室簡短。

## 部署（按順序）
1. 將 ZIP **解壓縮後 `rssi_groq_llm/` 內的檔案**上傳到 GitHub 倉庫的根目錄（不要把 `rssi_groq_llm` 目錄再套一層）。推薦倉庫 `liao0510/rssi_heatmap`。
2. GitHub Repo → Settings → Pages → Build and deployment → Deploy from a branch → `main` / `(root)` → Save。前端預期網址：`https://liao0510.github.io/rssi_heatmap/`。
3. 在 Colab 開啟 `Colab_Run.ipynb`，Secrets 設定 `GROQ_API_KEY`、`NGROK_AUTHTOKEN`，並授權筆記本存取。**不要把 Key 上傳 GitHub。**
4. 執行 Notebook 第 1、2 個程式區塊。Notebook 會 `git clone` 此倉庫後啟動後端，輸出 `https://...ngrok-free.app`。若使用不同帳號／倉庫，修改 `REPO_URL`、`CORS_ORIGINS`。
5. 開啟 GitHub Pages，在左上角 **Python 後端網址** 貼上 ngrok HTTPS 網址 → 按「連線」。亦可用 `?api=https://xxx.ngrok-free.app`，第一次開啟後網址會記在瀏覽器 localStorage。
6. 先檢查狀態顯示 `Groq · openai/gpt-oss-20b`，再設定 AP 總數、放 AP、測試推薦與聊天。

## 注意事項
- GitHub Pages 永久展示靜態頁面，但 AI 必須由 Colab 持續運行。每次重新建立 ngrok tunnel 後，應更新前端的後端網址。
- GitHub Pages 和 Colab 是不同網域。FastAPI 的 CORS 用 `CORS_ORIGINS` 指定網站 origin（只有域名，**不包含 repo 路徑**）。CORS 不等於使用者驗證；公開 ngrok URL 可能被其他人直接呼叫造成 API 額度消耗。
- API 發生 HTTP 400/413/429/502 時，前端會直接顯示該錯誤。Groq 每分鐘額度、金鑰有效性仍需於帳戶中確認。
- `map_state` 是精簡 10x10 分區與有限牆段／候選點，LLM 不會收到完整 100x100 牆體陣列，對細小隔間的認知可能不完整。
- AI 推薦必須由模型輸出合法候選 ID；數值計算僅驗算，無法保證最佳化品質。

## API
- `GET /api/health`
- `POST /api/map-state`（匯出模型可見的地圖 JSON）
- `POST /api/recommend`（LLM 推薦三行）
- `POST /api/chat`（自由地圖問答）

## 本機測試
```bash
pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --port 8000
python -m backend.test_smoke
```
測試可在未設定真實 Groq Key 的情況下透過 mock 檢查 API 串接。
