# RSSI Heatmap · Groq AI Agent v8.0 — 多 AP 品質驗證版

## 修正重點
1. 下方 Chat 每次自動傳送當前完整無損地圖布局 JSON（walls_rect / forbidden_rect / indoor_rect）、AP 座標、AP 總額度及合法候選點。
2. 多 AP 模式從每區只有 1 個網格中心點改成 7×7 分區各 2 個不同位置的候選點（最多 98 個），防止候選 y 座標過於集中。
3. 每個候選點提供「相對於目前已放 AP 的單點覆蓋率改善百分點及平均 RSSI 改善 dB」，讓 LLM 在挑選時有物理模型數據，而不是只憑地圖文字推測。
4. 對 LLM 的整組結果做聯合 RF 評估，記錄整體覆蓋、RSSI 及每顆新增 AP 的增益。若整體品質明顯低於最佳單點改善，要求 LLM 重新規劃一次。**Python 不會替 LLM 自動選座標**；兩次均失敗則報錯。
5. 多 AP 回覆由後端逐顆輸出，不會被 100 字切斷。一般 Chat 也不再任意從中截斷回覆。
6. `AI_AGENT_STYLE.md` 保留每顆 AP「位置、理由、備註」和各 20 字限制；Colab 保留 Token usage 紀錄。

## 直接驗證
- 上傳所有檔案到 GitHub `main`，包含 `index.html`、`assets/`、`backend/`、`AI_AGENT_STYLE.md`。
- v8 `Colab_Run.ipynb` 已更新：第一格檢查版本、第二格清理舊的 8000 Port 再啟動 uvicorn/ngrok，避免 v7/v6 程序殘留。`/api/health` 的 `version` 必須是 `8.0`。
- 確認 GitHub Pages 左上角所連 ngrok URL 正確，總 AP=5，放置 `(51,35)` 與 `(21,35)` 後於 Chat 輸入「幫我分析剩餘的3個AP要放在哪裡」。
- F12 Network `/api/chat` Response 應有 `mode=multi_ap_plan`、`map_layout_complete=true`、`quality_checked=true`、`evaluation`、完整 AP3/4/5 回覆。
- `POST /api/chat-map-state` 可在不耗 Groq Token 的前提下預覽實際送給 Chat 的地圖 JSON。

## 注意
- 物理模型仍是原本的近似 FSPL + 穿牆衰減，評估是有限格點抽樣，不代表真實測量或數學全域最佳。
- 完整布局可能增加 Groq Input Token、引發 413 / 429；不保證付費或所有請求永不失敗。
- 同一張地圖不同 LLM 呼叫可能選出不同的合法方案。新增的驗證目的是阻止**明顯低品質**的結果，不是證明全域最佳。
