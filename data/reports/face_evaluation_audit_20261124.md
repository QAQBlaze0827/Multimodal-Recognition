# 臉部模型評估：資料查核與初步診斷

日期：2026-11-24。分支：codex/rpi-voice-companion。

## 可以交給老師的說明

本階段建立兩個臉部情緒模型的共同評估流程，以相同的標記人臉照片比較四類分類結果，產出 Accuracy、Macro Precision、Macro Recall、Macro F1、混淆矩陣與錯誤案例。先用既有 12 張自拍照片確認流程，並未重新訓練或調整模型。這些照片曾用於模型診斷，因此下表是小樣本診斷結果，不是獨立測試準確率，也不是樹莓派現場辨識率。

## 本次實際結果

| 評估指標 | 原始影像模型 | FERPlus |
|---|---:|---:|
| Accuracy | 50.00% | 66.67% |
| Macro Precision | 45.83% | 85.71% |
| Macro Recall | 50.00% | 66.67% |
| Macro F1-score | 45.40% | 67.50% |
| 本次診斷樣本數 | 12 | 12 |

- 來源：data/datasets/local_faces/session_20261018_190005_599916，僅使用 12 張 crop 圖片，不把對應的 grayscale 圖片重複算成新樣本。
- 中性、開心、難過、生氣各 3 張；參考標籤是拍攝時指定的目標表情，不是多位獨立評分者驗證過的真實情緒。
- 原模型判對 6 張，FERPlus 判對 8 張。FERPlus 的難過召回率為 1/3，原模型為 2/3；所以不能說 FERPlus 每個類別都較好。
- 原模型在這批照片沒有預測出生氣，該類 precision、recall、F1 按 0 計，不從 Macro 分母排除。Macro 指四類各自指標的等權平均；Macro F1 不是把 Macro Precision 與 Macro Recall 再算一次調和平均。
- FERPlus 的 Macro Precision 85.71% 不代表整體 85.71% 判對；整體判對比例是 8/12。樣本很少，單張結果就能大幅影響數字，未作統計顯著性或泛化優劣宣稱。

## 模型與程式契約

| 項目 | 原始模型 | FERPlus |
|---|---|---|
| 權重 | models/mini_xception_fp32.onnx | .cache/ferplus/emotion-ferplus-8.onnx |
| 輸入 | 1 x 1 x 48 x 48，灰階除以 255 | 1 x 1 x 64 x 64，灰階 0 至 255 |
| 原始輸出 | 7 類 | 8 類 |
| 正式四類取值 | 前四項 | 索引 0、1、3、4 |
| 實際評估入口 | VideoEmotionModel.predict | FerPlusEmotionModel.predict |

- 原模型 SHA-256：cc3d71c2b35a08dbc1eef4cf2fb32e699ac9dea5f77e021367a41e9d8c887d23。
- FERPlus SHA-256：a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c。
- ONNX metadata 未內建類別名稱。原模型七類順序的證據為 Git 37c9e84 訓練腳本的明確 class_names（neutral, happy, sad, anger, fear, surprise, disgust）及既有相同權重雜湊的採樣紀錄；不是從七個輸出數值猜標籤。完整當年訓練執行紀錄仍未取得。
- 使用目前正式推論 adapter，不自行換成另一套正規化，也不修正或調參。原 adapter 對截取後分數存在條件式 softmax 處理，這是現行行為；本次未把照片顯示分數當準確率。模型缺失／不符預期時停止，禁止 heuristic fallback 混入比較。
- 本次 CPUExecutionProvider；軟體版本、逐張檔案雜湊、四類分數與預測記錄在 results.json。

## 資料來源風險

- 目前本機未找到 data/datasets/fer 資料夾，不等於其他電腦或舊環境沒有。
- 現有 download_fer2013.py 把 PublicTest 和 PrivateTest 都輸出到 val；train_video_mini_xception.py 使用 val 作 validation_data。這能證明腳本的分割風險，不能單憑目前程式確定當年實際跑過哪些圖片。
- FERPlus 是針對 FER2013 圖片提供新標註，不可把它視為全新的外部圖片集。[Microsoft FERPlus 官方](https://github.com/microsoft/FERPlus)
- 不把既有 12 張加強、旋轉、轉灰階後算成更多獨立測試照片。未取得足夠資料前，不能把樣本數寫成 120 或 1,000。

## 下一批外部評估：KDEF 候選方案

KDEF 官方提供 70 位受試者、7 種表情、5 個角度、2 次拍攝，共 4,900 張照片。第一輪建議固定只取正面與 neutral/happy/sad/angry 四類，按官方設計推算為 70 x 2 x 4 = 560 張；560 是預期值，不是已下載或已測數字。實際數量須檢查缺檔、重複與標籤後確認。[資料說明與檔名代碼](https://www.kdef.se/home/aboutKDEF)

- 將 KDEF 作外部候選資料集；仍須核對模型來源與重複圖片，不能保證所有歷史訓練資料均已查重。
- 固定同一套找臉／裁切步驟，兩個模型使用同一個 crop；找不到臉、多人臉或解碼失敗另列，不默默刪掉。分類指標以可用裁切圖為分母，另列全部照片的處理成功數與失敗數，避免混淆分類能力與完整系統成功率。
- 使用檔名 NE/HA/SA/AN 對應四類，排除其他類別，不硬合併。按規則選資料，不根據哪個模型表現較好選照片。
- KDEF 是控制光線下的擺拍表情，且拍攝條件排除眼鏡；它不能驗證專題在眼鏡反光、暗光、自然表情或樹莓派鏡頭下的表現。560 張亦包含同一人的重複拍攝，不能當成 560 個獨立受試者。
- 官方下載需本人姓名、Email、學校／機構，收到確認信後在同一台電腦完成下載。本次沒有代填、註冊或下載。[官方下載申請](https://www.kdef.se/download-2/register)
- 僅限非商業科學研究；不得把原圖或裁切圖直接公開上傳 GitHub／網頁。官方對博士論文與科學期刊中的示例圖有特定許可，其他出版用途需聯絡權利人；不能自動套用到專題簡報或公開 Notion。數值圖表可先準備，原照片是否放入報告另確認。[官方使用與出版條款](https://www.kdef.se/faq/using-and-publishing-kdef-and-akdef)

## 重跑與輸出

在專案根目錄執行：

```powershell
.\.venv\Scripts\python.exe -B scripts/evaluate_face_models.py --local-session data/datasets/local_faces/session_20261018_190005_599916 --include-images
```

- 本次輸出：.cache/face_evaluation/20261124_120400_922201/。
- comparison.png：五列比較表；legacy_confusion.png、ferplus_confusion.png：混淆矩陣；per_class_f1.png：四類 F1 比較。
- predictions.csv、results.json：逐張結果與指標計算依據。
- *_examples_LOCAL_ONLY.png：本機檢視的照片圖組，每個模型／類別最多選原順序前兩筆正確及前兩筆錯誤。不額外補拍或複製圖片充數；公開前須確認被攝者與圖片使用權。
- 預設輸出到 Git 忽略的 .cache，避免照片誤上傳；沒有指定 --include-images 時不產生照片圖組。每次新建時間戳資料夾，不覆寫既有輸出。
- 亦接受 --manifest CSV（image_path,label），圖片路徑相對於 CSV；必須是已裁好的人臉，且涵蓋四類。沒有自動下載／偵測／訓練，不能直接把未裁切的全景圖當成模型標準輸入。當前報告固定標為 diagnostic，正式測試資格須另審查。
- 項目驗證：Python unittest 49 項通過；其中新增 5 項覆蓋計算、缺類預測、非法資料、重複及本機圖片雜湊。實際兩個模型完成相同 12 張推論。未啟動相機、麥克風、正式資料庫，沒有 Git 提交／推送。

## 後續：已完成免申請資料集評估

使用者因期限未採用 KDEF，改用官方提供 CC BY 4.0、可直接下載的 V_Expression v1。2026-11-24 已完成 508 張四類照片的比較；詳見 [新實驗報告](vexpression_20261124/report.md)。原模型 Accuracy 53.15%、FERPlus 47.24%，不和本頁 12 張自攝診斷混在一起計算。

評估器現可搭配資料準備腳本產生的 manifest 與 `--external-dataset` 標示外部資料比較；預設與本頁舊自攝命令仍為 diagnostic。正式數字、下載與裁切條件、資料來源差異及限制，以新報告為準。本頁保留早期查核與候選方案歷程。
