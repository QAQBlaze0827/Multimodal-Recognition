# 臉部表情辨識模型比較實驗

日期：2026-11-24。此報告比較現有原專案模型與 FERPlus，不重新訓練、不改正式推論設定。

## 可直接放入報告的摘要

本研究使用 V_Expression 公開資料集可取得的四類子集，包含 127 個人物編號、中性、開心、難過與生氣各 127 張，共 508 張照片。影像經相同的人臉偵測與裁切後，分別輸入原專案模型及 FERPlus。原模型的 Accuracy 為 53.15%、Macro F1 為 47.83%；FERPlus 分別為 47.24% 與 39.60%。結果顯示，在本次資料與前處理條件下，原模型整體分類表現較佳，但兩者對難過及生氣的辨識仍有明顯不足。此結果屬於靜態照片的外部資料集比較，不代表樹莓派現場準確率或使用者真實心理狀態。

## 整體結果

| 評估指標 | 原專案模型（legacy） | FERPlus |
| --- | ---: | ---: |
| Accuracy | 53.15% | 47.24% |
| Macro Precision | 65.71% | 57.38% |
| Macro Recall | 53.15% | 47.24% |
| Macro F1-score | 47.83% | 39.60% |
| 測試照片數 | 508 | 508 |

- 原模型答對 270/508 張；FERPlus 答對 240/508 張，差 30 張、約 5.91 個百分點。
- 四類均為 127 張；固定只猜某一類的準確率為 25%，僅作為簡單基準。
- 本次 508 張全部產生人臉裁切，未偵測到臉 0 張、檔案或解碼失敗 0 張、完全相同檔案或解碼像素重複 0 張。因此「裁切後分類準確率」與「答對張數 / 全部照片」在這次剛好相同。
- 100% 產生裁切只代表找臉有輸出，不是經人工框標註驗證的找臉準確率；本次僅抽查範例裁切。

![五列比較表](comparison.png)

## 各類表現

下表 Recall 是「該類的 127 張照片中，有多少張判對」，不是網頁顯示的模型分數。

| 原始標籤 | 原模型答對 / 127 | 原模型 Recall | FERPlus 答對 / 127 | FERPlus Recall |
| --- | ---: | ---: | ---: | ---: |
| 中性 | 111 | 87.40% | 127 | 100.00% |
| 開心 | 106 | 83.46% | 95 | 74.80% |
| 難過 | 44 | 34.65% | 0 | 0.00% |
| 生氣 | 9 | 7.09% | 18 | 14.17% |

原模型有 78 張難過被判為中性、78 張生氣被判為難過；FERPlus 有 126 張難過及 105 張生氣被判為中性。這些是需要改善的類別，不應只用整體平均值掩蓋。

兩個模型的生氣 Precision 都為 100%，卻分別只判對 9 張與 18 張生氣照片。這表示「很少判生氣，但判出的少數樣本剛好正確」，不代表能可靠找出生氣。需要搭配 Recall 與 F1 看。

![各類 F1](per_class_f1.png)

## 混淆矩陣

列（縱軸）是資料集原始標籤，欄（橫軸）是模型預測；對角線為判對張數。順序為 neutral／happy／sad／anger。

![原模型混淆矩陣](legacy_confusion.png)

![FERPlus 混淆矩陣](ferplus_confusion.png)

## 資料來源與方法

1. 使用 [V_Expression v1 官方資料](https://data.mendeley.com/datasets/9gr9cn3bbn/1)，DOI：[10.17632/9gr9cn3bbn.1](https://doi.org/10.17632/9gr9cn3bbn.1)。作者列為 Hoang-Anh Nguyen The、Ha Nguyen Dang、Chau Ma Thi。授權 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原圖不放入本報告資料夾。
2. 官方文字描述為 168 人、1,176 張；本次公開 API 實際列出 889 張、127 個人物編號，每人七張。本次只對可取得的四類子集計算，不把未取得的照片算進分母。原始 metadata 快照及每張來源 URL、大小、SHA-256 均已保存。
3. 依官方檔名對應：E01 → neutral、E02 → happy、E03 → sad、E05 → anger；E04／E06／E07 排除，不合併其他情緒。全部四類可取得照片皆納入，沒有依模型結果挑選照片或做資料增強充數。
4. 原始 JPG 全部下載並核對官方 SHA-256。檢查檔案雜湊及解碼後像素完全重複；這不是近似圖片查重，也尚未對所有歷史訓練圖片做重疊檢查。
5. 等比例縮小原圖至長邊最多 640 像素（INTER_AREA），使用專案既有 Haar 找臉，scaleFactor=1.1、minNeighbors=5、minSize=36x36，若有多個候選取最大框。依框裁切，無額外邊界、對齊或手動修改；兩個模型共用同一份 crop。
6. 本機 MediaPipe 初始化遇到既有資源路徑錯誤，因此在查看模型預測之前固定使用 Haar，不為改善成績調整偵測器。此次測試不能代表 Pi 上 MediaPipe 的裁切結果。
7. 原模型沿用 `VideoEmotionModel.predict`：48x48 灰階、除以 255、七類輸出取目前部署的四類；FERPlus 沿用 `FerPlusEmotionModel.predict`：64x64 灰階、原始 0–255 強度、八類輸出選索引 0/1/3/4 後正規化。未修改權重或正式分數處理。
8. 使用筆電 CPUExecutionProvider 離線逐張推論，無語音、融合、時間平滑或相機串流。兩個模型都是 ONNX，未用 heuristic fallback。此次不是速度、溫度或樹莓派效能測試。

## 指標定義與限制

- Accuracy：判對張數除以全部納入的照片數。
- Precision：模型預測為某類的照片中，該類原始標籤占多少。
- Recall：原始標籤屬某類的照片中，被模型找回多少。
- F1：Precision 與 Recall 的調和平均；Macro 為先逐類算好，再對四類等權平均，不是先平均 Precision／Recall 才算 F1。分母為 0 時指標定為 0。
- 四類樣本數相等，因此 Macro Recall 和 Accuracy 相同，並非計算錯誤。
- 參考答案是作者提供的表情標籤，不是實際心理狀態；沒有另行多位評分者重標。不能依主觀感覺將難辨識照片刪掉或改成模型預測的類別。
- 每人四張，508 張並非 508 位獨立受試者。未計算人物分組信賴區間或統計顯著性，不宣稱兩個模型的差異已通過顯著性檢定。
- 本批資料本次未用於訓練或調參；歷史訓練資料未完整逐張查重，不能聲稱已完全排除所有資料重疊。
- 照片的拍攝環境、表情強度與裁切方式可能和訓練資料不同；目前不能把成績差的原因單獨歸咎於資料集、模型或前處理。
- 這是「四類限制下、同一前處理的部署模型比較」，不是 FERPlus 官方八類基準成績。沒有測未知情緒拒絕、自然互動、眼鏡反光、暗光或多人場景。
- 請勿宣稱「系統準確率只有 53%／一定有 53%」或「FERPlus 一定較差」。正確說法是「在本批 508 張、指定方法下，得到這些結果」。網頁 100% 模型分數也不代表判對。

## 圖片範例與使用

完整圖表與照片圖組在專案 `.cache/face_evaluation/vexpression_20261124_v2/`：

- `legacy_examples.png`：16 張；每類按檔名順序選前兩張判對與前兩張判錯。
- `ferplus_examples.png`：12 張；中性無判錯、難過無判對，所以不硬補不存在的案例。
- 圖組索引對應本報告的 `predictions.csv`，兩份圖可能包含相同照片，不算成額外測試樣本。
- 圖組已列作者、資料集 DOI、CC BY 4.0 與裁切修改說明。放入報告或投影片時請保留來源及授權，不裁掉圖下注記，不暗示照片中的人支持本專題。
- 圖片授權不等於所有人格／隱私權都被免除；用途限本次研究比較，不做人物身分或心理診斷。預設不把原始照片與圖組加入 Git。

建議簡報使用一頁方法與五列結果表、一頁混淆矩陣與失敗案例；結論寫「完成可重現的模型比較，確認難過／生氣是後續改善重點」，不要只展示正確照片。

## 重現方式

使用專案現有 `.venv`，需要 requests、NumPy、OpenCV、Pillow、ONNX Runtime、Matplotlib；本次沒有另安裝套件。下載步驟需連網，評估使用已下載的圖片與模型，可離線執行。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/prepare_vexpression_evaluation.py
```

此指令重用已驗證的 raw 檔案，產生新的 `prepared_<時間戳>`，不覆寫舊裁切。完成會印出 manifest 路徑。本次對應的評估指令如下；重跑會自動建立新的結果目錄：

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/evaluate_face_models.py --manifest data/datasets/vexpression_v1/prepared_20261124_122707_858909/manifest.csv --external-dataset --dataset-name "V_Expression v1 four-class public subset" --include-images
```

完整原始資料位於 `data/datasets/vexpression_v1/raw/`（873.8 MB，約 833.3 MiB）；資料準備紀錄在同目錄下的 `prepared_20261124_122707_858909/preparation.json`。`data/datasets/` 與 `.cache/` 已被 Git 忽略。中斷下載留下的 `.part` 保留，未刪除任何既有資料。

本報告同目錄的 `results.json` 包含兩個模型權重雜湊、程式雜湊、套件版本、來源／裁切紀錄與逐張輸出；`predictions.csv` 提供精簡逐張答案。原模型 SHA-256 為 `cc3d71c2b35a08dbc1eef4cf2fb32e699ac9dea5f77e021367a41e9d8c887d23`，FERPlus 為 `a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c`。

驗證：Python unittest 56 項通過；指標函式與 scikit-learn 交叉核對一致；508 張雙模型實際推論完成。圖組排版調整後重跑，預測及數值不變。沒有修改正式模型、辨識流程、前後端或正式資料庫，沒有 commit／push。
