# 模型查核、結論與 Windows 重現操作

日期：2026-12-02。分支 `codex/rpi-voice-companion`；HEAD `c898b01`。本頁與 [完整數值報告](report.md)、[逐張結果](predictions.csv)、[可重現中繼資料](results.json) 合看。

## 一、先看結論

本次實際評估 V_Expression 508 張、KDEF 560 張，沒有重訓、換權重、調整偵測參數或刪除判錯照片。相同人臉 crop 給兩模型，但各模型保留各自正確的輸入規格。

|資料集|模型|Accuracy|Macro F1|答對／全部|
|---|---|---:|---:|---:|
|V_Expression v1|Mini-Xception FP32|53.15%|47.83%|270/508|
|V_Expression v1|FERPlus FP32|47.24%|39.60%|240/508|
|KDEF 正面 A+B|Mini-Xception FP32|68.39%|67.84%|383/560|
|KDEF 正面 A+B|FERPlus FP32|77.68%|77.15%|435/560|

兩套資料都有 100% 找臉覆蓋率，因此「全部圖片」與「成功找到臉」兩種分母恰好相同。這不是人臉框品質的 100% 準確率。

**不能只拿 KDEF 77.68% 取代較差的 V_Expression 成績。** 兩者應並列，呈現跨資料集差異。FERPlus 在 KDEF 的整體與 Macro F1 較好，但不是每種表情都較好，也沒有證明在樹莓派現場會有同樣成績。

## 二、九項程式查核

下列路徑與行號以本次工作目錄版本為準，對應程式 SHA-256 存於 results.json。僅查核正式程式，沒有修改它們。

### 1. FERPlus 八類順序與四類映射：正確

- `src/video/ferplus.py:18`：neutral、happy、surprise、sad、anger、disgust、fear、contempt。
- `src/video/ferplus.py:34`：取 `[0, 1, 3, 4]`，對應中性、開心、難過、生氣。不是把其餘情緒硬合併。
- 與 [ONNX Model Zoo 官方規格](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) 一致。
- 原八類先取 softmax，再於四類中條件式正規化；四類分數可能比原八類分數高，不能稱為準確率或已校準機率。
- 八類最高分與四類最高分在 V_Expression 有 67 張不同、KDEF 有 4 張不同；但下述 sad 的 127/140 張診斷，八類與四類預測完全相同，不能把 sad 漏判歸咎於取錯索引。

### 2. Mini-Xception 前處理：符合本專案訓練契約

- `src/video/model.py:23`、`:42`：OpenCV BGR 轉灰階、雙線性縮放到 48×48、float32 除以 255、NCHW `(1,1,48,48)`。
- `scripts/train_video_mini_xception.py:59`、`:61`、`:67`：灰階、48×48、除以255及 NHWC→NCHW，與模型輸入相符。不能因網路其他 Mini-Xception 使用 [-1,1] 就改掉本模型的輸入。
- 舊權重實際是七類，並非目前訓練腳本裡的四類。以 Git `37c9e84` 的 `src/shared_types.py:9` 和訓練時明確指定的 class_names 核對順序為 neutral/happy/sad/anger/fear/surprise/disgust；只接受已查核的權重雜湊。ONNX 未內建標籤名稱，當年完整訓練執行紀錄仍不足，不能聲稱已還原所有訓練細節。
- 灰階資料原訓練來源為 FER 圖片，縮放解碼器細節、訓練時人臉裁切與本次 Haar 是否完全相同，沒有足夠紀錄證明；這不是輸入張量尺寸錯誤。

### 3. FERPlus 灰階、尺寸與像素範圍：正確

- `src/video/ferplus.py:21`：BGR→灰階、Pillow LANCZOS 64×64、float32、NCHW，保持 0–255。
- 實際 ONNX 圖的輸入是 `Input3 [1,1,64,64]`，圖內已做 `(input - 127.5) / 255`，因此不能在圖外再除以255。
- ONNX 輸出 `Plus692_Output_0 [1,8]` 最後是 Add、不是 Softmax；圖中無 Softmax。`fer_scores` 做一次 Softmax 正確。
- 本次以全黑／全白／隨機 BGR 圖測試輸入範圍與形狀，並逐張核對離線 FERPlus 與正式 adapter 的分數及標籤相同。

### 4. Mini-Xception 重複 Softmax：確認存在，但不改變本次 top-1

- `src/video/model.py:46` 先截四類，再檢查總和是否接近1；若截取後機率質量小於約0.95，`:50` 會再套 Softmax。
- 實際 ONNX 最後一層已是 Softmax（訓練程式 `:91` 也明確指定），應直接將所選四類機率除以其總和，不應再當 logits。
- 離線修正位於 `scripts/compare_face_benchmarks.py:34`。正式程式維持原樣，CSV 同時保留 `legacy_deployed` 與 `legacy_corrected`，不混淆成兩個不同訓練模型。
- V_Expression 有 234/508 張、KDEF 有 393/560 張觸發此錯誤路徑。修正前後平均信心分數絕對差分別約 0.14869、0.22936。
- **兩套資料 top-1 改變都為0張，Accuracy/Macro F1 完全相同。** 兩種轉換都保留大小排序，因此修正分數不等於改善分類。它仍可能影響正式融合權重、門檻、前端分數，後續應另做小步修正與回歸測試。

### 5. Haar 找臉與裁切：共同且可重現，但未做人臉框全面人工標註

- `src/video/face_detection.py:116`：scaleFactor=1.1、minNeighbors=5、minSize=(36,36)，取最大面積框。
- V_Expression `scripts/prepare_vexpression_evaluation.py:174` 附近：原圖等比例縮到長邊最多640、INTER_AREA，再裁切 Haar bbox。
- KDEF 使用同樣條件，不改 padding、不加對齊或測試多種裁切後挑最高分。每張框座標與 crop 雜湊都保存。
- 508/508 與560/560有框。依檔名固定每類第一張抽查兩套資料各4張，8張框皆涵蓋主要臉部；這不能證明所有1,068張的框皆正確。
- 抽查圖只在 `.cache/face_evaluation/kdef_20261202_crop_qa.png`，不納入公開報告，避免 KDEF 圖片散布。

### 6. FP32 / INT8：只有兩個 FP32 完成比較

- `models/mini_xception_int8.onnx` 為真實量化圖，含9個 ConvInteger；不是換檔名的 FP32。
- 實際 ONNX Runtime 1.17.3 CPU 載入失敗：`NOT_IMPLEMENTED: Could not find an implementation for ConvInteger(10) ... Conv__70_quant`。
- 新腳本直接使用 ORT 載入並記錄例外，**不經允許 fallback 的路徑**；INT8 結果標示 unavailable，不提供虛構 Accuracy，也不能推論量化造成多少損失。
- 本機沒有 FERPlus INT8 檔，本次未下載或量化。未修改套件／模型來繞過此限制。

### 7. FERPlus 的 Sad 究竟錯在哪

|資料集|Sad 總數|預測 sad|預測 neutral|預測 happy|Sad Recall|
|---|---:|---:|---:|---:|---:|
|V_Expression|127|0|126|1|0%|
|KDEF|140|96|42|2|68.57%|

這些是直接從完整八類輸出取得的最高分，與四類映射後結果相同。FERPlus 不是完全沒有辨識 sad 的能力，也沒有把 sad 的輸出索引接成 neutral。

可確認的是：**此模型在 V_Expression 強烈偏向中性，對 KDEF 的 sad 則能辨識多數，但仍有42張漏判為中性。** 拍攝、表情呈現、解析度、裁切分布及訓練資料分布不同是可能因素；尚未做單一變因對照或獨立重標註，不能斷定是哪一個因素，也不能說資料標籤一定錯。KDEF 官方描述為控制光線、無眼鏡、排練後的擺拍，並不是日常環境基準。

### 8. 即時與離線：模型 adapter 相同，完整流程不完全相同

- `src/video/inference.py:27`、`:36`：在原始相機 frame 找臉，再裁切給 model.predict；每 frame_skip 次推論，其他影格沿用快取。
- `config/config.yaml:7`、`:10`、`:12`：目前320×240、frame_skip=2、偵測auto；Pi 可能使用 MediaPipe。離線固定 Haar、長邊640、每張都推論，不混入快取、音訊或融合。
- 新腳本測試確認 Mini-Xception 張量與正式 adapter 完全相同；FERPlus 每張分數對照通過。但本次修正後的 legacy 分數與部署版不同，已分開保存。
- **另外發現 Pi 色序問題**：`src/video/capture.py:23` 指定 Picamera2 `RGB888`，`:34` 又用 `COLOR_RGB2BGR`。官方 Picamera2 `RGB888` 陣列實際是BGR順序，再交換會使紅藍相反，進而改變灰階權重。這是程式／文件契約不一致，實機影響程度尚待 Pi 驗證。本次讀照片用 OpenCV BGR、不經 capture.py，因此它不是 V_Expression 低分的原因，未擅自修改相機功能。[官方原始碼 FORMAT_TABLE 與 make_array](https://github.com/raspberrypi/picamera2/blob/main/picamera2/request.py)

### 9. Heuristic fallback：本次沒有誤用

- 正式 `src/video/model.py:54` 確實有 heuristic fallback；`src/shared_types.py:45` 的 helper 會在載入失敗時回傳 None，因此不能只看檔案存在就認定是在跑 ONNX。
- 原離線 `scripts/evaluate_face_models.py:84` 的 load_models 要求釘選 SHA-256、legacy backend='onnx'、七類輸出；FERPlus 自己檢查雜湊及契約，失敗即停止。
- 新比較沿用上述嚴格載入，再查核圖的輸出 op。兩模型實際 providers 均為 CPUExecutionProvider；INT8 的失敗單獨列示，沒有 heuristic 分數混入表格。

## 三、資料與結果可重現性

- ZIP SHA-256：`e9e010f44903d7ecd495f6923603c523872822ca94395672c3602887ff83148e`，共5,262項、解壓大小524,882,391 bytes；原始KDEF4,900張，其餘包括AKDEF、索引圖與文件。
- 完整解壓保留於 `data/datasets/kdef_original/extracted/KDEF_and_AKDEF/`；評估只接受其中 `KDEF/<session+gender+id>/<filename>`。
- 四類 NE/HA/SA/AN、正面S、A/B各280張、每類140張、70位人物，無缺檔、無完全相同像素重複。不得把A/B當不同人。
- `prepare_kdef_evaluation.py` 執行兩次，逐張原圖雜湊、crop雜湊、框與 manifest 完全相同。第二次不覆寫不同原檔，新建 prepared 資料夾，沒有刪除資料。
- 第一份準備目錄：`data/datasets/kdef_original/prepared_20261202_131030_856288/`；重跑核對目錄：`prepared_20261202_134908_941353/`。比較均使用第一份。
- V_Expression 沿用已固定的 `data/datasets/vexpression_v1/prepared_20261124_122707_858909/`，逐張查核雜湊後重新推論；與2026-11-24舊報告兩模型所有508張top-1相同。
- 初次結果 `data/reports/face_benchmarks_20261202_v1/` 保留；v2只補版本／模型核對紀錄與圖表版面，完整重跑，未調參。本文以v2為主，不挑較好的一輪。
- 正式原始影像、相機、音訊、網頁、設定與模型權重均未更動；`.gitignore` 既有 `data/datasets/` 已涵蓋ZIP、原圖、crop，沒有重複加規則。資料集也未被Git追蹤。
- 歷史訓練檔案清單不足，未完成與所有訓練圖片逐張或近似查重。這是固定外部資料上的離線比較，不保證兩模型完整訓練史都排除該資料。
- 原有 `scripts/download_fer2013.py:49` 把 PublicTest/PrivateTest 同放val，`:54` 對目前四類以外碼無過濾，屬日後重新訓練須處理的舊腳本風險；本次沒有執行它，也不能因此反推本次照片或當年訓練一定洩漏。

## 四、該選哪個模型，以及怎麼向老師說明

1. **有證據保留 FERPlus 作候選，沒有證據宣稱它全面較好。** KDEF 上它比原模型多答對52張，Accuracy高9.29個百分點、Macro F1高約9.31個百分點；V_Expression上卻少答對30張。
2. KDEF 的生氣 Recall：FERPlus42.14%（59/140）、原模型48.57%（68/140）；難過 Recall：FERPlus68.57%、原模型83.57%。原模型難過Recall較高但Precision僅45.70%，會把許多其他類錯判sad，因此不能只比較Recall。
3. **目前不建議直接全面替換，也不再為同一批測試資料反覆調參。** 如果展示條件是正面、充足光線、明顯表情，且已在目標現場驗收，FERPlus可作暫定展示方案；正式四類選型仍應以固定、事先定義的目標場景資料決定，不能只挑KDEF好看的成績。
4. 若實際用途較接近 V_Expression 的拍攝條件，現有證據較支持Mini-Xception的整體成績，但它的生氣召回率也很低，不能稱可靠四類辨識。若兩者都未達事先定義的需求，應再比較其他候選，而不是替某個未測模型保證效果。
5. 下一個小步驟應是先驗證／修正Pi色序，再單獨處理legacy分數；二者都需各自回歸測試。之後用未拿來調參的目標情境測試確認眼鏡、弱光、距離、不同人的表現，才考慮模型替換或重訓。

可以向老師這樣說：

> 我們先查核模型映射與前處理，發現原模型有機率重複轉換問題，但修正後分類準確率不變。接著固定同一套找臉與裁切，使用兩個外部四類資料集比較。FERPlus在V_Expression只有47.24%，在KDEF則達77.68%，顯示它對資料條件的敏感度很高。因此我們會保留兩套結果，不把受控照片上的成績當作樹莓派現場成績，並用實際使用情境完成最終選型。

## 五、簡報放哪些圖

- 主頁：`summary_table.png` 或 `slides.md`，同時列兩套資料，不只列高分那套。
- 第二頁：`dataset_accuracy.png`、`dataset_macro_f1.png`，說明跨資料集差異。
- 錯誤分析：`vexpression_ferplus_confusion.png` 與 `kdef_ferplus_confusion.png`，說明難過／生氣仍容易漏判為中性。
- 備用頁：兩套資料各自的 `*_f1.png`、`*_recall.png`；所有逐類數據於 `per_class.csv`，兩種分母於 `metrics.csv`。
- 圖中No face是找不到臉的棄答，不是第五種情緒。Macro固定對四類等權平均，未預測出某類仍計0，不移除。
- 不要寫「新模型提高至77.68%」：沒有新訓練模型，只是同一個FERPlus在另一套資料的成績。
- 不要放KDEF原照片到GitHub、公開Notion或網頁。官方僅允許非商業研究並限制再散布；專題公開簡報中的範例照片另確認許可。[KDEF條款](https://kdef.se/faq/using-and-publishing-kdef-and-akdef)

## 六、Windows 完整指令

使用本專題既有 `.venv`，不是語音轉文字的外部環境；本次沒有安裝新套件。執行在筆電，不需開 app.py、後端、相機或麥克風。

```powershell
cd "C:\Users\QAQBl\OneDrive\桌面\大學的學習歷程\大三\下學期\專題\Multimodal-Recognition"
$python = ".\.venv\Scripts\python.exe"
git status -sb
& $python -B -X utf8 -m unittest discover -s tests -v
```

沿用已準備的兩套裁切圖重跑（不會覆寫舊報告，預設建立新時間戳資料夾）：

```powershell
& $python -B -X utf8 scripts/compare_face_benchmarks.py `
  --vexpression-prepared data/datasets/vexpression_v1/prepared_20261124_122707_858909 `
  --kdef-prepared data/datasets/kdef_original/prepared_20261202_131030_856288
```

要從原ZIP重新整理KDEF並比較：

```powershell
& $python -B -X utf8 scripts/prepare_kdef_evaluation.py `
  --archive data/datasets/KDEF_and_AKDEF.zip
if ($LASTEXITCODE -ne 0) { throw "KDEF 整理失敗，先不要執行比較" }
$kdef = (Get-ChildItem data/datasets/kdef_original -Directory -Filter "prepared_*" |
  Sort-Object Name -Descending | Select-Object -First 1).FullName
& $python -B -X utf8 scripts/compare_face_benchmarks.py `
  --vexpression-prepared data/datasets/vexpression_v1/prepared_20261124_122707_858909 `
  --kdef-prepared $kdef
```

想指定輸出目錄可加 `--output data/reports/face_benchmarks_my_new_run`；該目錄必須不存在。每次重跑數值報告與圖表會自動生成，本頁的人工查核及選型解讀保留在本次v2目錄，新的實驗若更換權重／流程不能直接沿用本頁結論。

Git忽略確認（唯讀）：

```powershell
git check-ignore data/datasets/KDEF_and_AKDEF.zip
git check-ignore data/datasets/kdef_original/prepared_20261202_131030_856288/manifest.csv
git ls-files data/datasets
```

前兩個應列出路徑，最後一個應沒有已追蹤的資料集。沒有執行git add、commit、push；不要把原圖與ZIP強制加入Git。

## 七、檔案清單與未完成事項

驗證完成：65項Python unittest通過（新增9項），兩輪1,068張的標籤／分數一致；全部原圖雜湊、來源程式雜湊及舊報告雜湊通過核對。12組模型／分母的Accuracy、Macro P/R/F1與混淆矩陣和scikit-learn一致。`verification.json`保存核對摘要及11張非空圖表尺寸；主要圖表與固定抽樣crop另經視覺檢查。這些檢查不是Pi實機測試。

- 本次新增：`scripts/prepare_kdef_evaluation.py`、`scripts/compare_face_benchmarks.py`、`tests/test_kdef_evaluation.py`。
- 本次追加：`AGENTS.md`；既有內容保留。
- 新報告：`data/reports/face_benchmarks_20261202_v1/`、`data/reports/face_benchmarks_20261202_v2/`，以v2為正式交付；不覆蓋2026-11-24報告。
- 新本機資料：`data/datasets/kdef_original/`，已被Git忽略；本機抽查圖在`.cache/`，同樣忽略。
- **既有但仍未追蹤的依賴**：`scripts/evaluate_face_models.py`、`scripts/prepare_vexpression_evaluation.py`、`tests/test_face_evaluation.py`、`tests/test_vexpression_preparation.py` 是上次工作，不是此次新增；新腳本會匯入其中的評估工具。之後提交新功能時須一起檢查這些檔案是否已納入版本控制，否則其他電腦可能匯入失敗。
- 未完成：Pi色序實機驗證及正式修正、legacy正式分數修正、INT8可執行版本比較、目標場景獨立測試、訓練資料完整查重、人工框品質完整標註、模型分數校準與統計顯著性檢定。
- 環境注意：同時有opencv-python 4.9.0.80及opencv-contrib-python 4.11.0.86，實際匯入cv2是4.11.0。報告保存runtime版本及Haar檔案SHA；本次未擅自清理套件。換機時應核對實際cv2版本，不只看單一pip套件版本。

## 參考資料

- [KDEF原始資料及檔名編碼](https://kdef.se/home/aboutKDEF)，Lundqvist, D., Flykt, A., & Öhman, A. (1998)，ISBN 91-630-7164-9。
- [KDEF使用與出版條款](https://kdef.se/faq/using-and-publishing-kdef-and-akdef)。
- [V_Expression v1](https://data.mendeley.com/datasets/9gr9cn3bbn/1)，DOI 10.17632/9gr9cn3bbn.1，CC BY4.0；裁切修改已註明。
- [ONNX FERPlus模型規格](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus)。
- [FERPlus原始專案](https://github.com/microsoft/FERPlus)，Barsoum et al. (2016), Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution。
- [Picamera2官方程式](https://github.com/raspberrypi/picamera2/blob/main/picamera2/request.py)，RGB888與BGR陣列契約。
