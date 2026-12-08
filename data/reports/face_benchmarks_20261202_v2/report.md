# 四類臉部模型：離線跨資料集比較

本報告日期為2026-12-02，主要結論是模型表現受資料集條件影響，不能只選高分結果。請一併閱讀 [九項程式查核、選型分析、完整 Windows 指令及檔案清單](AUDIT_AND_RUN.md)，簡報用 [精簡表格](slides.md) 與 [表格圖片](summary_table.png)。舊報告及本次v1全部保留。

固定權重、固定 Haar 裁切，不訓練、不調參。以下均為全部所選圖片分母；未找到臉計為錯誤／漏判，不算中性。

|資料集|模型|答對／全部|Accuracy|Macro Precision|Macro Recall|Macro F1|ORT 平均 ms|
|---|---|---:|---:|---:|---:|---:|---:|
|V_Expression v1|Mini-Xception FP32|270/508|53.15%|65.71%|53.15%|47.83%|0.25|
|V_Expression v1|FERPlus FP32|240/508|47.24%|57.38%|47.24%|39.60%|8.36|
|KDEF|Mini-Xception FP32|383/560|68.39%|76.55%|68.39%|67.84%|0.25|
|KDEF|FERPlus FP32|435/560|77.68%|86.98%|77.68%|77.15%|8.36|

Mini-Xception 此表使用已修正的機率正規化；現行部署版分數與標籤另存 CSV/JSON，未修改正式程式。
平均推論時間為筆電 CPU、2 intra-op / 1 inter-op 執行緒，預熱後每張一次 ORT run；不含讀檔、找臉、模型載入、網路或網頁。不是 Pi FPS。

## 分母與逐類結果

### V_Expression v1
- 全部：508；有框：508；覆蓋率：100.00%。有框不等於人工驗證框正確。
- 現行 Mini-Xception 觸發第二次 Softmax：234 張；修正前後 top-1 改變：0 張。
- FERPlus 真實標籤 sad 的八類預測：{'neutral': 126, 'happy': 1}；四類預測：{'neutral': 126, 'happy': 1}。

|模型|類別|Precision|Recall|F1|答對|錯誤（含無臉）|總數|
|---|---|---:|---:|---:|---:|---:|---:|
|Mini-Xception FP32|neutral|47.03%|87.40%|61.16%|111|16|127|
|Mini-Xception FP32|happy|83.46%|83.46%|83.46%|106|21|127|
|Mini-Xception FP32|sad|32.35%|34.65%|33.46%|44|83|127|
|Mini-Xception FP32|anger|100.00%|7.09%|13.24%|9|118|127|
|FERPlus FP32|neutral|32.56%|100.00%|49.13%|127|0|127|
|FERPlus FP32|happy|96.94%|74.80%|84.44%|95|32|127|
|FERPlus FP32|sad|0.00%|0.00%|0.00%|0|127|127|
|FERPlus FP32|anger|100.00%|14.17%|24.83%|18|109|127|

有框子集（分母獨立列示）：

|模型|有框數|Accuracy|Macro P|Macro R|Macro F1|
|---|---:|---:|---:|---:|---:|
|Mini-Xception FP32|508|53.15%|65.71%|53.15%|47.83%|
|FERPlus FP32|508|47.24%|57.38%|47.24%|39.60%|

### KDEF
- 全部：560；有框：560；覆蓋率：100.00%。有框不等於人工驗證框正確。
- 現行 Mini-Xception 觸發第二次 Softmax：393 張；修正前後 top-1 改變：0 張。
- FERPlus 真實標籤 sad 的八類預測：{'sad': 96, 'neutral': 42, 'happy': 2}；四類預測：{'sad': 96, 'neutral': 42, 'happy': 2}。

|模型|類別|Precision|Recall|F1|答對|錯誤（含無臉）|總數|
|---|---|---:|---:|---:|---:|---:|---:|
|Mini-Xception FP32|neutral|79.45%|41.43%|54.46%|58|82|140|
|Mini-Xception FP32|happy|89.17%|100.00%|94.28%|140|0|140|
|Mini-Xception FP32|sad|45.70%|83.57%|59.09%|117|23|140|
|Mini-Xception FP32|anger|91.89%|48.57%|63.55%|68|72|140|
|FERPlus FP32|neutral|54.26%|100.00%|70.35%|140|0|140|
|FERPlus FP32|happy|98.59%|100.00%|99.29%|140|0|140|
|FERPlus FP32|sad|95.05%|68.57%|79.67%|96|44|140|
|FERPlus FP32|anger|100.00%|42.14%|59.30%|59|81|140|

有框子集（分母獨立列示）：

|模型|有框數|Accuracy|Macro P|Macro R|Macro F1|
|---|---:|---:|---:|---:|---:|
|Mini-Xception FP32|560|68.39%|76.55%|68.39%|67.84%|
|FERPlus FP32|560|77.68%|86.98%|77.68%|77.15%|

## INT8
```json
{
  "path": "models/mini_xception_int8.onnx",
  "sha256": "d4b1e0ec9b58f818f80ae04f245bf3ace9615f134b99a6df74c383b5f6cdcf2d",
  "bytes": 71779,
  "output_op": "Softmax",
  "node_types": {
    "Reshape": 6,
    "DynamicQuantizeLinear": 10,
    "Mul": 20,
    "ConvInteger": 9,
    "Cast": 10,
    "Add": 6,
    "Relu": 5,
    "MaxPool": 4,
    "GlobalAveragePool": 1,
    "Squeeze": 1,
    "MatMulInteger": 1,
    "Softmax": 1
  },
  "status": "unavailable",
  "error": "NotImplemented: [ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : Could not find an implementation for ConvInteger(10) node with name 'Conv__70_quant'"
}
```
FERPlus INT8 未存在於本機，本次不下載、轉換或以 FP32 冒充。

## 重現與限制
- 詳細命令、版本、模型／來源雜湊、完整未裁剪八類輸出機率均見 results.json；predictions.csv 每張一列。
- metrics.csv 分開 all_images / detected_images；per_class.csv 包含兩種分母的逐類答對、錯誤與無臉數。
- 混淆矩陣使用全部圖片，右側 No face 為棄答；無臉列為 FN，不是另一個情緒類別，macro 平均僅四類。
- 若皆有框，兩種分母的結果相同；不要把 100% 偵測覆蓋率寫成 100% 情緒準確率。
- 不改標籤、不刪錯誤照片；KDEF A/B 同一人不是獨立人物。未做模型完整訓練資料交集或近似照片查重。
- KDEF 是控制光線、無眼鏡的擺拍，不能替代 Pi 真實環境／眼鏡／低光測試。測試集不供調參後再宣稱未見資料。
- 這是四類條件式比較，不是官方七類／八類測試成績，也不是內心情緒或陪伴效果的量測。
- KDEF 原圖和 crop 不在報告中，不可隨報告上傳 GitHub。

## 來源
- [KDEF 原始資料與編碼](https://kdef.se/home/aboutKDEF)：Lundqvist, D., Flykt, A., & Öhman, A. (1998). The Karolinska Directed Emotional Faces - KDEF. Karolinska Institutet. ISBN 91-630-7164-9.
- [KDEF 使用與出版限制](https://kdef.se/faq/using-and-publishing-kdef-and-akdef)。
- [V_Expression v1](https://data.mendeley.com/datasets/9gr9cn3bbn/1)：Hoang-Anh Nguyen The, Ha Nguyen Dang, Chau Ma Thi，DOI 10.17632/9gr9cn3bbn.1，CC BY 4.0；本實驗使用裁切圖。
- [FERPlus ONNX 模型規格](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus)。
