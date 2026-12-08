# 簡報精簡結果

|資料集（全部圖片）|模型|Accuracy|Macro F1|
|---|---|---:|---:|
|V_Expression v1（508張）|Mini-Xception FP32|53.15%|47.83%|
|V_Expression v1（508張）|FERPlus FP32|47.24%|39.60%|
|KDEF（560張）|Mini-Xception FP32|68.39%|67.84%|
|KDEF（560張）|FERPlus FP32|77.68%|77.15%|

固定同批圖片及 Haar 裁切、無重新訓練；為筆電離線四類比較，不能代表樹莓派實機準確率。
Mini-Xception 修正分數正規化的前後標籤差異，請同時參閱 report.md，不把分數提高誤稱準確率提高。
