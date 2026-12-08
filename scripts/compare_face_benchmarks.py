"""Audit fixed deployed face weights on frozen V_Expression and KDEF crops.

The only corrected behavior is conditional normalization of the legacy model's
already-softmax output. Production code and previous artifacts are untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_face_models import LABELS, load_models, read_image, sha256
from src.video.ferplus import FER_LABELS, fer_scores, fer_tensor

LEGACY_LABELS = ('neutral', 'happy', 'sad', 'anger', 'fear', 'surprise', 'disgust')
DISPLAY = {'legacy_corrected': 'Mini-Xception FP32', 'ferplus': 'FERPlus FP32',
           'legacy_deployed': 'Mini-Xception deployed', 'legacy_int8': 'Mini-Xception INT8'}


def conditional_scores(output):
    values = np.asarray(output, dtype=np.float64).reshape(-1)
    if values.size != 7 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Expected seven finite, nonnegative legacy probabilities')
    if not np.isclose(values.sum(), 1., atol=1e-5):
        raise ValueError('Legacy output is not a probability distribution')
    mass = values[:4].sum()
    if mass <= 0:
        raise ValueError('No probability mass in target classes')
    scores = values[:4] / mass
    return dict(label=LABELS[int(scores.argmax())], confidence=float(scores.max()),
                scores=dict(zip(LABELS, scores.tolist())),
                full_label=LEGACY_LABELS[int(values.argmax())],
                full_scores=dict(zip(LEGACY_LABELS, values.tolist())),
                discarded_mass=float(values[4:].sum()))


def summarize(truth, predictions):
    """None is an abstention, counted as wrong/FN in the all-images denominator."""
    if not truth or len(truth) != len(predictions):
        raise ValueError('Require equal, nonempty lists')
    matrix = np.zeros((4, 5), dtype=np.int64)
    for actual, predicted in zip(truth, predictions):
        matrix[LABELS.index(actual), 4 if predicted is None else LABELS.index(predicted)] += 1
    tp = np.diag(matrix[:, :4]).astype(float)
    support, pred_count = matrix.sum(axis=1), matrix[:, :4].sum(axis=0)
    precision = np.divide(tp, pred_count, out=np.zeros(4), where=pred_count > 0)
    recall = np.divide(tp, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(4),
                   where=precision + recall > 0)
    return dict(count=len(truth), correct=int(tp.sum()), abstentions=int(matrix[:, 4].sum()),
                accuracy=float(tp.sum() / len(truth)), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), macro_f1=float(f1.mean()),
                confusion_matrix=matrix.tolist(), per_class={label: dict(
                    precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]),
                    support=int(support[i]), correct=int(tp[i]), incorrect=int(support[i] - tp[i]),
                    no_face=int(matrix[i, 4])) for i, label in enumerate(LABELS)})


def prepared_records(directory, expected_dataset):
    directory = Path(directory).resolve()
    report_path = directory / 'preparation.json'
    prep = json.loads(report_path.read_text(encoding='utf-8'))
    if prep['dataset'] != expected_dataset or sha256(directory / 'manifest.csv') != prep['manifest_sha256']:
        raise ValueError('Wrong dataset or changed manifest')
    records = prep['records']
    if len(records) != prep['selected'] or dict(Counter(r['label'] for r in records)) != prep['selected_per_class']:
        raise ValueError('Preparation counts inconsistent')
    if set(r['label'] for r in records) != set(LABELS):
        raise ValueError('Require four classes without relabelling')
    config = prep['detector']
    fixed = dict(backend='haar', scale_factor=1.1, min_neighbors=5, min_size=[36, 36], max_image_side=640)
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError('Detector settings differ from fixed V_Expression protocol')
    import cv2
    if config['opencv'] != cv2.__version__:
        raise ValueError('Prepared detector OpenCV version differs; explicitly re-prepare both datasets')
    with (directory / 'manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        manifest = list(csv.DictReader(stream))
    selected_manifest = [(r['image_path'], r['label'], r['crop_sha256']) for r in records if r['status'] == 'ok']
    if [(r['image_path'], r['label'], r['expected_sha']) for r in manifest] != selected_manifest:
        raise ValueError('Manifest and complete selection disagree')
    for row in records:
        if row['status'] not in ('ok', 'no_face'):
            raise ValueError(f'Unresolved source status; cannot silently drop {row["filename"]}')
        if row['status'] == 'ok':
            path = (directory / row['image_path']).resolve()
            if not path.is_relative_to(directory) or sha256(path) != row['crop_sha256']:
                raise ValueError(f'Changed/unsafe crop: {row["filename"]}')
    return prep, records


def legacy_tensor(crop):
    import cv2
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return (cv2.resize(gray, (48, 48)).astype(np.float32) / 255.).reshape(1, 1, 48, 48)


def graph_info(path):
    import onnx
    graph = onnx.load(str(path)).graph
    producer = next(n for n in graph.node if graph.output[0].name in n.output)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha256(path), bytes=path.stat().st_size,
                output_op=producer.op_type, node_types=dict(Counter(n.op_type for n in graph.node)))


def int8_session():
    import onnxruntime as ort
    path = ROOT / 'models/mini_xception_int8.onnx'
    if not path.exists():
        return None, dict(status='not_present')
    info = graph_info(path)
    if info['sha256'] != 'd4b1e0ec9b58f818f80ae04f245bf3ace9615f134b99a6df74c383b5f6cdcf2d':
        return None, dict(info, status='unavailable', error='INT8 hash changed; label contract requires re-audit')
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    try:
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or inputs[0].shape[1:] != [1, 48, 48] or outputs[0].shape[-1] != 7:
            raise ValueError('Unexpected INT8 input/output; verify its label provenance before evaluation')
        # Dynamic quantization keeps float input/output; warm-up also tests kernel support.
        conditional_scores(session.run(None, {inputs[0].name: np.zeros((1, 1, 48, 48), np.float32)})[0])
    except Exception as exc:
        return None, dict(info, status='unavailable', error=f'{type(exc).__name__}: {exc}')
    return session, dict(info, status='available', providers=session.get_providers())


def evaluate(prepared, models, quantized):
    dataset, directory = prepared
    prep, samples = prepared_records(directory, dataset)
    records = []
    for index, source in enumerate(samples, 1):
        row = dict(index=index, filename=source['filename'], subject=source['subject'],
                   label=source['label'], status=source['status'], source_sha256=source['sha256'],
                   crop_sha256=source.get('crop_sha256'), bbox=source.get('bbox'), predictions={})
        if row['status'] == 'ok':
            crop = read_image(Path(directory) / source['image_path'])
            for name, model in models.items():
                start = perf_counter()
                tensor = legacy_tensor(crop) if name == 'legacy' else fer_tensor(crop)
                preprocess_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                output = model.session.run(None, {model.input_name: tensor})[0]
                inference_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                deployed = model.predict(crop)
                deployed_ms = (perf_counter() - start) * 1000
                if name == 'legacy':
                    corrected = conditional_scores(output)
                    selected = np.asarray(output).reshape(-1)[:4].astype(np.float32)
                    second_softmax = not (np.all(selected >= 0) and abs(float(selected.sum()) - 1.) < .05)
                    corrected.update(second_softmax_in_deployed=bool(second_softmax),
                                     inference_ms=inference_ms, preprocess_ms=preprocess_ms)
                    if deployed.label != corrected['label']:
                        raise ValueError('Unexpected top-1 change: normalization should preserve argmax')
                    row['predictions']['legacy_corrected'] = corrected
                    row['predictions']['legacy_deployed'] = dict(label=deployed.label,
                        confidence=deployed.confidence, scores=deployed.scores, adapter_ms=deployed_ms)
                else:
                    scores = fer_scores(output)
                    if (scores['four_label'] != deployed.label
                            or not np.allclose(list(scores['four_scores'].values()), list(deployed.scores.values()))):
                        raise ValueError('FERPlus offline/live adapter mismatch')
                    row['predictions']['ferplus'] = dict(label=deployed.label, confidence=deployed.confidence,
                        scores=deployed.scores, full_label=scores['full_label'], full_scores=scores['full_scores'],
                        discarded_mass=scores['discarded_mass'], inference_ms=inference_ms,
                        preprocess_ms=preprocess_ms, adapter_ms=deployed_ms)
            if quantized is not None:
                tensor = legacy_tensor(crop)
                start = perf_counter()
                raw = quantized.run(None, {quantized.get_inputs()[0].name: tensor})[0]
                elapsed = (perf_counter() - start) * 1000
                row['predictions']['legacy_int8'] = dict(conditional_scores(raw), inference_ms=elapsed)
        records.append(row)
        if index % 50 == 0 or index == len(samples):
            print(f'[{dataset}] {index}/{len(samples)}', flush=True)
    variants = ['legacy_deployed', 'legacy_corrected', 'ferplus'] + (['legacy_int8'] if quantized else [])
    metrics = {}
    detected = [row for row in records if row['status'] == 'ok']
    for name in variants:
        def metric(rows):
            return summarize([r['label'] for r in rows],
                             [r['predictions'].get(name, {}).get('label') for r in rows]) if rows else None
        timings = [r['predictions'][name]['inference_ms'] for r in detected
                   if 'inference_ms' in r['predictions'][name]]
        adapter = [r['predictions'][name]['adapter_ms'] for r in detected
                   if 'adapter_ms' in r['predictions'][name]]
        metrics[name] = dict(all_images=metric(records), detected_images=metric(detected),
                             mean_ort_ms=float(np.mean(timings)) if timings else None,
                             mean_adapter_ms=float(np.mean(adapter)) if adapter else None)
    sad = [r['predictions']['ferplus'] for r in detected if r['label'] == 'sad']
    corrected = [r['predictions']['legacy_corrected'] for r in detected]
    return dict(dataset=dataset, preparation_sha256=sha256(Path(directory) / 'preparation.json'),
        preparation=prep, total=len(records), detected=len(detected), face_coverage=len(detected)/len(records),
        results=metrics, records=records, diagnostics=dict(
            legacy_double_softmax_count=sum(r['second_softmax_in_deployed'] for r in corrected),
            legacy_top1_changes=sum(r['predictions']['legacy_deployed']['label'] != r['predictions']['legacy_corrected']['label'] for r in detected),
            legacy_mean_absolute_confidence_change=float(np.mean([abs(r['predictions']['legacy_corrected']['confidence'] - r['predictions']['legacy_deployed']['confidence']) for r in detected])) if detected else None,
            ferplus_sad_full_predictions=dict(Counter(r['full_label'] for r in sad)),
            ferplus_sad_four_predictions=dict(Counter(r['label'] for r in sad)),
            ferplus_full_to_four_top1_changes=sum(r['predictions']['ferplus']['full_label'] != r['predictions']['ferplus']['label'] for r in detected)))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(output, datasets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['legacy_corrected', 'ferplus']
    if all('legacy_int8' in d['results'] for d in datasets):
        names.append('legacy_int8')
    colors = ['#28769c', '#c75555', '#518153']
    for data in datasets:
        slug = 'kdef' if data['dataset'] == 'KDEF' else 'vexpression'
        for name in names:
            metrics = data['results'][name]['all_images']
            matrix = np.array(metrics['confusion_matrix'])
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.imshow(matrix, cmap='Blues', vmin=0)
            ax.set(xticks=range(5), yticks=range(4), xticklabels=(*LABELS, 'No face'),
                   yticklabels=LABELS, xlabel='Prediction', ylabel='Dataset label',
                   title=f'{data["dataset"]}: {DISPLAY[name]}\nAll {data["total"]} images; detected {data["detected"]}')
            for i in range(4):
                for j in range(5):
                    ax.text(j, i, matrix[i, j], ha='center', va='center',
                            color='white' if matrix[i, j] > matrix.max()/2 else 'black')
            fig.tight_layout()
            fig.savefig(output / f'{slug}_{name}_confusion.png', dpi=180)
            plt.close(fig)
        for metric in ['f1', 'recall']:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            x, width = np.arange(4), .8 / len(names)
            for i, name in enumerate(names):
                values = [data['results'][name]['all_images']['per_class'][l][metric]*100 for l in LABELS]
                bars = ax.bar(x + (i-(len(names)-1)/2)*width, values, width, label=DISPLAY[name], color=colors[i])
                ax.bar_label(bars, fmt='%.1f', fontsize=9, padding=3)
            ax.set(xticks=x, xticklabels=LABELS, ylim=(0, 116), ylabel=f'{metric.upper()} (%)',
                   title=f'{data["dataset"]}: per-class {metric.upper()} (all n={data["total"]})')
            ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=len(names), fontsize=9)
            fig.tight_layout()
            fig.savefig(output / f'{slug}_{metric}.png', dpi=180)
            plt.close(fig)
    for metric in ['accuracy', 'macro_f1']:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        x, width = np.arange(len(datasets)), .8 / len(names)
        for i, name in enumerate(names):
            bars = ax.bar(x + (i-(len(names)-1)/2)*width,
                          [d['results'][name]['all_images'][metric]*100 for d in datasets],
                          width, label=DISPLAY[name], color=colors[i])
            ax.bar_label(bars, fmt='%.2f', padding=3)
        ax.set(xticks=x, xticklabels=[f'{d["dataset"]}\nn={d["total"]}' for d in datasets],
               ylim=(0, 116), ylabel=f'{metric} (%)', title='Frozen four-class benchmark; all selected images')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.16), ncol=len(names), fontsize=9)
        fig.tight_layout()
        fig.savefig(output / f'dataset_{metric}.png', dpi=180)
        plt.close(fig)
    cells = []
    for data in datasets:
        for name in names:
            m = data['results'][name]['all_images']
            cells.append([data['dataset'], DISPLAY[name], str(m['count']),
                          f'{m["accuracy"]:.2%}', f'{m["macro_f1"]:.2%}'])
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis('off')
    table = ax.table(cellText=cells, colLabels=['Dataset', 'Model', 'Images', 'Accuracy', 'Macro F1'],
                     cellLoc='center', loc='center', colWidths=[.23,.28,.12,.18,.19])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for (row, _), cell in table.get_celld().items():
        cell.set_facecolor('#e7eef2' if row == 0 else 'white')
    ax.set_title('Offline four-class comparison; all images; no retraining', pad=14)
    fig.tight_layout()
    fig.savefig(output / 'summary_table.png', dpi=180)
    plt.close(fig)


def write_results(output, result):
    flat, table, per_class = [], [], []
    for data in result['datasets']:
        for row in data['records']:
            item = dict(dataset=data['dataset'], image=row['filename'], subject=row['subject'],
                        reference=row['label'], face_detected=row['status']=='ok',
                        source_sha256=row['source_sha256'], crop_sha256=row['crop_sha256'],
                        bbox=json.dumps(row['bbox']))
            for name in data['results']:
                prediction = row['predictions'].get(name, {})
                for key in ['label', 'confidence', 'full_label', 'discarded_mass', 'inference_ms', 'adapter_ms']:
                    item[f'{name}_{key}'] = prediction.get(key)
                item[f'{name}_scores'] = json.dumps(prediction.get('scores', {}))
                item[f'{name}_full_scores'] = json.dumps(prediction.get('full_scores', {}))
            flat.append(item)
        for name, value in data['results'].items():
            for scope in ['all_images', 'detected_images']:
                m = value[scope]
                if m is None:
                    continue
                table.append(dict(dataset=data['dataset'], model=name, scope=scope,
                                  **{k:m[k] for k in ['count','correct','abstentions','accuracy','macro_precision','macro_recall','macro_f1']},
                                  face_detected=data['detected'], face_total=data['total'],
                                  face_coverage=data['face_coverage'], mean_ort_ms=value['mean_ort_ms'],
                                  mean_adapter_ms=value['mean_adapter_ms']))
                for label, metrics in m['per_class'].items():
                    per_class.append(dict(dataset=data['dataset'], model=name, scope=scope, label=label, **metrics))
    for filename, rows in [('predictions.csv', flat), ('metrics.csv', table), ('per_class.csv', per_class)]:
        write_csv(output / filename, rows)
    with (output / 'results.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    plots(output, result['datasets'])
    lines = ['# 四類臉部模型：離線跨資料集比較', '',
             '固定權重、固定 Haar 裁切，不訓練、不調參。以下均為全部所選圖片分母；未找到臉計為錯誤／漏判，不算中性。', '',
             '|資料集|模型|答對／全部|Accuracy|Macro Precision|Macro Recall|Macro F1|ORT 平均 ms|',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in table:
        if row['scope'] == 'all_images' and row['model'] != 'legacy_deployed':
            lines.append(f'|{row["dataset"]}|{DISPLAY[row["model"]]}|{row["correct"]}/{row["count"]}|'
                         + '|'.join(f'{row[k]*100:.2f}%' for k in ['accuracy','macro_precision','macro_recall','macro_f1'])
                         + f'|{row["mean_ort_ms"]:.2f}|')
    lines += ['', 'Mini-Xception 此表使用已修正的機率正規化；現行部署版分數與標籤另存 CSV/JSON，未修改正式程式。',
              '平均推論時間為筆電 CPU、2 intra-op / 1 inter-op 執行緒，預熱後每張一次 ORT run；不含讀檔、找臉、模型載入、網路或網頁。不是 Pi FPS。', '', '## 分母與逐類結果']
    for data in result['datasets']:
        lines += ['', f'### {data["dataset"]}',
                  f'- 全部：{data["total"]}；有框：{data["detected"]}；覆蓋率：{data["face_coverage"]:.2%}。有框不等於人工驗證框正確。',
                  f'- 現行 Mini-Xception 觸發第二次 Softmax：{data["diagnostics"]["legacy_double_softmax_count"]} 張；修正前後 top-1 改變：{data["diagnostics"]["legacy_top1_changes"]} 張。',
                  f'- FERPlus 真實標籤 sad 的八類預測：{data["diagnostics"]["ferplus_sad_full_predictions"]}；四類預測：{data["diagnostics"]["ferplus_sad_four_predictions"]}。', '',
                  '|模型|類別|Precision|Recall|F1|答對|錯誤（含無臉）|總數|', '|---|---|---:|---:|---:|---:|---:|---:|']
        for name, results in data['results'].items():
            if name == 'legacy_deployed':
                continue
            for label, m in results['all_images']['per_class'].items():
                lines.append(f'|{DISPLAY[name]}|{label}|{m["precision"]:.2%}|{m["recall"]:.2%}|{m["f1"]:.2%}|{m["correct"]}|{m["incorrect"]}|{m["support"]}|')
        lines += ['', '有框子集（分母獨立列示）：', '', '|模型|有框數|Accuracy|Macro P|Macro R|Macro F1|', '|---|---:|---:|---:|---:|---:|']
        for name, results in data['results'].items():
            if name == 'legacy_deployed':
                continue
            m = results['detected_images']
            lines.append(f'|{DISPLAY[name]}|{m["count"]}|{m["accuracy"]:.2%}|{m["macro_precision"]:.2%}|{m["macro_recall"]:.2%}|{m["macro_f1"]:.2%}|' if m else f'|{DISPLAY[name]}|0|N/A|N/A|N/A|N/A|')
    lines += ['', '## INT8', '```json', json.dumps(result['models']['legacy_int8'], ensure_ascii=False, indent=2), '```',
              'FERPlus INT8 未存在於本機，本次不下載、轉換或以 FP32 冒充。', '', '## 重現與限制',
              '- 詳細命令、版本、模型／來源雜湊、完整未裁剪八類輸出機率均見 results.json；predictions.csv 每張一列。',
              '- metrics.csv 分開 all_images / detected_images；per_class.csv 包含兩種分母的逐類答對、錯誤與無臉數。',
              '- 混淆矩陣使用全部圖片，右側 No face 為棄答；無臉列為 FN，不是另一個情緒類別，macro 平均僅四類。',
              '- 若皆有框，兩種分母的結果相同；不要把 100% 偵測覆蓋率寫成 100% 情緒準確率。',
              '- 不改標籤、不刪錯誤照片；KDEF A/B 同一人不是獨立人物。未做模型完整訓練資料交集或近似照片查重。',
              '- KDEF 是控制光線、無眼鏡的擺拍，不能替代 Pi 真實環境／眼鏡／低光測試。測試集不供調參後再宣稱未見資料。',
              '- 這是四類條件式比較，不是官方七類／八類測試成績，也不是內心情緒或陪伴效果的量測。',
              '- KDEF 原圖和 crop 不在報告中，不可隨報告上傳 GitHub。', '',
              '## 來源',
              '- [KDEF 原始資料與編碼](https://kdef.se/home/aboutKDEF)：Lundqvist, D., Flykt, A., & Öhman, A. (1998). The Karolinska Directed Emotional Faces - KDEF. Karolinska Institutet. ISBN 91-630-7164-9.',
              '- [KDEF 使用與出版限制](https://kdef.se/faq/using-and-publishing-kdef-and-akdef)。',
              '- [V_Expression v1](https://data.mendeley.com/datasets/9gr9cn3bbn/1)：Hoang-Anh Nguyen The, Ha Nguyen Dang, Chau Ma Thi，DOI 10.17632/9gr9cn3bbn.1，CC BY 4.0；本實驗使用裁切圖。',
              '- [FERPlus ONNX 模型規格](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus)。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    slide = ['# 簡報精簡結果', '', '|資料集（全部圖片）|模型|Accuracy|Macro F1|', '|---|---|---:|---:|']
    for row in table:
        if row['scope']=='all_images' and row['model'] != 'legacy_deployed':
            slide.append(f'|{row["dataset"]}（{row["count"]}張）|{DISPLAY[row["model"]]}|{row["accuracy"]:.2%}|{row["macro_f1"]:.2%}|')
    slide += ['', '固定同批圖片及 Haar 裁切、無重新訓練；為筆電離線四類比較，不能代表樹莓派實機準確率。',
              'Mini-Xception 修正分數正規化的前後標籤差異，請同時參閱 report.md，不把分數提高誤稱準確率提高。']
    (output / 'slides.md').write_text('\n'.join(slide)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vexpression-prepared', type=Path, required=True)
    parser.add_argument('--kdef-prepared', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=ROOT / 'data/reports/vexpression_20261124/results.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / 'data/reports' / ('face_benchmarks_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    models = load_models()  # Pinned hashes, ONNX required; never accept heuristic.
    info = {name: dict(graph_info(model.model_path), providers=model.session.get_providers(),
                      inputs=[dict(name=v.name, shape=v.shape, type=v.type) for v in model.session.get_inputs()],
                      outputs=[dict(name=v.name, shape=v.shape, type=v.type) for v in model.session.get_outputs()])
            for name, model in models.items()}
    if info['legacy']['output_op'] != 'Softmax' or info['ferplus']['output_op'] != 'Add':
        raise ValueError('Model output semantics changed; stop for re-audit')
    quantized, info['legacy_int8'] = int8_session()
    print('[int8]', info['legacy_int8']['status'], info['legacy_int8'].get('error',''), flush=True)
    for _ in range(3):
        for model in models.values():
            model.predict(np.full((80, 80, 3), 127, dtype=np.uint8))
    datasets = [evaluate((name, path), models, quantized) for name, path in
                [('V_Expression v1', args.vexpression_prepared), ('KDEF', args.kdef_prepared)]]
    previous = dict(status='not_available')
    if args.previous.is_file():
        old = json.loads(args.previous.read_text(encoding='utf-8'))
        index = {r['image']:r for r in old['records']}
        if set(index) != {Path(r['filename']).stem + '.png' for r in datasets[0]['records'] if r['status'] == 'ok'}:
            raise ValueError('Previous/current V_Expression samples differ')
        changes = Counter()
        for row in datasets[0]['records']:
            if row['status'] != 'ok':
                continue
            prior = index[Path(row['filename']).stem + '.png']
            if row['crop_sha256'] != prior['sha256']:
                raise ValueError('V_Expression crop differs from prior report')
            for name, key in [('legacy', 'legacy_deployed'), ('ferplus', 'ferplus')]:
                changes[name] += prior[name]['label'] != row['predictions'][key]['label']
        previous = dict(status='compared', sha256=sha256(args.previous), top1_changes=dict(changes),
                        previous_count=len(index), current_count=datasets[0]['total'])
    sources = ['scripts/compare_face_benchmarks.py', 'scripts/prepare_kdef_evaluation.py',
               'scripts/evaluate_face_models.py', 'scripts/prepare_vexpression_evaluation.py',
               'src/video/model.py', 'src/video/ferplus.py', 'src/video/face_detection.py', 'src/video/inference.py',
               'src/video/capture.py', 'src/shared_types.py', 'scripts/train_video_mini_xception.py', 'config/config.yaml']
    import cv2
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), protocol='fixed_haar_640_four_class_v1',
                  command=sys.argv, git_head=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                  git_branch=subprocess.check_output(['git','branch','--show-current'], cwd=ROOT, text=True).strip(),
                  platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                  python=sys.version, cv2_runtime_version=cv2.__version__,
                  haar_cascade_sha256=sha256(Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'),
                  packages={n:version(n) for n in ['numpy','opencv-python','Pillow','onnx','onnxruntime','matplotlib']},
                  source_sha256={p:sha256(ROOT / p) for p in sources}, models=info,
                  prior_vexpression=previous, datasets=datasets)
    write_results(output, result)
    print('[report]', output.resolve(), flush=True)
    for d in datasets:
        print(d['dataset'], {n: (r['all_images']['accuracy'],r['all_images']['macro_f1']) for n,r in d['results'].items()}, flush=True)


if __name__ == '__main__':
    main()
