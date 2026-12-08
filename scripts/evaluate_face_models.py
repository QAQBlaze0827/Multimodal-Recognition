"""Compare deployed four-class face adapters on the same labelled face crops.

Reports are diagnostic by default, never an automatic claim of independent test
accuracy. No face detection, training, camera capture or database access occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ('neutral', 'happy', 'sad', 'anger')
LEGACY_SHA = 'cc3d71c2b35a08dbc1eef4cf2fb32e699ac9dea5f77e021367a41e9d8c887d23'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(truth, predictions):
    if not truth or len(truth) != len(predictions):
        raise ValueError('Require equal, nonempty truth and prediction lists')
    matrix = np.zeros((4, 4), dtype=np.int64)
    for expected, predicted in zip(truth, predictions):
        matrix[LABELS.index(expected), LABELS.index(predicted)] += 1
    tp = matrix.diagonal().astype(float)
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(4), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=precision + recall != 0)
    return dict(accuracy=float(tp.sum() / matrix.sum()),
                macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                macro_f1=float(f1.mean()), count=int(matrix.sum()), confusion_matrix=matrix.tolist(),
                per_class={label: dict(precision=float(precision[i]), recall=float(recall[i]),
                                      f1=float(f1[i]), support=int(support[i]))
                           for i, label in enumerate(LABELS)})


def load_samples(manifest=None, local_session=None):
    if local_session:
        base = Path(local_session).resolve()
        summary = json.loads((base / 'summary.json').read_text(encoding='utf-8'))
        if summary.get('status') != 'complete':
            raise ValueError('Local capture session is incomplete')
        raw = [dict(image_path=s['crop_file'], label=s['expected_label'],
                    expected_sha=s['crop_sha256']) for s in summary['samples']]
    else:
        manifest = Path(manifest).resolve()
        base = manifest.parent
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'image_path', 'label'} <= set(reader.fieldnames or []):
                raise ValueError('Manifest requires image_path,label columns')
            raw = list(reader)
    samples, seen = [], set()
    for row in raw:
        if row['label'] not in LABELS:
            raise ValueError(f"Unsupported label: {row['label']}; do not merge other emotions")
        path = (base / row['image_path']).resolve()
        digest = sha256(path)
        if row.get('expected_sha') and digest != row['expected_sha']:
            raise ValueError(f'Capture hash mismatch: {path.name}')
        if digest in seen:
            raise ValueError(f'Duplicate image bytes: {path.name}; review the manifest')
        seen.add(digest)
        samples.append(dict(path=path, label=row['label'], sha256=digest))
    if set(s['label'] for s in samples) != set(LABELS):
        raise ValueError('All four classes must have at least one image')
    return samples


def load_models():
    import cv2
    from src.video.model import VideoEmotionModel
    from src.video.ferplus import FerPlusEmotionModel
    path = ROOT / 'models/mini_xception_fp32.onnx'
    if sha256(path) != LEGACY_SHA:
        raise ValueError('Legacy weights changed; verify label order before evaluation')
    legacy = VideoEmotionModel(cv2, str(path), input_size=48)
    if legacy.backend != 'onnx' or legacy.session.get_outputs()[0].shape[-1] != 7:
        raise ValueError('Require the verified seven-class legacy ONNX, not heuristic fallback')
    return {'legacy': legacy, 'ferplus': FerPlusEmotionModel()}


def read_image(path):
    import cv2
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode {path.name}; no samples silently skipped')
    return image


def write_plots(output, results, records, samples, include_images, external=False, attribution=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for name, result in results.items():
        matrix = np.array(result['confusion_matrix'])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(matrix, cmap='Blues', vmin=0)
        ax.set(xticks=range(4), yticks=range(4), xticklabels=LABELS, yticklabels=LABELS,
               xlabel='Predicted label', ylabel='Reference label',
               title=f'{name}: {"external" if external else "diagnostic"} evaluation (n={result["count"]})')
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                        color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
        fig.tight_layout()
        fig.savefig(output / f'{name}_confusion.png', dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for index, (name, result) in enumerate(results.items()):
        ax.bar(np.arange(4) + (index - .5) * .35,
               [result['per_class'][label]['f1'] for label in LABELS], .35, label=name)
    ax.set(xticks=range(4), xticklabels=LABELS, ylim=(0, 1), ylabel='F1-score',
           title='External four-class comparison (detected faces)' if external else
                 'Diagnostic four-class comparison (not independent test accuracy)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'per_class_f1.png', dpi=160)
    plt.close(fig)

    keys = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'count')
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis('off')
    table = ax.table(cellText=[[key] + [str(r[key]) if key == 'count' else f'{r[key]:.2%}'
                                      for r in results.values()] for key in keys],
                     colLabels=['Metric', *results], cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)
    ax.set_title('V_Expression v1: detected-face classification' if external else
                 'Preliminary diagnostic results - not independent test accuracy')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=160)
    plt.close(fig)

    if include_images:
        # Fixed selection: first two correct and first two wrong cases per class/model.
        for name in results:
            selected = []
            for label in LABELS:
                for correct in (True, False):
                    selected.extend([i for i, row in enumerate(records)
                                     if row['label'] == label and
                                     (row[name]['label'] == label) == correct][:2])
            rows = (len(selected) + 3) // 4
            fig, axes = plt.subplots(rows, 4, figsize=(12, 4 * rows + 1), squeeze=False)
            for ax in axes.flat:
                ax.axis('off')
            for ax, i in zip(axes.flat, selected):
                row = records[i]
                ax.imshow(read_image(samples[i]['path'])[:, :, ::-1])
                ax.set_title(f'#{i + 1} Reference: {row["label"]}\n{name}: {row[name]["label"]} '
                             f'({row[name]["confidence"]:.0%} model score)', fontsize=10)
            fig.suptitle('V_Expression v1: first correct / incorrect examples per class' if external else
                         'LOCAL REVIEW ONLY - examples are not an independent test set')
            if attribution:
                import textwrap
                credit = attribution + ' License: https://creativecommons.org/licenses/by/4.0/'
                fig.text(.5, .015, textwrap.fill(credit, 125), ha='center', fontsize=8)
            fig.subplots_adjust(left=.025, right=.975, top=.93, bottom=.09,
                                wspace=.15, hspace=.35)
            suffix = 'examples' if external else 'examples_LOCAL_ONLY'
            fig.savefig(output / f'{name}_{suffix}.png', dpi=140)
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--local-session', type=Path, help='Existing capture folder with summary.json')
    source.add_argument('--manifest', type=Path, help='CSV: image_path,label; paths relative to CSV')
    parser.add_argument('--dataset-name', default='Local diagnostic face crops')
    parser.add_argument('--external-dataset', action='store_true',
                        help='V_Expression prepared manifest with preparation.json; no training or tuning')
    parser.add_argument('--include-images', action='store_true', help='Local-only example sheets; verify publication permission separately')
    parser.add_argument('--output', type=Path, help='Must be a new folder; default under ignored .cache/face_evaluation')
    args = parser.parse_args(argv)
    samples = load_samples(args.manifest, args.local_session)
    preparation = None
    if args.external_dataset:
        if not args.manifest:
            parser.error('--external-dataset requires --manifest')
        preparation = json.loads((args.manifest.parent / 'preparation.json').read_text(encoding='utf-8'))
        if preparation['dataset'] != 'V_Expression v1':
            raise ValueError('External mode currently requires V_Expression v1 provenance')
        if preparation['manifest_sha256'] != sha256(args.manifest):
            raise ValueError('Prepared manifest changed')
        if preparation['status_counts'].get('ok', 0) != len(samples):
            raise ValueError('Preparation count does not match evaluation manifest')
    models = load_models()
    output = args.output or ROOT / '.cache/face_evaluation' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, sample in enumerate(samples):
        frame = read_image(sample['path'])
        row = dict(index=index + 1, image=sample['path'].name, sha256=sample['sha256'], label=sample['label'])
        for name, model in models.items():
            prediction = model.predict(frame)
            if prediction.confidence <= 0 or not np.isfinite(list(prediction.scores.values())).all():
                raise ValueError('Invalid model output; evaluation stopped without dropping the sample')
            row[name] = dict(label=prediction.label, confidence=prediction.confidence, scores=prediction.scores)
        records.append(row)
        if (index + 1) % 25 == 0 or index + 1 == len(samples):
            print(f'[eval] {index + 1}/{len(samples)}', flush=True)
    truth = [row['label'] for row in records]
    results = {name: metrics(truth, [row[name]['label'] for row in records]) for name in models}
    if preparation:
        total = preparation['selected'] - preparation['status_counts'].get('duplicate_pixels', 0)
        for result in results.values():
            result['pipeline_total'] = total
            result['detected_face_coverage'] = len(samples) / total
            result['correct_over_all_unique_images'] = (
                sum(result['confusion_matrix'][i][i] for i in range(4)) / total)
    report = dict(dataset=args.dataset_name,
                  evaluation_role='external_dataset_comparison' if preparation else 'diagnostic_not_independent_test',
                  preparation=preparation,
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  source_sha256={path: sha256(ROOT / path) for path in (
                      'scripts/evaluate_face_models.py', 'scripts/prepare_vexpression_evaluation.py',
                      'src/video/model.py', 'src/video/ferplus.py', 'src/video/face_detection.py')},
                  labels=LABELS, results=results, records=records,
                  models={name: dict(sha256=sha256(model.model_path), backend=model.backend,
                                     providers=model.session.get_providers()) for name, model in models.items()},
                  packages={name: version(name) for name in ('numpy', 'onnxruntime', 'matplotlib', 'Pillow')})
    (output / 'results.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    with (output / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index', 'image', 'sha256', 'reference', 'legacy_prediction', 'ferplus_prediction'])
        for row in records:
            writer.writerow([row['index'], row['image'], row['sha256'], row['label'], row['legacy']['label'], row['ferplus']['label']])
    write_plots(output, results, records, samples, args.include_images, args.external_dataset,
                preparation['attribution'] if preparation else '')
    print(json.dumps(results, indent=2))
    print(f'[eval] Outputs: {output}')


if __name__ == '__main__':
    main()
