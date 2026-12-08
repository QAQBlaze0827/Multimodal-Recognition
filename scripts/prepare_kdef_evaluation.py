"""Prepare original, frontal KDEF four-class crops; never train or overwrite data."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_face_models import read_image, sha256

CODES = {'NE': 'neutral', 'HA': 'happy', 'SA': 'sad', 'AN': 'anger'}
PATTERN = re.compile(r'([AB])([FM])(0[1-9]|[12][0-9]|3[0-5])(NE|HA|SA|AN)S\.JPG', re.I)


def select_original(name):
    parts = PurePosixPath(name).parts
    if len(parts) != 4 or parts[:2] != ('KDEF_and_AKDEF', 'KDEF'):
        return None
    match = PATTERN.fullmatch(parts[-1])
    if not match:
        return None
    session, gender, identity, code = (v.upper() for v in match.groups())
    if parts[-2].upper() != session + gender + identity:
        raise ValueError(f'KDEF folder/filename mismatch: {name}')
    return dict(filename=parts[-1], archive_member=name, session=session,
                subject=gender + identity, label=CODES[code], angle='S')


def extract_preserving(archive, destination):
    """Validate every destination first; reuse only byte-identical existing files."""
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as zipped:
        seen, entries = set(), zipped.infolist()
        for item in entries:
            name = item.filename
            parts = PurePosixPath(name).parts
            mode = item.external_attr >> 16
            if (not parts or name.startswith('/') or '\\' in item.orig_filename or ':' in name
                    or '..' in parts or stat.S_ISLNK(mode)):
                raise ValueError(f'Unsafe ZIP member: {name}')
            target = destination.joinpath(*parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f'ZIP destination escapes root: {name}')
            key = '/'.join(parts).casefold()
            if key in seen:
                raise ValueError(f'Duplicate ZIP destination: {name}')
            seen.add(key)
        required = sum(i.file_size for i in entries)
        destination.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination).free < required:
            raise ValueError('Not enough free disk space for extraction')
        for item in entries:
            target = destination.joinpath(*PurePosixPath(item.filename).parts)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            payload = zipped.read(item)  # zipfile also validates CRC.
            if target.exists():
                if not target.is_file() or sha256(target) != hashlib.sha256(payload).hexdigest():
                    raise ValueError(f'Existing file differs; refusing overwrite: {target}')
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(payload)
        return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'data/datasets/KDEF_and_AKDEF.zip')
    parser.add_argument('--root', type=Path, default=ROOT / 'data/datasets/kdef_original')
    args = parser.parse_args()
    root = args.root.resolve()
    archive_hash = sha256(args.archive)
    entries = extract_preserving(args.archive, root / 'extracted')
    selected = [row for item in entries if (row := select_original(item.filename))]
    selected.sort(key=lambda row: row['filename'])
    if not selected or set(row['label'] for row in selected) != set(CODES.values()):
        raise ValueError('Expected original KDEF with all four selected labels')
    if len({r['filename'].casefold() for r in selected}) != len(selected):
        raise ValueError('Duplicate selected filenames')

    import cv2
    from src.video.face_detection import FaceDetector, FaceDetectorConfig
    output = root / ('prepared_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    (output / 'crops').mkdir(parents=True, exist_ok=False)
    detector = FaceDetector(cv2, FaceDetectorConfig(backend='haar'))
    records, seen_pixels = [], {}
    try:
        for i, item in enumerate(selected, 1):
            source = root / 'extracted' / item['archive_member']
            row = dict(item, sha256=sha256(source))
            frame = read_image(source)  # Decode errors stop, never disappear from denominator.
            row['original_shape'] = list(frame.shape)
            digest = hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).hexdigest()
            row['pixel_sha256'] = digest
            row['duplicate_of'] = seen_pixels.get(digest)
            seen_pixels.setdefault(digest, item['filename'])
            scale = min(1., 640 / max(frame.shape[:2]))
            if scale < 1:
                frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                                   interpolation=cv2.INTER_AREA)
            row['detector_shape'] = list(frame.shape)
            face = detector.detect(frame)
            if face is None:
                row['status'] = 'no_face'
            else:
                x, y, w, h = face.bbox
                crop = frame[y:y + h, x:x + w]
                path = output / 'crops' / (source.stem + '.png')
                ok, encoded = cv2.imencode('.png', crop)
                if not ok:
                    raise ValueError(f'Cannot encode {source.name}')
                with path.open('xb') as stream:
                    stream.write(encoded.tobytes())
                row.update(status='ok', bbox=list(face.bbox), detection_score=face.confidence,
                           image_path=path.relative_to(output).as_posix(), crop_sha256=sha256(path))
            records.append(row)
            if i % 50 == 0 or i == len(selected):
                print(f'[crop] {i}/{len(selected)}', flush=True)
    finally:
        detector.close()
    manifest = output / 'manifest.csv'
    with manifest.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_path', 'label', 'expected_sha', 'subject'])
        for row in records:
            if row['status'] == 'ok':
                writer.writerow([row['image_path'], row['label'], row['crop_sha256'], row['subject']])
    expected = {f'{s}{g}{n:02d}{c}S.JPG' for s in 'AB' for g in 'FM'
                for n in range(1, 36) for c in CODES}
    report = dict(dataset='KDEF', created_utc=datetime.now(timezone.utc).isoformat(),
                  source='https://kdef.se/home/aboutKDEF',
                  license='https://kdef.se/faq/using-and-publishing-kdef-and-akdef',
                  archive_sha256=archive_hash, archive_entries=len(entries),
                  archive_uncompressed_bytes=sum(e.file_size for e in entries),
                  manifest_sha256=sha256(manifest), selected=len(selected),
                  selected_per_class=dict(Counter(r['label'] for r in records)),
                  sessions=dict(Counter(r['session'] for r in records)),
                  subjects=len({r['subject'] for r in records}),
                  missing_expected_files=sorted(expected - {r['filename'].upper() for r in records}),
                  duplicate_pixels=sum(r['duplicate_of'] is not None for r in records),
                  status_counts=dict(Counter(r['status'] for r in records)),
                  detector=dict(backend=detector.backend, scale_factor=1.1, min_neighbors=5,
                                min_size=[36, 36], max_image_side=640, opencv=cv2.__version__),
                  records=records)
    with (output / 'preparation.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(f'[prepared] {report["selected_per_class"]}; {report["status_counts"]}', flush=True)
    print(f'[manifest] {manifest}', flush=True)


if __name__ == '__main__':
    main()
