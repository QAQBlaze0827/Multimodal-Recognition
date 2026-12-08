"""Download the public V_Expression v1 four-class subset and prepare shared crops.

Raw files are hash-verified and reusable. Each preparation creates a new folder;
no original images, failed downloads, model files or application data are deleted.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlparse
import uuid

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE = 'https://data.mendeley.com/datasets/9gr9cn3bbn/1'
API = 'https://data.mendeley.com/public-api/datasets/9gr9cn3bbn'
CODES = {'01': 'neutral', '02': 'happy', '03': 'sad', '05': 'anger'}
PATTERN = re.compile(r'V(\d+)_S002_L2_E(0[1-7])_C7\.JPG', re.I)
ATTRIBUTION = ('V_Expression v1, Hoang-Anh Nguyen The, Ha Nguyen Dang, Chau Ma Thi; '
               'Mendeley Data, doi:10.17632/9gr9cn3bbn.1; CC BY 4.0. '
               'Images resized and face-cropped for this evaluation.')


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def fetch_json(url):
    with requests.get(url, timeout=60) as response:
        response.raise_for_status()
        return response.json()


def select_files(files):
    selected, names, digests = [], set(), set()
    for item in files:
        name = item['filename']
        match = PATTERN.fullmatch(name)
        if not match:
            raise ValueError(f'Unrecognized dataset filename: {name}')
        if match[2] not in CODES:
            continue
        details = item['content_details']
        digest = details['sha256_hash']
        if name in names or digest in digests:
            raise ValueError('Duplicate filenames or bytes in selected source metadata')
        if not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('Invalid source checksum')
        url = details['download_url']
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.netloc != 'data.mendeley.com':
            raise ValueError('Unexpected source download host')
        names.add(name)
        digests.add(digest)
        selected.append(dict(filename=name, subject=match[1], label=CODES[match[2]],
                             sha256=digest, size=details['size'], url=url))
    if {item['label'] for item in selected} != set(CODES.values()):
        raise ValueError('All four target labels are required')
    return sorted(selected, key=lambda item: item['filename'])


def verified(path, item):
    return (path.stat().st_size == item['size'] and
            hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'])


def download_one(item, raw):
    target = raw / item['filename']
    if target.exists():
        if not verified(target, item):
            raise ValueError(f'Existing file differs from source; preserved: {target}')
        return 'cached'
    for attempt in range(3):
        partial = raw / f'{item["filename"]}.{uuid.uuid4().hex}.part'
        try:
            with requests.get(item['url'], timeout=60, stream=True) as response, partial.open('xb') as stream:
                response.raise_for_status()
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
            if not verified(partial, item):
                raise ValueError('Downloaded size/hash differs from source')
            if target.exists():
                raise FileExistsError(f'Concurrent download: {target}; partial preserved')
            partial.rename(target)
            return 'downloaded'
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'data/datasets/vexpression_v1')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_file = root / 'source_metadata.json'
    if source_file.exists():
        source = json.loads(source_file.read_text(encoding='utf-8'))
    else:
        snapshot = fetch_json(f'{API}/snapshot/1')
        if snapshot['licence']['short_name'] != 'CC BY 4.0':
            raise ValueError('License changed; review before downloading')
        folders = fetch_json(f'{API}/folders/1')
        if folders:
            raise ValueError('Unexpected subfolders; review pagination before continuing')
        files = []
        while True:
            page = fetch_json(f'{API}/files?folder_id=root&version=1&$start={len(files)}&$limit=1000')
            files.extend(page)
            if len(page) < 1000:
                break
        source = dict(url=SOURCE, fetched_utc=datetime.now(timezone.utc).isoformat(),
                      snapshot=snapshot, files=files)
        write_json(source_file, source)
    selected = select_files(source['files'])
    print(f'[source] {len(source["files"])} public files; selected {len(selected)}; '
          f'{sum(item["size"] for item in selected) / 1e6:.1f} MB', flush=True)
    print(f'[source] {dict(Counter(item["label"] for item in selected))}', flush=True)
    raw = root / 'raw'
    raw.mkdir(exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download_one, item, raw): item for item in selected}
        for index, future in enumerate(as_completed(futures), 1):
            item = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures.append(dict(filename=item['filename'], error=str(exc)))
                print(f'[download] FAILED {item["filename"]}: {exc}', flush=True)
            if index % 20 == 0 or index == len(selected):
                print(f'[download] {index}/{len(selected)}; failures={len(failures)}', flush=True)
    if failures:
        write_json(root / f'download_failures_{uuid.uuid4().hex}.json', failures)
        raise RuntimeError('Downloads incomplete; no evaluation. Rerun to reuse verified originals.')

    import cv2
    from scripts.evaluate_face_models import read_image, sha256
    from src.video.face_detection import FaceDetector, FaceDetectorConfig

    output = root / ('prepared_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    crops = output / 'crops'
    crops.mkdir(parents=True, exist_ok=False)
    # Fix the detector and input scale before looking at either model's predictions.
    detector = FaceDetector(cv2, FaceDetectorConfig(backend='haar'))
    records, seen_pixels = [], set()
    try:
        for index, item in enumerate(selected, 1):
            record = dict(item)
            frame = read_image(raw / item['filename'])
            record['original_shape'] = list(frame.shape)
            pixel_hash = hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).hexdigest()
            record['pixel_sha256'] = pixel_hash
            if pixel_hash in seen_pixels:
                record['status'] = 'duplicate_pixels'
                records.append(record)
                continue
            seen_pixels.add(pixel_hash)
            scale = min(1., 640 / max(frame.shape[:2]))
            if scale < 1:
                frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                                   interpolation=cv2.INTER_AREA)
            record['detector_shape'] = list(frame.shape)
            face = detector.detect(frame)
            if face is None:
                record['status'] = 'no_face'
            else:
                x, y, w, h = face.bbox
                crop = frame[y:y + h, x:x + w]
                path = crops / (Path(item['filename']).stem + '.png')
                ok, encoded = cv2.imencode('.png', crop)
                if not ok:
                    raise ValueError(f'Cannot encode crop: {path}')
                with path.open('xb') as stream:
                    stream.write(encoded.tobytes())
                record.update(status='ok', bbox=list(face.bbox), detection_score=face.confidence,
                              image_path=path.relative_to(output).as_posix(), crop_sha256=sha256(path))
            records.append(record)
            if index % 25 == 0 or index == len(selected):
                print(f'[crop] {index}/{len(selected)}', flush=True)
    finally:
        detector.close()
    manifest = output / 'manifest.csv'
    with manifest.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_path', 'label', 'expected_sha', 'subject'])
        for row in records:
            if row['status'] == 'ok':
                writer.writerow([row['image_path'], row['label'], row['crop_sha256'], row['subject']])
    report = dict(dataset='V_Expression v1', source=SOURCE, attribution=ATTRIBUTION,
                  license='https://creativecommons.org/licenses/by/4.0/',
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  source_metadata_sha256=sha256(source_file), manifest_sha256=sha256(manifest),
                  public_files=len(source['files']), selected=len(selected),
                  selected_per_class=dict(Counter(item['label'] for item in selected)),
                  status_counts=dict(Counter(row['status'] for row in records)),
                  detector=dict(backend=detector.backend, scale_factor=1.1, min_neighbors=5,
                                min_size=[36, 36], max_image_side=640, opencv=cv2.__version__),
                  records=records)
    write_json(output / 'preparation.json', report)
    print(f'[prepared] {report["status_counts"]}\n[manifest] {manifest}', flush=True)


if __name__ == '__main__':
    main()
