import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.evaluate_face_models import LABELS, load_samples, metrics


class FaceEvaluationTests(unittest.TestCase):
    def test_perfect_scores(self):
        result = metrics(list(LABELS), list(LABELS))
        for name in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1'):
            self.assertEqual(result[name], 1)

    def test_all_neutral_macro_includes_unpredicted_classes(self):
        result = metrics(list(LABELS), ['neutral'] * 4)
        self.assertEqual(result['accuracy'], .25)
        self.assertEqual(result['macro_precision'], .0625)
        self.assertEqual(result['macro_recall'], .25)
        self.assertAlmostEqual(result['macro_f1'], .1)
        self.assertEqual(result['confusion_matrix'][3][0], 1)

    def test_empty_mismatch_and_unknown_label_fail(self):
        for truth, pred in (([], []), (['neutral'], []), (['surprise'], ['neutral'])):
            with self.assertRaises(ValueError):
                metrics(truth, pred)

    def test_manifest_validation_and_no_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest = base / 'manifest.csv'
            with manifest.open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['image_path', 'label'])
                for index, label in enumerate(LABELS):
                    (base / f'{index}.png').write_bytes(bytes([index]))
                    writer.writerow([f'{index}.png', label])
            before = manifest.read_bytes()
            samples = load_samples(manifest=manifest)
            self.assertEqual(len(samples), 4)
            self.assertEqual(before, manifest.read_bytes())
            with patch('scripts.evaluate_face_models.sha256', return_value='same'):
                with self.assertRaisesRegex(ValueError, 'Duplicate'):
                    load_samples(manifest=manifest)

    def test_local_session_verifies_image_hash(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / 'face.png').write_bytes(b'original')
            (base / 'summary.json').write_text(json.dumps(dict(status='complete', samples=[
                dict(crop_file='face.png', expected_label='neutral', crop_sha256='wrong')
            ])))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                load_samples(local_session=base)

    def test_prepared_manifest_verifies_crop_hash(self):
        base = Path(tempfile.mkdtemp(prefix='face-manifest-test-'))
        (base / 'face.png').write_bytes(b'original')
        manifest = base / 'manifest.csv'
        manifest.write_text('image_path,label,expected_sha\nface.png,neutral,wrong\n')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            load_samples(manifest=manifest)
