import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.prepare_vexpression_evaluation import download_one, select_files


def source_item(code):
    return dict(filename=f'V000131_S002_L2_E0{code}_C7.JPG', content_details=dict(
        sha256_hash=hashlib.sha256(str(code).encode()).hexdigest(), size=1,
        download_url=f'https://data.mendeley.com/public-files/{code}'))


class PreparationTests(unittest.TestCase):
    def test_select_exact_four_codes_without_merging(self):
        selected = select_files([source_item(i) for i in range(1, 8)])
        self.assertEqual([row['label'] for row in selected], ['neutral', 'happy', 'sad', 'anger'])
        self.assertTrue(all(row['subject'] == '000131' for row in selected))

    def test_unknown_name_duplicate_and_missing_class_rejected(self):
        rows = [source_item(i) for i in (1, 2, 3, 5)]
        for invalid in (rows + [rows[0]], rows[:3], [dict(rows[0], filename='../escape.jpg')] + rows[1:]):
            with self.assertRaises(ValueError):
                select_files(invalid)
        rows[1]['content_details']['sha256_hash'] = rows[0]['content_details']['sha256_hash']
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            select_files(rows)

    def test_unexpected_download_host_rejected(self):
        rows = [source_item(i) for i in (1, 2, 3, 5)]
        rows[0]['content_details']['download_url'] = 'https://example.org/image.jpg'
        with self.assertRaisesRegex(ValueError, 'host'):
            select_files(rows)

    def test_resume_checks_hash_and_preserves_invalid_existing_file(self):
        root = Path(tempfile.mkdtemp(prefix='vexpression-test-'))
        item = select_files([source_item(i) for i in (1, 2, 3, 5)])[0]
        target = root / item['filename']
        target.write_bytes(b'1')
        with patch('scripts.prepare_vexpression_evaluation.requests.get') as get:
            self.assertEqual(download_one(item, root), 'cached')
            get.assert_not_called()
            target.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'preserved'):
                download_one(item, root)
            self.assertEqual(target.read_bytes(), b'bad')
            get.assert_not_called()

    def test_download_checks_hash_before_acceptance(self):
        root = Path(tempfile.mkdtemp(prefix='vexpression-test-'))
        item = select_files([source_item(i) for i in (1, 2, 3, 5)])[0]
        with patch('scripts.prepare_vexpression_evaluation.requests.get') as get:
            response = get.return_value.__enter__.return_value
            response.iter_content.return_value = [b'1']
            self.assertEqual(download_one(item, root), 'downloaded')
        self.assertEqual((root / item['filename']).read_bytes(), b'1')

    def test_bad_download_never_becomes_final_and_is_preserved(self):
        root = Path(tempfile.mkdtemp(prefix='vexpression-test-'))
        item = select_files([source_item(i) for i in (1, 2, 3, 5)])[0]
        with patch('scripts.prepare_vexpression_evaluation.requests.get') as get, \
                patch('scripts.prepare_vexpression_evaluation.time.sleep'):
            get.return_value.__enter__.return_value.iter_content.return_value = [b'bad']
            with self.assertRaisesRegex(ValueError, 'hash'):
                download_one(item, root)
        self.assertFalse((root / item['filename']).exists())
        self.assertEqual(len(list(root.glob('*.part'))), 3)


if __name__ == '__main__':
    unittest.main()
