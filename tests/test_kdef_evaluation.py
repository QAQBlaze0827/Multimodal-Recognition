"""Offline KDEF selection/extraction tests; no camera or production database."""
import tempfile
import unittest
from pathlib import Path
import zipfile

from scripts.prepare_kdef_evaluation import extract_preserving, select_original
from scripts.compare_face_benchmarks import conditional_scores, legacy_tensor, summarize
import numpy as np


class PreparationTests(unittest.TestCase):
    def test_sessions_labels_and_frontal_only(self):
        for session in 'AB':
            for code, label in [('NE', 'neutral'), ('HA', 'happy'), ('SA', 'sad'), ('AN', 'anger')]:
                row = select_original(f'KDEF_and_AKDEF/KDEF/{session}F01/{session}F01{code}S.JPG')
                self.assertEqual((row['label'], row['subject'], row['session']), (label, 'F01', session))
        for name in ['KDEF_and_AKDEF/AKDEF/FANS.JPG', 'KDEF_and_AKDEF/KDEFmap/AF01/AF01ANS.JPG',
                     'KDEF_and_AKDEF/KDEF/AF01/AF01ANFL.JPG', 'KDEF_and_AKDEF/KDEF/AF01/AF01SUS.JPG']:
            self.assertIsNone(select_original(name))
        with self.assertRaises(ValueError):
            select_original('KDEF_and_AKDEF/KDEF/BF01/AF01ANS.JPG')

    def test_repeat_extraction_and_no_overwrite(self):
        root = Path(tempfile.mkdtemp(prefix='kdef-test-'))
        archive, output = root / 'test.zip', root / 'raw'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('safe/file.txt', 'original')
        extract_preserving(archive, output)
        extract_preserving(archive, output)
        self.assertEqual((output / 'safe/file.txt').read_text(), 'original')
        with zipfile.ZipFile(root / 'different.zip', 'w') as z:
            z.writestr('safe/file.txt', 'changed')
        with self.assertRaises(ValueError):
            extract_preserving(root / 'different.zip', output)
        self.assertEqual((output / 'safe/file.txt').read_text(), 'original')

    def test_zip_traversal_and_case_collision_rejected_before_extract(self):
        root = Path(tempfile.mkdtemp(prefix='kdef-test-'))
        for index, names in enumerate([['safe.txt', '../escape'], ['C:/escape'], ['x\\y'], ['A.JPG', 'a.jpg']]):
            archive, output = root / f'{index}.zip', root / f'{index}-output'
            with zipfile.ZipFile(archive, 'w') as z:
                for name in names:
                    info = zipfile.ZipInfo()
                    info.filename = name  # Preserve hostile separators on Windows too.
                    z.writestr(info, 'content')
            with self.assertRaises(ValueError):
                extract_preserving(archive, output)
            self.assertFalse(output.exists())


class EvaluationTests(unittest.TestCase):
    def test_full_denominator_keeps_abstentions(self):
        result = summarize(['neutral','happy','sad','anger'], ['neutral', None, 'sad', None])
        self.assertEqual(result['count'], 4)
        self.assertEqual(result['abstentions'], 2)
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['macro_f1'], .5)
        self.assertEqual(result['per_class']['happy']['incorrect'], 1)
        self.assertEqual(result['per_class']['happy']['no_face'], 1)

    def test_metrics_match_sklearn_with_missing_predictions(self):
        from sklearn.metrics import precision_recall_fscore_support, accuracy_score
        from scripts.evaluate_face_models import LABELS
        rng = np.random.default_rng(42)
        truth = rng.choice(LABELS, 200).tolist()
        pred = rng.choice([*LABELS, 'no_face'], 200).tolist()
        result = summarize(truth, [None if v == 'no_face' else v for v in pred])
        p, r, f, _ = precision_recall_fscore_support(truth, pred, labels=list(LABELS), average='macro', zero_division=0)
        np.testing.assert_allclose([result['macro_precision'],result['macro_recall'],result['macro_f1']], [p,r,f])
        self.assertEqual(result['accuracy'], accuracy_score(truth,pred))

    def test_softmax_output_is_only_conditionally_normalized(self):
        probabilities = [.1,.4,.1,.2,.05,.1,.05]
        result = conditional_scores(probabilities)
        self.assertEqual(result['label'], 'happy')
        self.assertAlmostEqual(result['confidence'], .5)
        self.assertAlmostEqual(result['discarded_mass'], .2)
        np.testing.assert_allclose(list(result['scores'].values()), [.125,.5,.125,.25])

    def test_reject_logits_nonfinite_and_missing_mass(self):
        for values in [[1,2,3,4,5,6,7], [.1]*7, [float('nan')]*7,
                       [0,0,0,0,1,0,0], [-.1,.2,.3,.2,.2,.1,.1]]:
            with self.assertRaises(ValueError):
                conditional_scores(values)

    def test_preprocessing_matches_live_adapter_exactly(self):
        import cv2
        from src.video.model import VideoEmotionModel
        from src.video.ferplus import fer_tensor
        crop = np.random.default_rng(8).integers(0,256,(80,63,3),dtype=np.uint8)
        captured = []
        class Session:
            def run(self, _, feeds):
                captured.append(feeds['input'])
                return [np.array([[.4,.1,.1,.1,.1,.1,.1]], np.float32)]
        model = VideoEmotionModel.__new__(VideoEmotionModel)
        model.cv2, model.input_size, model.session, model.input_name = cv2, 48, Session(), 'input'
        model.predict(crop)
        np.testing.assert_array_equal(captured[0], legacy_tensor(crop))
        for value in [0,255]:
            image = np.full((80,80,3),value,dtype=np.uint8)
            self.assertEqual(legacy_tensor(image).shape,(1,1,48,48))
            self.assertEqual(fer_tensor(image).shape,(1,1,64,64))
            self.assertTrue(np.all(legacy_tensor(image)==value/255))
            self.assertTrue(np.all(fer_tensor(image)==value))

    def test_ferplus_mapping_and_no_second_softmax(self):
        from src.video.ferplus import fer_scores
        for index, label in [(0,'neutral'),(1,'happy'),(3,'sad'),(4,'anger')]:
            logits = np.zeros(8)
            logits[index] = 5
            result = fer_scores(logits)
            self.assertEqual(result['four_label'],label)
            self.assertEqual(result['full_label'],label)
            self.assertAlmostEqual(sum(result['four_scores'].values()),1.)
        result = fer_scores([0,0,8,1,0,0,0,0])
        self.assertEqual(result['full_label'],'surprise')
        self.assertEqual(result['four_label'],'sad')


if __name__ == '__main__':
    unittest.main()
