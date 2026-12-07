import os
import tempfile
import unittest

from model_config import resolve_model_path, get_detection_config


class ModelConfigTest(unittest.TestCase):
    def test_explicit_model_path_is_used(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "custom.onnx")
            with open(model_path, "w", encoding="utf-8") as fh:
                fh.write("dummy")
            self.assertEqual(resolve_model_path(model_path=model_path, model_dir=tmpdir), model_path)

    def test_coco_prefers_coco_model_candidate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            coco_model = os.path.join(tmpdir, "yolov8n.onnx")
            with open(coco_model, "w", encoding="utf-8") as fh:
                fh.write("dummy")
            self.assertEqual(resolve_model_path(label_set="coco", model_dir=tmpdir), coco_model)

    def test_detection_config_returns_coco_labels(self):
        cfg = get_detection_config(label_set="coco")
        self.assertIn("person", cfg["class_names"])
        self.assertIn("car", cfg["class_names"])


if __name__ == "__main__":
    unittest.main()
