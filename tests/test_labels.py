import unittest

from labels import COCO_CLASS_NAMES, CUSTOM_CLASS_NAMES, get_class_names


class LabelsTest(unittest.TestCase):
    def test_default_returns_custom_labels(self):
        self.assertEqual(get_class_names("custom"), CUSTOM_CLASS_NAMES)

    def test_coco_returns_80_labels(self):
        labels = get_class_names("coco")
        self.assertEqual(len(labels), 80)
        self.assertIn("person", labels)
        self.assertIn("car", labels)


if __name__ == "__main__":
    unittest.main()
