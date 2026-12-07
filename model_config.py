import os
from labels import COCO_CLASS_NAMES, CUSTOM_CLASS_NAMES, get_class_names


def resolve_model_path(model_path=None, label_set=None, model_dir="model"):
    """Resolve a model path for the selected label set.

    Priority:
    1. explicit model_path argument
    2. environment variable DETECTION_MODEL_PATH
    3. default model file in model/ directory
    4. if label_set is coco, try common COCO-compatible model names
    """
    selected = (label_set or os.getenv("DETECTION_LABEL_SET", "custom")).strip().lower()

    if model_path:
        return model_path

    env_model = os.getenv("DETECTION_MODEL_PATH")
    if env_model:
        return env_model

    candidates = []
    if selected in {"coco", "cocodataset"}:
        candidates.extend([
            os.path.join(model_dir, "yolov8n.onnx"),
            os.path.join(model_dir, "yolov8s.onnx"),
            os.path.join(model_dir, "yolov8m.onnx"),
            os.path.join(model_dir, "yolov8.onnx"),
        ])
    else:
        candidates.extend([
            os.path.join(model_dir, "yolov8.onnx"),
            os.path.join(model_dir, "yolov.pt"),
        ])

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    return os.path.join(model_dir, "yolov8.onnx")


def get_detection_config(label_set=None, model_path=None, model_dir="model"):
    selected = (label_set or os.getenv("DETECTION_LABEL_SET", "custom")).strip().lower()
    return {
        "label_set": selected,
        "class_names": get_class_names(selected),
        "model_path": resolve_model_path(model_path=model_path, label_set=selected, model_dir=model_dir),
    }
