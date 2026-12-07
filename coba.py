import onnx

model = onnx.load("model/yolov8.onnx")

for prop in model.metadata_props:
    print(prop.key, prop.value)