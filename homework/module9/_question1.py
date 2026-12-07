import onnxruntime as ort

session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])  # load model on CPU

for i in session.get_inputs():
    print("INPUT: ", i.name, i.shape, i.type)   # name, shape, dtype

for o in session.get_outputs():
    print("OUTPUT:", o.name, o.shape, o.type)