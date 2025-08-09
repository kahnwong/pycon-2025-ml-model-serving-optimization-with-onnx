import numpy as np
import onnxruntime as rt

MODEL_PATH_ONNX = "data/model/model.onnx"


data = np.array(
    [
        [5.7, 3.0, 4.2, 1.2],
        [6.3, 3.3, 4.7, 1.6],
        [6.7, 3.1, 5.6, 2.4],
        [5.9, 3.0, 5.1, 1.8],
        [6.7, 3.1, 4.7, 1.5],
        [6.6, 3.0, 4.4, 1.4],
    ]
)
sess = rt.InferenceSession(MODEL_PATH_ONNX, providers=["CPUExecutionProvider"])

input_name = "X"
label_name = "output_label"
pred_onnx = sess.run([label_name], {input_name: data.astype(np.float32)})[0]
