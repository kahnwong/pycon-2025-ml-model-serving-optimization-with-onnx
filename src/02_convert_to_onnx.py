import joblib
import numpy as np
import onnxruntime as rt
from skl2onnx import to_onnx
from sklearn.datasets import load_iris

from src.logger import init_logger

log = init_logger(__name__)

MODEL_PATH = "data/model/model.joblib"
MODEL_PATH_ONNX = "data/model/model.onnx"

# ----- onnx conversion -----
# read model
log.info(f"Loading model from {MODEL_PATH}")
clr = joblib.load(MODEL_PATH)

# prep X, to be used for inferring input type
log.info("Setting datatype for X")
iris = load_iris()
X, _ = iris.data, iris.target
X = X.astype(np.float32)

# serialize
log.info("Converting to ONNX")
onx = to_onnx(model=clr, X=X[:1])
with open(MODEL_PATH_ONNX, "wb") as f:
    f.write(onx.SerializeToString())
log.info("Successfully converted model to ONNX")

# ----- prediction -----
log.info("Run prediction")
sess = rt.InferenceSession(MODEL_PATH_ONNX, providers=["CPUExecutionProvider"])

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
log.info(f"Input data: {data}")

# get model input/label name
input_name = sess.get_inputs()[0].name
label_name = sess.get_outputs()[0].name
log.info(f"ONNX Input name: {input_name}")
log.info(f"ONNX Output name: {label_name}")

pred_onnx = sess.run([label_name], {input_name: data.astype(np.float32)})[0]
log.info(f"Prediction: {pred_onnx}")
