import joblib
import numpy as np
import onnxruntime as rt

from src.logger import init_logger

log = init_logger(__name__)

MODEL_PATH = "data/model/model.joblib"
MODEL_PATH_ONNX = "data/model/model.onnx"

# ----- scikit-learn prediction -----
# read model
log.info(f"scikit-learn: Loading model from {MODEL_PATH}")
clr = joblib.load(MODEL_PATH)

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

log.info("scikit-learn: Run prediction")
pred_scikit_learn = clr.predict(data)
log.info(f"Scikit-learn: Prediction: {pred_scikit_learn}")


# ----- onnx prediction -----
log.info(f"ONNX: Loading model from {MODEL_PATH_ONNX}")
sess = rt.InferenceSession(MODEL_PATH_ONNX, providers=["CPUExecutionProvider"])

# get model input/label name
input_name = "X"
label_name = "output_label"

log.info("ONNX: Run prediction")
pred_onnx = sess.run([label_name], {input_name: data.astype(np.float32)})[0]
log.info(f"ONNX: Prediction: {pred_onnx}")

# ----- assert that prediction results are the same -----
log.info("Asserting prediction results")
assert pred_scikit_learn.tolist() == pred_onnx.tolist()
log.info("Prediction results from scikit-learn & ONNX are the same")
