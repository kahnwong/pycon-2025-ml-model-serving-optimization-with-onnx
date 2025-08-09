from typing import List

import numpy as np
import onnxruntime as rt
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="fastapi_scikitlearn")

#######################
# init scikit-learn model
#######################

MODEL_PATH_ONNX = "data/model/model.onnx"
sess = rt.InferenceSession(MODEL_PATH_ONNX, providers=["CPUExecutionProvider"])

input_name = "X"
label_name = "output_label"


#######################
# data models
#######################
class RequestItem(BaseModel):
    input: List[List[float]]


class ResponseItem(BaseModel):
    prediction: List[int]


#######################
# routes
#######################
@app.post("/prediction", response_model=ResponseItem)
async def main(request: RequestItem) -> ResponseItem:
    data = np.array(request.input)
    pred_onnx = sess.run([label_name], {input_name: data.astype(np.float32)})[0]
    return ResponseItem(prediction=pred_onnx)
