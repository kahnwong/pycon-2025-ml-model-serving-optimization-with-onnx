from typing import List

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="fastapi_scikitlearn")

#######################
# init scikit-learn model
#######################
MODEL_PATH = "data/model/model.joblib"

clr = joblib.load(MODEL_PATH)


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
    return ResponseItem(prediction=clr.predict(data))
