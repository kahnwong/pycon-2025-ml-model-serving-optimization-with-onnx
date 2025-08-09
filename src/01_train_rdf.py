import os

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.logger import init_logger

log = init_logger(__name__)


os.makedirs("data/model", exist_ok=True)
MODEL_PATH = "data/model/model.joblib"


# read data
log.info("Loading iris data")
iris = load_iris()
X, y = iris.data, iris.target
X = X.astype(np.float32)

# split
log.info("Splitting train/test")
X_train, X_test, y_train, y_test = train_test_split(X, y)

# train
log.info("Training model")
clr = RandomForestClassifier()
clr.fit(X_train, y_train)

# save model
log.info("Saving model")
joblib.dump(clr, MODEL_PATH)
log.info("Successfully saved model")

# prediction
log.info("Run prediction")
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

pred = clr.predict(data)
log.info(f"Prediction: {pred}")
