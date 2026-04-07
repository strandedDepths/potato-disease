# =============================================================================
# main-tf-serving.py — FastAPI SERVER WITH TENSORFLOW SERVING BACKEND
# =============================================================================
# This is an ALTERNATIVE version of main.py for PRODUCTION deployments.
#
# Key difference from main.py:
#   main.py       -> loads the TF model directly into Python (single process)
#   this file     -> delegates inference to a separate TensorFlow Serving
#                   container running at localhost:8501
#
# Architecture:
#   Frontend -> POST /predict -> This FastAPI app -> HTTP -> TF Serving -> Response
#
# Benefits of TF Serving:
#   - Optimized for high-throughput inference (written in C++)
#   - Supports model versioning and hot-swapping
#   - Scales independently from the API layer
#
# To run TF Serving locally (Docker):
#   docker run -t --rm -p 8501:8501 -v /your/path/.../potato-disease:/potato-disease tensorflow/serving --rest_api_port=8501 --model_config_file=/potato-disease/models.config
# =============================================================================

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf
import requests

app = FastAPI()

origins = [
    "http://localhost",
    "http://localhost:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# TensorFlow Serving exposes a standard REST endpoint:
# POST /v1/models/{model_name}:predict
# The model name must match the --model_name flag used when launching TF Serving.
endpoint = "http://localhost:8501/v1/models/potatoes_model:predict"

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]


@app.get("/ping")
async def ping():
    return "Hello, I am alive"

def read_file_as_image(data) -> np.ndarray:
    image = np.array(Image.open(BytesIO(data)))
    return image

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):
    """
    Accept an image, forward it to TF Serving for inference, and return:
      - class:      predicted disease / health label
      - confidence: probability of the predicted class
    """
    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, 0)

    # TF Serving expects a JSON body with an "instances" key.
    # Each element of the list is one image.
    # .tolist() converts the numpy array to a nested Python list (JSON-serializable).

    json_data = {
        "instances": img_batch.tolist()
    }

    # Send the image to TF Serving and get the predictions back
    response = requests.post(endpoint, json=json_data)
    # TF Serving returns {"predictions": [[p0, p1, p2], ...]}, one row per image
    prediction = np.array(response.json()["predictions"][0])

    # Determine the winning class and its confidence
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction)

    return {
        "class": predicted_class,
        "confidence": float(confidence)
    }

if __name__ == "__main__":
    uvicorn.run(app,host='localhost',port=8000)
