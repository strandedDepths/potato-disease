# =============================================================================
# main.py — GOOGLE CLOUD FUNCTION (Serverless Deployment)
# =============================================================================
# This file is a Google Cloud Function :  a serverless handler that runs
# in the cloud without needing to manage a server.
#
# Deployment context:
#   - The model (.h5) is stored in a Google Cloud Storage (GCS) bucket
#   - On first invocation, it downloads the model to /tmp (ephemeral storage)
#   - On subsequent calls within the same instance, the model is reused (cached)
#
# How it differs from main.py (local) and main-tf-serving.py:
#   local          -> model loaded from local disk, FastAPI server
#   tf-serving     -> model served by TF Serving container, FastAPI proxies it
#   this file      -> model downloaded from GCS, runs as a serverless function
# =============================================================================
from google.cloud import storage
import tensorflow as tf
from PIL import Image
import numpy as np

model = None
interpreter = None
input_index = None
output_index = None

class_names = ["Early Blight", "Late Blight", "Healthy"]

BUCKET_NAME = "yourgcpname-tf-models" # Here you need to put the name of your GCP bucket


def download_blob(bucket_name, source_blob_name, destination_file_name):
    """Downloads a blob from the bucket."""
    storage_client = storage.Client()
    bucket = storage_client.get_bucket(bucket_name)
    blob = bucket.blob(source_blob_name)

    blob.download_to_filename(destination_file_name)

    print(f"Blob {source_blob_name} downloaded to {destination_file_name}.")


def predict(request):
    """
    HTTP Cloud Function handler — triggered by a POST request from a client.

    Expected request format: multipart/form-data with a "file" field containing
    a potato leaf image.

    Returns a dict: {"class": str, "confidence": float}
    """
    global model
    if model is None:
        # Download and load the model only on the first call (cold start).
        # On warm invocations, the model is already in memory : skip the download.
        download_blob(
            BUCKET_NAME,
            "models/potatoes.h5",
            "/tmp/potatoes.h5",
        )
        model = tf.keras.models.load_model("/tmp/potatoes.h5")

    image = request.files["file"]
    # Open, convert to RGB (in case of RGBA/grayscale), and resize to 256×256
    # The model was trained on 256×256 RGB images : inputs must match.
    image = np.array(
        Image.open(image).convert("RGB").resize((256, 256)) # image resizing
    )

    image = image/255 # normalize the image in 0 to 1 range

    img_array = tf.expand_dims(image, 0)
    predictions = model.predict(img_array)

    print("Predictions:",predictions)

    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)

    return {"class": predicted_class, "confidence": confidence}

