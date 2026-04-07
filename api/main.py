# =============================================================================
# main.py — FastAPI LOCAL INFERENCE SERVER
# =============================================================================
# This is the backend API that runs on your local machine (or a server).
# It loads the trained TensorFlow model and exposes a /predict endpoint
# that the React web frontend (home.js) and React Native mobile app call.
#
# Flow: Frontend -> POST /predict (image) -> This server -> TF model -> Response
# if not working while running : npm run start -> run this before : export NODE_OPTIONS=--openssl-legacy-provider
#  then : npm run start
# =============================================================================



from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf

app = FastAPI()

# CORS (Cross-Origin Resource Sharing) controls which frontends can call this API.
# Without this, browsers would block requests from the React app (different port).

origins = [
    "http://localhost",
    "http://localhost:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins, # Only these URLs can call the API
    allow_credentials=True, 
    allow_methods=["*"], # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"], # Allow all headers
)

# Load the trained Keras model from disk once at startup.
# "saved_models/1" is the versioned SavedModel directory created during training.
# Loading at startup (not per request) avoids the overhead of reloading on every call.

MODEL = tf.keras.models.load_model("saved_models/1")
# /!\ The 3 output classes must match the order used during training
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]


@app.get("/ping")
async def ping():
    return "Hello, I am alive"

def read_file_as_image(data) -> np.ndarray:
    """
    Decode raw bytes from an uploaded file into a NumPy array.
    PIL opens the image from memory (no temp files), then converts to numpy.
    """
    image = np.array(Image.open(BytesIO(data)))
    return image

@app.post("/predict")
async def predict(
    file: UploadFile = File(...) # Expects a multipart/form-data file upload [can be tested via Postman]
):
    """
    Accept an image upload, run it through the CNN model, and return:
      - class:      the predicted disease label (or "Healthy")
      - confidence: the model's confidence score (0.0 - 1.0)
    """
    # Read the uploaded file bytes and convert to a numpy array
    image = read_file_as_image(await file.read())
    # Add a batch dimension: model expects shape (batch_size, H, W, C)
    # np.expand_dims turns (256,256,3) -> (1, 256,256,3)
    img_batch = np.expand_dims(image, 0)

    # Run inference — returns a (1, 3) array of softmax probabilities
    predictions = MODEL.predict(img_batch)

    # Pick the class with the highest probability
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = np.max(predictions[0])
    return {
        'class': predicted_class,
        'confidence': float(confidence) # Convert numpy float to Python float for JSON
    }

if __name__ == "__main__":
    uvicorn.run(app,host='localhost',port=8000)
