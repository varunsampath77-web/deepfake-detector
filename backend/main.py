from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
from backend.inference import predict
 
app = FastAPI(title="Deepfake Detector API")
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict this to your real frontend domain before going public
    allow_methods=["*"],
    allow_headers=["*"],
)
 
 
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    result = predict(image)
    return result
 
 
@app.get("/")
def health_check():
    return {"status": "running"}
 