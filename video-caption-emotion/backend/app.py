# backend/app.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import sys

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Add root folder to sys.path to import inference module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from inference import VideoToCaptionEmotion
except ImportError:
    pass

app = FastAPI(title="Video Captioning API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
predictor = None

@app.on_event("startup")
def load_models():
    global predictor
    try:
        from inference import VideoToCaptionEmotion
        predictor = VideoToCaptionEmotion()
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Model load failed (maybe not trained yet?): {e}")

@app.get("/")
def read_root():
    return {"status": "online", "message": "Video Captioning API is running. Use POST /predict to analyze videos."}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
async def predict_video(file: UploadFile = File(...)):
    global predictor
    print(f"📥 Received prediction request for: {file.filename}")
    
    if predictor is None:
        try:
            print("🔄 Attempting to load models dynamically...")
            from inference import VideoToCaptionEmotion
            predictor = VideoToCaptionEmotion()
        except Exception as e:
            print(f"❌ Model load failed: {e}")
            return {"error": f"Model still training or configuration error. ({e})"}
        
    temp_file = f"incoming_{file.filename}"
    with open(temp_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        from fastapi.responses import FileResponse
        print(f"🧠 Running inference on {temp_file}...")
        caption, emotion, out_video_path = predictor.predict(temp_file)
        print(f"✅ Prediction complete: {caption} | {emotion}")
        
        return FileResponse(
            path=out_video_path,
            media_type="video/mp4",
            headers={
                "Access-Control-Expose-Headers": "X-Caption, X-Emotion",
                "X-Caption": caption,
                "X-Emotion": emotion
            }
        )
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return {"error": str(e)}
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
