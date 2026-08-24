import base64
import traceback
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.pipeline import AgriPulsePipeline

app = FastAPI(title="AgriPulse Multimodal Diagnostic Suite API")

# Enable CORS for React UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = AgriPulsePipeline()


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "engine": "AgriPulse Multimodal Vision + Tabular MLP",
        "device": str(pipeline.device)
    }


@app.post("/api/diagnose")
async def perform_diagnosis(
    file: UploadFile = File(...),
    temperature: float = Form(28.5),
    humidity: float = Form(75.0),
    exposure_days: float = Form(7.0),
    symptom_score: float = Form(6.0)
):
    try:
        image_bytes = await file.read()
        result = pipeline.diagnose(
            image_bytes=image_bytes,
            temperature=temperature,
            humidity=humidity,
            exposure_days=exposure_days,
            symptom_score=symptom_score
        )

        orig_b64 = base64.b64encode(result["original_bytes"]).decode("utf-8")
        gradcam_b64 = base64.b64encode(result["gradcam_bytes"]).decode("utf-8")

        return {
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "chart_data": result["chart_data"],
            "telemetry": result["telemetry"],
            "original_image": f"data:image/jpeg;base64,{orig_b64}",
            "gradcam_image": f"data:image/jpeg;base64,{gradcam_b64}"
        }
    except Exception as e:
        print("[Diagnostic Error]:", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")