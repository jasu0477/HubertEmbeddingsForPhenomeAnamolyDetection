import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
import tempfile
import torch
from contextlib import asynccontextmanager

from hubert_scoring import PhonologyScorer

# Global variable to hold the model
scorer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model
    global scorer
    print("Loading HuBERT model...")
    scorer = PhonologyScorer()
    print("HuBERT model loaded.")
    yield
    # Clean up the ML models and release the resources
    scorer = None

app = FastAPI(
    title="HuBERT Pronunciation Scoring API",
    description="API to score pronunciation using HuBERT",
    version="1.0.0",
    lifespan=lifespan
)

@app.post("/api/analyze", summary="Analyze Pronunciation", response_description="Pronunciation severity score")
async def analyze_audio(
    audio: UploadFile = File(..., description="Audio file to analyze (.wav format recommended)"),
    word: str = Form(..., description="Target word to test against"),
):
    """
    Analyzes the pronunciation of a word in an uploaded audio file using the HuBERT model.
    """
    if not word:
        raise HTTPException(status_code=400, detail="Target word is required.")
        
    word = word.strip().upper()

    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_upload:
            content = await audio.read()
            tmp_upload.write(content)
            tmp_upload_name = tmp_upload.name

        # Run HuBERT scoring
        # Note: We rely on the simple default behavior. For an advanced deployment,
        # reference files for each word might already be cached or need to be fit here.
        
        # Here we just predict severity directly. 
        # If references aren't fit beforehand, `predict_severity` might return 0.0.
        score, dist = scorer.predict_severity(tmp_upload_name, word)
        
        # Clean up
        if os.path.exists(tmp_upload_name):
            os.remove(tmp_upload_name)
            
        return JSONResponse(content={
            "word": word,
            "score": round(float(score), 2),
            "distance": round(float(dist), 4),
            "verdict": "INCORRECT" if score > 72.0 else "CORRECT" # 72.0 based on previous config
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
