import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
import tempfile
import torch
import librosa
import soundfile as sf
from contextlib import asynccontextmanager

from hubert_scoring import PhonologyScorer
from clean_audio import enhance_audio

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
    clean: bool = Form(True, description="Whether to apply noise reduction and cleaning before scoring"),
):
    """
    Analyzes the pronunciation of a word in an uploaded audio file using the HuBERT model.
    Optionally cleans the audio before scoring.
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

        tmp_clean_name = None

        if clean:
            # Load and clean the audio
            y, sr = librosa.load(tmp_upload_name, sr=16000, mono=True)
            y_clean = enhance_audio(y, 16000)
            
            # Save the cleaned audio to a new temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_clean:
                tmp_clean_name = tmp_clean.name
            
            sf.write(tmp_clean_name, y_clean, 16000)
            analysis_path = tmp_clean_name
        else:
            analysis_path = tmp_upload_name

        # Run HuBERT scoring
        score, dist = scorer.predict_severity(analysis_path, word)
        
        # Clean up
        if os.path.exists(tmp_upload_name):
            os.remove(tmp_upload_name)
        if tmp_clean_name and os.path.exists(tmp_clean_name):
            os.remove(tmp_clean_name)
            
        return JSONResponse(content={
            "word": word,
            "cleaned": clean,
            "score": round(float(score), 2),
            "distance": round(float(dist), 4),
            "verdict": "INCORRECT" if score > 72.0 else "CORRECT" # 72.0 based on previous config
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
