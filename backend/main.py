
import io
import numpy as np
import soundfile as sf

from functools import lru_cache
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from kokoro import KPipeline

app = FastAPI(title="Kokoro AI Voice Generator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

VOICES = {
    "h": [
        "hf_alpha",
        "hf_beta",
        "hm_omega",
        "hm_psi"
    ],
    "a": [
        "af_heart",
        "af_bella",
        "am_michael",
        "am_fenrir"
    ]
}

@lru_cache(maxsize=2)
def get_pipeline(language):
    return KPipeline(lang_code=language)


class VoiceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    language: str = "h"
    voice: str = "hf_alpha"
    speed: float = Field(default=1.0, ge=0.7, le=1.3)


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "Kokoro AI Voice API"
    }


@app.get("/voices")
def get_voices():
    return VOICES


@app.post("/generate")
def generate_voice(request: VoiceRequest):

    if request.language not in VOICES:
        raise HTTPException(400, "Invalid language")

    if request.voice not in VOICES[request.language]:
        raise HTTPException(400, "Invalid voice")

    try:
        pipeline = get_pipeline(request.language)

        audio_chunks = []

        for _, _, audio in pipeline(
            request.text,
            voice=request.voice,
            speed=request.speed
        ):
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()

            audio_chunks.append(np.asarray(audio).reshape(-1))

        if not audio_chunks:
            raise ValueError("No audio generated")

        audio_data = np.concatenate(audio_chunks)

        output = io.BytesIO()

        sf.write(
            output,
            audio_data,
            24000,
            format="WAV"
        )

        return Response(
            content=output.getvalue(),
            media_type="audio/wav",
            headers={
                "Content-Disposition":
                'attachment; filename="kokoro-voice.wav"'
            }
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Voice generation failed. Check server logs."
        )
