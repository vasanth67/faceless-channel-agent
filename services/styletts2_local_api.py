"""Local, AWS-free replacement for ElevenLabs-Clone/StyleTTS2/api.py.

Setup (once):
    git clone https://github.com/BernieTv/ElevenLabs-Clone.git
    cd ElevenLabs-Clone/StyleTTS2
    python3.10 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt fastapi uvicorn soundfile
    brew install espeak-ng              # phonemizer backend
    # free pretrained model: https://huggingface.co/yl4579/StyleTTS2-LibriTTS
    #   put config.yml + epochs_2nd_00020.pth in Models/LibriTTS/
    mkdir -p voices && cp ~/my_voice.wav voices/my_voice.wav   # 10-30 s of YOUR clean voice
    cp /path/to/faceless-agent/services/styletts2_local_api.py .

Run:
    MODEL_PATH=Models/LibriTTS/epochs_2nd_00020.pth API_KEY=change-me \
        uvicorn styletts2_local_api:app --host 127.0.0.1 --port 8000

POST /generate {"text": "...", "target_voice": "my_voice"}  ->  audio/wav bytes
"""

import io
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from libri_inference import StyleTTS2Inference  # from the ElevenLabs-Clone StyleTTS2 folder

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("styletts2")

API_KEY = os.getenv("API_KEY", "")
VOICES_DIR = Path(os.getenv("VOICES_DIR", "voices"))
SAMPLE_RATE = 24000
synth: StyleTTS2Inference | None = None
_styles: dict = {}


@asynccontextmanager
async def lifespan(_app):
    global synth
    synth = StyleTTS2Inference(
        config_path=os.getenv("CONFIG_PATH", "Models/LibriTTS/config.yml"),
        model_path=os.getenv("MODEL_PATH", "Models/LibriTTS/epochs_2nd_00020.pth"),
    )
    log.info("StyleTTS2 loaded; voices: %s", [p.stem for p in VOICES_DIR.glob("*.wav")])
    yield


app = FastAPI(title="StyleTTS2 local", lifespan=lifespan)


def auth(authorization: str = Header("")):
    if API_KEY and authorization.removeprefix("Bearer ").strip() != API_KEY:
        raise HTTPException(401, "bad API key")


def chunks(text: str, size: int = 200) -> list[str]:
    """Split on sentence ends, keeping each chunk under `size` characters."""
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        if cur and len(cur) + len(sent) + 1 > size:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
        while len(cur) > size:  # very long sentence: cut at a space
            cut = cur.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            out.append(cur[:cut])
            cur = cur[cut:].strip()
    if cur:
        out.append(cur)
    return out


class Req(BaseModel):
    text: str
    target_voice: str


@app.post("/generate", dependencies=[Depends(auth)])
def generate(req: Req):
    ref = VOICES_DIR / f"{req.target_voice}.wav"
    if not ref.exists():
        raise HTTPException(400, f"unknown voice; put {ref} in place")
    if req.target_voice not in _styles:
        _styles[req.target_voice] = synth.compute_style(str(ref))
    style = _styles[req.target_voice]

    pieces = []
    for i, part in enumerate(chunks(req.text)):
        log.info("chunk %d: %s", i, part[:60])
        pieces.append(synth.inference(text=part, ref_s=style))
        pieces.append(np.zeros(int(SAMPLE_RATE * 0.25)))  # short pause between sentences
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(pieces), SAMPLE_RATE, format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav")


@app.get("/health")
def health():
    return {"ok": synth is not None, "voices": [p.stem for p in VOICES_DIR.glob("*.wav")]}
