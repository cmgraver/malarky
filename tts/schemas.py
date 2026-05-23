from typing import Literal, Optional

from pydantic import BaseModel


class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = None
    speed: Optional[float] = None
    output_format: Literal["wav"] = "wav"  # mp3 not yet supported


class VoiceInfo(BaseModel):
    id: str
    name: str
    language: str
