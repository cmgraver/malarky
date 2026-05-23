from pydantic import BaseModel


class TranscriptionResponse(BaseModel):
    text: str
    language: str
    duration_seconds: float


class ModelInfo(BaseModel):
    name: str
    size_mb: int
    description: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_size: str
    device: str
    compute_type: str
