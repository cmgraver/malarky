from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = "INFO"
    default_tts_voice: str = "af_heart"
    tts_speed: float = 1.0
    tts_model_dir: str = "/models/kokoro"
    # Model filenames — match the GitHub release tag model-files-v1.0.
    # Quantized alternatives: kokoro-v1.0.fp16.onnx (169 MB), kokoro-v1.0.int8.onnx (88 MB).
    # Override with TTS_ONNX_FILENAME / TTS_VOICES_FILENAME in .env if needed.
    tts_onnx_filename: str = "kokoro-v1.0.onnx"
    tts_voices_filename: str = "voices-v1.0.bin"


settings = Settings()
