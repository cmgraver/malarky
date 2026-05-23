from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = "INFO"
    stt_model_size: str = "small"
    stt_language: str = "en"
    stt_model_dir: str = "/models/whisper"
    # "auto" tries CUDA first, falls back to CPU
    stt_device: str = "auto"
    # "default" picks float16 on CUDA, int8 on CPU
    stt_compute_type: str = "default"


settings = Settings()
