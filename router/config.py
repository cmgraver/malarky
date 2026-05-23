from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    default_backend: str = "ollama"
    log_level: str = "INFO"

    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_default_model: str = "llama3"

    anthropic_api_key: str = ""
    anthropic_default_model: str = "claude-sonnet-4-20250514"

    # STT integration
    stt_service_url: str = "http://stt:8001"

    # TTS integration
    tts_service_url: str = "http://tts:8080"
    default_tts_voice: str = "af_heart"
    tts_speed: float = 1.0
    voice_system_prompt: str = (
        "Respond conversationally. Use no markdown, no bullet points, and no code blocks. "
        "Keep your answer to a few sentences unless the question genuinely requires more. "
        "Write as you would speak aloud."
    )


settings = Settings()
