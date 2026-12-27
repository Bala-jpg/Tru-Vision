import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    JWT_SECRET: str = "default_secret_please_change_in_production"

    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.8-flash"

    GOOGLE_APPLICATION_CREDENTIALS: str | None = None
    GOOGLE_TTS_KEY: str | None = None

    # Sign recognition pipeline configuration (TruVision 2.0 Stage A)
    # Modes: "transformer_only" (default), "static_only", "debug", "hybrid"
    SIGN_RECOGNITION_MODE: str = "transformer_only"
    SIGN_MIN_CONFIDENCE: float = 0.80
    SIGN_MIN_MARGIN: float = 0.15
    SIGN_ACTIVE_FRAME_RATIO: float = 0.30
    SIGN_MOTION_ENERGY_THRESHOLD: float = 0.25
    SIGN_MODEL_VERSION: str = "v1-136c-cnn-transformer"
    SIGN_FEATURE_SCHEMA: str = "v1_hand_only_126"

    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
