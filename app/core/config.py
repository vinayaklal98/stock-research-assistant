from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DATABASE_URL: str = "sqlite:///data/stocks.db"
    CHROMA_DIR: str = "data/chroma"
    EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"
    TEXT2SQL_MODEL: str = "Qwen/Qwen3-0.6B"
    ANSWER_MODEL: str = "Qwen/Qwen3-0.6B"
    CHROMA_COLLECTION: str = "macro_reports"


    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()