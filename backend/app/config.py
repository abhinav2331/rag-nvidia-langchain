from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    nvidia_api_key: str        
    embed_model: str = "nvidia/nv-embedqa-e5-v5",
    vector_store: str = "faiss",
    faiss_root: str = "./data/faiss"
    chat_model: str = "nvidia/nemotron-3-nano-30b-a3b"


settings = Settings()