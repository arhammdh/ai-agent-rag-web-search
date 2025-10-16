from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    openai_api_key: str = Field(default="")
    tavily_api_key: str = Field(default="")

    # Embeddings and LLM models
    openai_embedding_model: str = Field(default="text-embedding-3-small")
    openai_chat_model: str = Field(default="gpt-4o-mini")

    # Paths
    knowledge_base_dir: str = Field(default="knowledge_base")
    processed_md_dir: str = Field(default="data/processed")
    faiss_index_dir: str = Field(default="indexes/faiss")
    urls_list_file: str = Field(default="knowledge_base/urls.txt")

    # Ingestion
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=150)
    k: int = Field(default=4)

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
