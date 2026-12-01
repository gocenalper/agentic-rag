from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import Settings


def build_chat_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        reasoning_effort="none",
        timeout=30,
        max_retries=2,
    )


def build_embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model)
