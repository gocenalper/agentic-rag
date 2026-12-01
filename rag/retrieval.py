from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever


def build_retriever(vector_store: VectorStore, *, k: int = 3) -> VectorStoreRetriever:
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})


def search_with_scores(
    vector_store: VectorStore, question: str, *, k: int
) -> list[tuple[Document, float]]:
    return vector_store.similarity_search_with_score(query=question, k=k)
