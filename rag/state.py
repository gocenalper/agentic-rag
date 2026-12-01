from typing import TypedDict, NotRequired
from langchain_core.documents import Document

class RAGState(TypedDict):
    question: str
    search_query: NotRequired[str]
    documents: NotRequired[list[Document]]
    retry_count: NotRequired[int]
    answer: NotRequired[str]
    