from langchain_core.output_parsers import StrOutputParser

from graph import build_graph
from rag.chains import build_answer_chain, build_grader_chain, build_rewriter_chain
from rag.config import load_settings
from rag.ingestion import load_documents, split_documents
from rag.models import build_chat_model, build_embeddings
from rag.retrieval import build_retriever
from rag.vector_store import build_vector_store


def main() -> None:
    settings = load_settings()
    chat_model = build_chat_model(settings)
    embeddings = build_embeddings(settings)
    chunks = split_documents(load_documents("data"))
    vector_store = build_vector_store(chunks, embeddings)

    retriever = build_retriever(vector_store)
    generation_chain = build_answer_chain(chat_model) | StrOutputParser()
    grader_chain = build_grader_chain(chat_model)
    rewriter_chain = build_rewriter_chain(chat_model)
    graph = build_graph(retriever, generation_chain, grader_chain, rewriter_chain)

    questions = (
        "How long are idempotency records stored?",
        "How many times are failed payments retried?",
        "Where is the disaster recovery region?",
        "What is the capital of Japan?",
    )

    for question in questions:
        print(f"\nQuestion: {question}")
        result = graph.invoke({"question": question})
        print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    main()
