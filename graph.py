from typing import Literal

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from rag.schemas import DocumentGrade
from rag.state import RAGState


def build_graph(
    retriever: BaseRetriever,
    generation_chain: Runnable[dict[str, str], str],
    grader_chain: Runnable[dict[str, str], DocumentGrade],
    rewriter_chain: Runnable[dict[str, str], str],
) -> CompiledStateGraph[RAGState, None, RAGState, RAGState]:
    def retrieve(state: RAGState) -> dict[str, str | list[Document]]:
        search_query = state.get("search_query") or state["question"]
        return {
            "search_query": search_query,
            "documents": retriever.invoke(search_query),
        }

    def generate(state: RAGState) -> dict[str, str]:
        context = "\n\n".join(
            f"Source: {doc.metadata['source']}\n"
            f"{doc.page_content}"
            for doc in state["documents"]
        )

        answer = generation_chain.invoke({
            "question": state["question"],
            "context": context,
        })

        return {"answer": answer}

    def grade_documents(state: RAGState) -> dict[str, list[Document]]:
        relevant_documents = []

        for document in state["documents"]:
            grade = grader_chain.invoke({
                "question": state["question"],
                "document": document.page_content,
            })

            if grade.relevant:
                relevant_documents.append(document)

        return {"documents": relevant_documents}

    def route_after_grading(
        state: RAGState
    ) -> Literal["generate", "rewrite_query", "fallback"]:
        if state["documents"]:
            return "generate"
        if state.get("retry_count", 0) == 0:
            return "rewrite_query"

        return "fallback"

    def rewrite_query(state: RAGState) -> Command[Literal["retrieve", "fallback"]]:
        previous_query = state["search_query"]
        rewritten_query = rewriter_chain.invoke({
            "question": state["question"],
            "search_query": previous_query,
        }).strip()

        if not rewritten_query or rewritten_query.casefold() == previous_query.strip().casefold():
            return Command(goto="fallback")

        return Command(
            update={"search_query": rewritten_query, "retry_count": 1},
            goto="retrieve",
        )

    def fallback(state: RAGState) -> dict[str, str]:
        return {
            "answer": (
                "I could not find sufficient information "
                "in the knowledge base."
            )
        }

    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate", generate)
    builder.add_node("fallback", fallback)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
    )

    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)

    return builder.compile()
