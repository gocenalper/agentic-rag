from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing import Literal

from state import RAGState
from rag.schemas import DocumentGrade


def build_graph(
    retriever: BaseRetriever,
    generation_chain: Runnable[dict[str, str], str],
    grader_chain: Runnable[list[Document], DocumentGrade]
) -> CompiledStateGraph[RAGState, None, RAGState, RAGState]:
    
    def retrieve(state: RAGState) -> dict[str, list[Document]]:
        documents = retriever.invoke(state["question"])

        return {"documents": documents}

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
    
    def grade_documents(state: RAGState) -> dict[str, DocumentGrade]:
        relevant_documents = []

        for document in state["documents"]:
            grade = grader_chain.invoke({
                "question": state["question"],
                "document": document
            })
            
            if grade.relevant:
                relevant_documents.append(document)
            
        return {"documents": relevant_documents}
    
    def route_after_grading(
        state: RAGState
    ) -> Literal["generate", "fallback"]:
        
        if state["documents"]:
            return "generate"
        
        return "fallback"

    def fallback(state: RAGState) -> dict:
        return {
            "answer": (
                "I could not find sufficient information "
                "in the knowledge base."
            )
        }

    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_documents", grade_documents)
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
