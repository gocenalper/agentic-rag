from langchain_core.prompts import ChatPromptTemplate


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
    You are an enterprise knowledge assistant.

Answer the question using only the provided context.
If the context does not contain sufficient information,
say that you do not know.

Include the source document in your answer.

Context:
{context}
    """,
        ),
        ("human", "{question}"),
    ]
)
