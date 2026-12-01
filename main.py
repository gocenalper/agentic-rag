import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

prompt = ChatPromptTemplate.from_messages([("system",
    """
    You are an enterprise knowledge assistant.

Answer the question using only the provided context.
If the context does not contain sufficient information,
say that you do not know.

Include the source document in your answer.

Context:
{context}
    """),
    ("human",)])

llm = ChatOpenAI(
    model=os.environ["LLM_MODEL"],
    reasoning_effort="none",
    timeout=30,
    max_retries=2
)

embeddings = OpenAIEmbeddings(
    model=os.environ["EMBEDDING_MODEL"]
)

def load_documents(directory: str) -> list[Document]:
    return [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name},
        )
        for path in sorted(Path(directory).glob('*.txt'))
    ]

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    add_start_index=True
)

documents = load_documents("data")

chunks = text_splitter.split_documents(documents)

vector_store = InMemoryVectorStore(embedding=embeddings)
ids = vector_store.add_documents(documents=chunks)

question = "How long are idempotency records stored?"

results = vector_store.similarity_search_with_score(
    query=question,
    k=3,
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3},
)

documents = retriever.invoke(question)

questions = [
    "How long are idempotency records stored?",
    "How many times are failed payments retried?",
    "Where is the disaster recovery region?",
    "What is the capital of Japan?",
]

for question in questions:
    print(f"\nQuestion: {question}")

    results = vector_store.similarity_search_with_score(
        question, k=2
    )

    for doc, score in results:
        print(f"[{score:.4f}] {doc.metadata['source']}")
        print(doc.page_content)

