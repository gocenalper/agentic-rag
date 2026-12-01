import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = {"a": [1.0, 0.0], "b": [0.6, 0.8], "c": [0.0, 1.0]}
        return [vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class RAGTests(unittest.TestCase):
    def test_environment_settings_configure_openai_models(self) -> None:
        from rag.config import load_settings
        from rag.models import build_chat_model, build_embeddings

        test_env = {
            "LLM_MODEL": "test-chat-model",
            "EMBEDDING_MODEL": "test-embedding-model",
            "OPENAI_API_KEY": "test-key",
            "PYTHON_DOTENV_DISABLED": "1",
        }
        with (
            patch.dict(os.environ, test_env, clear=True),
            patch("httpx.Client.send", side_effect=AssertionError("Unexpected network call")),
        ):
            settings = load_settings()
            model = build_chat_model(settings)
            embeddings = build_embeddings(settings)

        self.assertEqual(model.model_name, test_env["LLM_MODEL"])
        self.assertEqual(model.reasoning_effort, "none")
        self.assertEqual(model.request_timeout, 30)
        self.assertEqual(model.max_retries, 2)
        self.assertEqual(embeddings.model, test_env["EMBEDDING_MODEL"])

    def test_load_and_split_preserve_order_source_and_start_index(self) -> None:
        from rag.ingestion import load_documents, split_documents

        with TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "z.txt").write_text("second", encoding="utf-8")
            (data / "ignored.csv").write_text("ignored", encoding="utf-8")
            (data / "a.txt").write_text("ç" * 220, encoding="utf-8")
            documents = load_documents(data)

        chunks = split_documents(documents)

        self.assertEqual(
            [doc.metadata for doc in documents],
            [{"source": "a.txt"}, {"source": "z.txt"}],
        )
        self.assertEqual(
            [chunk.page_content for chunk in chunks], ["ç" * 200, "ç" * 60, "second"]
        )
        self.assertEqual(
            [chunk.metadata for chunk in chunks],
            [
                {"source": "a.txt", "start_index": 0},
                {"source": "a.txt", "start_index": 160},
                {"source": "z.txt", "start_index": 0},
            ],
        )

    def test_vector_store_and_retrievers_accept_injected_embeddings(self) -> None:
        from rag.retrieval import build_retriever, search_with_scores
        from rag.vector_store import build_vector_store

        documents = [Document(page_content=text) for text in ("a", "b", "c")]
        store = build_vector_store(documents, FixedEmbeddings())
        scored = search_with_scores(store, "question", k=2)
        retrieved = build_retriever(store).invoke("question")

        self.assertEqual([doc.page_content for doc, _ in scored], ["a", "b"])
        self.assertAlmostEqual(scored[0][1], 1.0)
        self.assertAlmostEqual(scored[1][1], 0.6)
        self.assertEqual([doc.page_content for doc in retrieved], ["a", "b", "c"])

    def test_answer_chain_preserves_prompt_and_uses_injected_model(self) -> None:
        from rag.chains import build_answer_chain

        model = FakeListChatModel(responses=["72 hours. Source: payments.txt"])
        chain = build_answer_chain(model)
        inputs = {"context": "Records are stored for 72 hours.", "question": "How long?"}
        prompt, = chain.get_prompts()
        self.assertIsInstance(prompt, ChatPromptTemplate)
        system, human = prompt.format_messages(**inputs)

        self.assertIn("using only the provided context", system.content)
        self.assertIn("say that you do not know", system.content)
        self.assertIn("Include the source document", system.content)
        self.assertIn(inputs["context"], system.content)
        self.assertEqual(human.content, inputs["question"])
        self.assertEqual(chain.invoke(inputs).content, "72 hours. Source: payments.txt")

    def test_blank_or_unchanged_rewrite_skips_second_search(self) -> None:
        from graph import build_graph
        from rag.retrieval import build_retriever
        from rag.schemas import DocumentGrade
        from rag.vector_store import build_vector_store

        question = "Missing policy?"
        embeddings = FixedEmbeddings()
        store = build_vector_store([Document(page_content="a")], embeddings)
        retriever = build_retriever(store)
        grader = RunnableLambda(lambda _: DocumentGrade(relevant=False, reason="Unrelated"))
        generator = RunnableLambda(lambda _: self.fail("Unexpected answer generation"))

        for rewrite in ("  ", "  MISSING POLICY?  "):
            with self.subTest(rewrite=rewrite):
                rewriter = RunnableLambda(lambda _: rewrite)
                graph = build_graph(retriever, generator, grader, rewriter)
                with patch.object(embeddings, "embed_query", wraps=embeddings.embed_query) as search:
                    result = graph.invoke({"question": question})

                search.assert_called_once_with(question)
                self.assertEqual(result["documents"], [])
                self.assertEqual(
                    result["answer"],
                    "I could not find sufficient information in the knowledge base.",
                )
