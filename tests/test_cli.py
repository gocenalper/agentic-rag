import os
import runpy
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

MAIN_PATH = Path(__file__).resolve().parents[1] / "main.py"
TEST_ENV = {
    "LLM_MODEL": "test-chat-model",
    "EMBEDDING_MODEL": "test-embedding-model",
    "OPENAI_API_KEY": "test-key",
    "PYTHON_DOTENV_DISABLED": "1",
}


class CLITests(unittest.TestCase):
    def test_demo_prints_graph_answers_for_the_original_questions(self) -> None:
        questions = [
            "How long are idempotency records stored?",
            "How many times are failed payments retried?",
            "Where is the disaster recovery region?",
            "What is the capital of Japan?",
        ]
        generated_answers = ["First answer.", "Second answer.", "Third answer."]
        answers = [
            *generated_answers,
            "I could not find sufficient information in the knowledge base.",
        ]
        relevant_documents = dict(zip(questions[:3], ("a", "b", "c"), strict=True))
        responses = dict(zip(questions[:3], generated_answers, strict=True))
        grade_calls: list[tuple[str, str]] = []
        answer_calls: list[tuple[str, str]] = []
        output = StringIO()

        def respond(
            _model: ChatOpenAI, messages: list[BaseMessage], **kwargs: object
        ) -> ChatResult:
            system, human = messages
            if "response_format" in kwargs:
                question_line, document = str(human.content).split("\n\nDocument:\n", 1)
                question = question_line.removeprefix("Question: ")
                grade_calls.append((question, document))
                message = AIMessage(
                    content="",
                    additional_kwargs={
                        "parsed": {
                            "relevant": relevant_documents.get(question) == document,
                            "reason": "Test fixture",
                        }
                    },
                )
            else:
                question = str(human.content)
                answer_calls.append((question, str(system.content)))
                message = AIMessage(content=responses[question])
            return ChatResult(generations=[ChatGeneration(message=message)])

        with TemporaryDirectory() as directory, chdir(directory):
            data = Path("data")
            data.mkdir()
            for name in ("a", "b", "c"):
                (data / f"{name}.txt").write_text(name, encoding="utf-8")

            with (
                patch.dict(os.environ, TEST_ENV, clear=True),
                patch(
                    "httpx.Client.send",
                    side_effect=AssertionError("Unexpected network call"),
                ),
                patch.object(
                    OpenAIEmbeddings,
                    "embed_documents",
                    return_value=[[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]],
                ) as embed_documents,
                patch.object(
                    OpenAIEmbeddings, "embed_query", return_value=[1.0, 0.0]
                ) as embed_query,
                patch.object(
                    ChatOpenAI,
                    "_generate",
                    autospec=True,
                    side_effect=respond,
                ),
                redirect_stdout(output),
            ):
                runpy.run_path(str(MAIN_PATH), run_name="__main__")

        embed_documents.assert_called_once_with(["a", "b", "c"])
        self.assertEqual([call.args[0] for call in embed_query.call_args_list], questions)
        self.assertEqual(
            grade_calls, [(question, doc) for question in questions for doc in ("a", "b", "c")]
        )
        self.assertEqual([question for question, _ in answer_calls], questions[:3])
        for question, context in answer_calls:
            document = relevant_documents[question]
            self.assertIn(f"Source: {document}.txt\n{document}", context)
            self.assertEqual(context.count("Source: "), 1)
        self.assertEqual(
            output.getvalue(),
            "".join(
                f"\nQuestion: {question}\nAnswer: {answer}\n"
                for question, answer in zip(questions, answers, strict=True)
            ),
        )

    def test_import_requires_no_environment_or_network(self) -> None:
        output = StringIO()

        with (
            patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}, clear=True),
            patch("httpx.Client.send", side_effect=AssertionError("Unexpected network call")),
            redirect_stdout(output),
        ):
            runpy.run_path(str(MAIN_PATH))

        self.assertEqual(output.getvalue(), "")
