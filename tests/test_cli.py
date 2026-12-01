import os
import runpy
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage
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
        answers = ["First answer.", "Second answer.", "Third answer.", "I don't know."]
        output = StringIO()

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
                    side_effect=[
                        ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])
                        for answer in answers
                    ],
                ) as generate,
                redirect_stdout(output),
            ):
                runpy.run_path(str(MAIN_PATH), run_name="__main__")

        embed_documents.assert_called_once_with(["a", "b", "c"])
        self.assertEqual([call.args[0] for call in embed_query.call_args_list], questions)
        self.assertEqual(generate.call_count, len(questions))
        for call, question in zip(generate.call_args_list, questions, strict=True):
            system, human = call.args[1]
            self.assertIn("Source: a.txt\na", system.content)
            self.assertIn("Source: b.txt\nb", system.content)
            self.assertIn("Source: c.txt\nc", system.content)
            self.assertEqual(human.content, question)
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
