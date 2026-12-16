import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aitrack.agent import Agent, RulePlanner  # noqa: E402
from aitrack.agent_tools import build_default_registry  # noqa: E402
from aitrack.guardrails import Guardrails  # noqa: E402
from aitrack.llm import ExtractiveLLM  # noqa: E402
from aitrack.rag import RAGPipeline  # noqa: E402
from aitrack.receipts import new_key  # noqa: E402
from aitrack.retrieval import build_index, default_corpus_dir, load_corpus  # noqa: E402


@pytest.fixture(scope="session")
def chunks():
    return load_corpus(default_corpus_dir())


@pytest.fixture(scope="session")
def index(chunks):
    return build_index("bm25", chunks)


@pytest.fixture(scope="session")
def tfidf(chunks):
    return build_index("tfidf", chunks)


@pytest.fixture()
def pipeline(index):
    return RAGPipeline(index, ExtractiveLLM(), Guardrails())


@pytest.fixture()
def guardrails():
    return Guardrails()


@pytest.fixture()
def agent():
    return Agent(build_default_registry(), RulePlanner(), ExtractiveLLM(), Guardrails(), new_key(), max_steps=5)
