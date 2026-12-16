import socket
import sys
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from hallucination_cure import Cure, JsonFactSource, LanguageManager


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    # Subprocess CLI tests must inspect this checkout, even with an adjacent
    # editable installation in the test interpreter. Do not alter that install.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (
        str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH")))))
    def forbidden(*args, **kwargs):
        raise AssertionError("Network calls are forbidden in tests")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr("hallucination_cure.llm.openai_compat.urlopen", forbidden)


@pytest.fixture(scope="session")
def languages():
    return LanguageManager()


@pytest.fixture(scope="session")
def source(languages):
    return JsonFactSource(ROOT / "knowledge/base", languages=languages)


@pytest.fixture
def cure(source, languages):
    return Cure([source], languages=languages)
