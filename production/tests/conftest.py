"""Shared fixtures for the production tests.

One ProductionService is loaded per pytest session (the artifact is
~330 MB); the FastAPI app reuses that same instance. Run from
workspace/medtrust-v3:
  venv/bin/python -m pytest production/tests/ -x -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from production.service import ProductionService  # noqa: E402


@pytest.fixture(scope="session")
def service():
    return ProductionService()


@pytest.fixture(scope="session")
def app(service):
    from production.app import create_app
    return create_app(service=service)


@pytest.fixture(scope="session")
def client(app):
    from fastapi.testclient import TestClient
    return TestClient(app)
