"""Shared fixtures: the raw file is read once per session."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concrete_optimizer import cost, data  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return data.load_raw()


@pytest.fixture(scope="session")
def clean(raw):
    return data.clean(raw)


@pytest.fixture(scope="session")
def prices():
    return cost.load_prices()
