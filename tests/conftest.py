import os
import tempfile

os.environ.setdefault("MEMORA_DB", os.path.join(tempfile.mkdtemp(), "import.db"))

import pytest

from memora.memory import Memora

D, T0 = 86400.0, 1735689600.0


@pytest.fixture
def mem():
    return Memora()


@pytest.fixture
def story(mem):
    """Sam moves Boston -> Austin, sister Maya moves Dallas -> Denver, Sam changes jobs."""
    for d, t in [(0, "Hi! My name is Sam."), (1, "I live in Boston."), (3, "Can you recommend a podcast?"),
                 (10, "My sister Maya lives in Dallas."), (20, "I just moved to Austin and love it."),
                 (25, "I work at Initech."), (40, "Maya just moved to Denver."), (60, "I have a dog named Biscuit."),
                 (70, "I no longer work at Initech."), (80, "I started a new job at Globex.")]:
        mem.add("s", t, ts=T0 + d * D)
    return mem
