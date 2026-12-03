import importlib
import os

import pytest


@pytest.fixture(scope="module")
def m(request):
    """The module under test: your exNN.py, or solNN.py when SOLUTIONS=1."""
    day = request.module.__name__.split("_")[-1]  # test_04 -> "04"
    return importlib.import_module(("sol" if os.getenv("SOLUTIONS") else "ex") + day)
