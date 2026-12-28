import pytest
from lights import pixels
from lights.outputs import laptop


@pytest.fixture(autouse=True)
def on_a_scar_18(monkeypatch):
    """The tests are the same on every PC."""
    monkeypatch.setattr(laptop, "model", lambda: "ROG Strix SCAR 18 G835LX_G835LX")


@pytest.fixture(autouse=True)
def with_captions():
    """The stories are tested with everything they can write. What they look like without is tested in test_letters.py."""
    pixels.allowed[0] = pixels.LETTERS["all"]
