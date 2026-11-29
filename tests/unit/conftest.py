import pytest


@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Unit simulations deliberately require no embedding or vector store."""
    yield
