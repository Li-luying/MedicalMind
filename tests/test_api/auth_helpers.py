"""Dummy credentials used only by isolated API tests."""

TEST_PASSWORD = "test-passphrase"


def login_payload(username: str) -> dict[str, str]:
    return {"username": username, "password": TEST_PASSWORD}
