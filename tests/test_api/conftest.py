"""Isolate API authentication tests from real deployment credentials."""

import json

import pytest

from mediZJ.api.passwords import hash_password
from tests.test_api.auth_helpers import TEST_PASSWORD


@pytest.fixture(scope="session")
def account_verifier():
    return hash_password(TEST_PASSWORD)


@pytest.fixture(autouse=True)
def test_accounts(monkeypatch, account_verifier):
    names = (
        "Alice",
        "root_user",
        "legacy_user",
        "bob",
        "api_user",
        "normal_user",
        "admin",
        "report-user",
        "other-report-user",
        "knowledge-user",
        "alice-task",
        "bob-task",
        "feedback-owner",
        "feedback-other",
        "signal-owner",
        "triage-user",
        "another-user",
    )
    monkeypatch.setenv(
        "MEDIZJ_PASSWORD_HASHES", json.dumps(dict.fromkeys(names, account_verifier))
    )
    monkeypatch.setenv("MEDIZJ_ADMIN_USERNAME", "admin")
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")
    monkeypatch.setenv("AUTH_SESSION_DAYS", "7")
