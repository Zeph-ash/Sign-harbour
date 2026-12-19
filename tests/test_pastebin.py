from unittest.mock import MagicMock, patch
import pytest

import config
from utils.pastebin import upload_file_to_pastebin


@pytest.fixture
def temp_file(tmp_path):
    """Create a temporary UTF-8 file for Pastebin upload validation tests."""
    file_path = tmp_path / "test_script.py"
    file_path.write_text("print('Hello Pastebin API!')", encoding="utf-8")
    return str(file_path)


def test_pastebin_disabled_by_default():
    assert config.ENABLE_PASTEBIN is False
    assert config.PASTEBIN_API_KEY == ""


def test_upload_disabled(monkeypatch, temp_file):
    """Test behavior when ENABLE_PASTEBIN is False."""
    monkeypatch.setattr(config, "ENABLE_PASTEBIN", False)
    result = upload_file_to_pastebin(temp_file)
    assert result == "Pastebin feature is disabled"


def test_missing_api_key(monkeypatch, temp_file):
    """Test behavior when enabled but no PASTEBIN_API_KEY is configured."""
    monkeypatch.setattr(config, "ENABLE_PASTEBIN", True)
    monkeypatch.setattr(config, "PASTEBIN_API_KEY", "")
    result = upload_file_to_pastebin(temp_file)
    assert result == "Error: PASTEBIN_API_KEY is not configured"


def test_invalid_file_path(monkeypatch):
    """Test behavior when the file path does not exist."""
    monkeypatch.setattr(config, "ENABLE_PASTEBIN", True)
    monkeypatch.setattr(config, "PASTEBIN_API_KEY", "dummy-test-key")
    result = upload_file_to_pastebin("nonexistent_file_123.txt")
    assert result == "Error: File not found"


def test_directory_and_oversized_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ENABLE_PASTEBIN", True)
    monkeypatch.setattr(config, "PASTEBIN_API_KEY", "dummy-test-key")
    assert upload_file_to_pastebin(str(tmp_path)) == "Error: Path must be a regular file"

    big_file = tmp_path / "big.txt"
    big_file.write_text("x" * (600 * 1024), encoding="utf-8")
    assert "exceeds" in upload_file_to_pastebin(str(big_file))


@patch("utils.pastebin.requests.post")
def test_successful_upload(mock_post, monkeypatch, temp_file):
    """Test a valid, mocked Pastebin upload when explicitly enabled."""
    monkeypatch.setattr(config, "ENABLE_PASTEBIN", True)
    monkeypatch.setattr(config, "PASTEBIN_API_KEY", "dummy-test-key")

    mock_response = MagicMock()
    mock_response.text = "https://pastebin.com/xyz123"
    mock_response.raise_for_status.return_value = None
    mock_post.return_value = mock_response

    result = upload_file_to_pastebin(temp_file)

    assert result == "https://pastebin.com/xyz123"
    mock_post.assert_called_once()
