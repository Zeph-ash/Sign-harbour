"""Optional user-initiated Pastebin CLI upload helper (disabled by default)."""

import logging
import os
import requests

import config

logger = logging.getLogger(__name__)

PASTEBIN_POST_URL = "https://pastebin.com/api/api_post.php"
MAX_PASTE_FILE_BYTES = 512 * 1024  # 512 KB text limit


def upload_file_to_pastebin(file_path: str) -> str:
    """
    Read a local text file and upload it to Pastebin when explicitly enabled.

    External transfer is opt-in only and requires both ENABLE_PASTEBIN=True
    and a non-empty PASTEBIN_API_KEY environment variable.
    """
    if not config.ENABLE_PASTEBIN:
        return "Pastebin feature is disabled"

    api_key = (config.PASTEBIN_API_KEY or "").strip()
    if not api_key:
        return "Error: PASTEBIN_API_KEY is not configured"

    if not file_path or not os.path.exists(file_path):
        logger.error("Pastebin upload aborted: file not found")
        return "Error: File not found"

    if not os.path.isfile(file_path):
        logger.error("Pastebin upload aborted: path is not a regular file")
        return "Error: Path must be a regular file"

    try:
        size = os.path.getsize(file_path)
    except OSError as exc:
        logger.error("Failed to inspect file size: %s", exc)
        return "Error: Could not inspect file"

    if size == 0:
        return "Error: File is empty"
    if size > MAX_PASTE_FILE_BYTES:
        return f"Error: File exceeds {MAX_PASTE_FILE_BYTES // 1024} KB limit"

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            code_content = file.read()
    except UnicodeDecodeError:
        return "Error: Only UTF-8 text files can be uploaded"
    except Exception as exc:
        logger.error("Failed to read file for Pastebin upload: %s", exc)
        return "Error: Could not read file"

    payload = {
        "api_dev_key": api_key,
        "api_option": "paste",
        "api_paste_code": code_content,
        "api_paste_private": config.PASTEBIN_PRIVATE,
        "api_paste_name": os.path.basename(file_path),
        "api_paste_expire_date": "1D",
    }

    if config.PASTEBIN_USER_KEY:
        payload["api_user_key"] = config.PASTEBIN_USER_KEY

    try:
        response = requests.post(PASTEBIN_POST_URL, data=payload, timeout=10)
        response.raise_for_status()

        result = response.text
        if "Bad API request" in result:
            logger.error("Pastebin API returned an error response")
            return f"Error: {result}"

        return result

    except requests.exceptions.Timeout:
        logger.error("Pastebin request timed out.")
        return "Error: Request timed out"
    except requests.exceptions.RequestException as exc:
        logger.error("Pastebin request failed: %s", exc)
        return "Error: Upload failed"


def delete_paste(paste_key: str) -> bool:
    """Delete a specific paste from Pastebin (requires PASTEBIN_API_KEY and PASTEBIN_USER_KEY)."""
    if not config.ENABLE_PASTEBIN:
        logger.error("Pastebin feature is disabled.")
        return False

    api_key = (config.PASTEBIN_API_KEY or "").strip()
    if not api_key or not config.PASTEBIN_USER_KEY:
        logger.error("PASTEBIN_API_KEY and PASTEBIN_USER_KEY are required to delete pastes.")
        return False

    payload = {
        "api_dev_key": api_key,
        "api_user_key": config.PASTEBIN_USER_KEY,
        "api_paste_key": paste_key,
        "api_option": "delete",
    }

    try:
        response = requests.post(PASTEBIN_POST_URL, data=payload, timeout=10)
        response.raise_for_status()

        if "Paste Removed" in response.text:
            return True

        logger.error("Failed to delete paste")
        return False

    except requests.exceptions.RequestException as exc:
        logger.error("Pastebin delete request failed: %s", exc)
        return False
