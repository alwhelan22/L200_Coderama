"""PII redaction pipeline for logs and long-term memory persistence.

Uses Google Cloud DLP (Sensitive Data Protection) when enabled in GCP, paired
with a deterministic local regex scrubber so sensitive values (emails, phone
numbers, API keys, IPv4 addresses) are always redacted before hitting logs or
persistent memory stores.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)")
_API_KEY_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{16,}|gh[opsu]_[A-Za-z0-9]{16,})\b"
)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)

_SENSITIVE_KEY_MARKERS = ("api_key", "secret", "token", "password", "credential")


class PiiRedactor:
    """Scrubs PII and credentials from text and structured payloads.

    Supports Google Cloud DLP (``google-cloud-dlp``) in production and a fast,
    zero-dependency local regex scrubber for local development and CI tests.
    """

    def __init__(
        self,
        *,
        gcp_project_id: str | None = None,
        enable_cloud_dlp: bool = False,
    ) -> None:
        self.gcp_project_id = gcp_project_id
        self.enable_cloud_dlp = enable_cloud_dlp
        self._dlp_client: Any = None

    def _get_dlp_client(self) -> Any:
        if not (self.enable_cloud_dlp and self.gcp_project_id):
            return None
        if self._dlp_client is None:
            try:
                from google.cloud import dlp_v2  # type: ignore[import-untyped]

                self._dlp_client = dlp_v2.DlpServiceClient()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Cloud DLP unavailable (%s); using deterministic local PII scrubber.",
                    type(exc).__name__,
                )
                self.enable_cloud_dlp = False
                return None
        return self._dlp_client

    def _redact_with_cloud_dlp(self, text: str) -> str:
        client = self._get_dlp_client()
        if client is None or not text:
            return text
        try:
            parent = f"projects/{self.gcp_project_id}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "PERSON_NAME"},
                    {"name": "IP_ADDRESS"},
                    {"name": "CREDIT_CARD_NUMBER"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "inspect_config": inspect_config,
                    "deidentify_config": deidentify_config,
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Cloud DLP deidentify_content failed (%s); falling back to local scrubber.",
                type(exc).__name__,
            )
            return text

    def redact_text(self, text: str) -> str:
        """Redacts emails, phones, IPv4 addresses, and credentials from ``text``."""
        if not text:
            return text
        scrubbed = self._redact_with_cloud_dlp(text)
        scrubbed = _API_KEY_RE.sub("[REDACTED_SECRET]", scrubbed)
        scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
        scrubbed = _PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
        scrubbed = _IPV4_RE.sub("[REDACTED_IP]", scrubbed)
        return scrubbed

    def redact_payload(self, payload: Any) -> Any:
        """Recursively redacts PII and secret-like keys from nested JSON-like data."""
        if isinstance(payload, str):
            return self.redact_text(payload)
        if isinstance(payload, list):
            return [self.redact_payload(item) for item in payload]
        if isinstance(payload, tuple):
            return [self.redact_payload(item) for item in payload]
        if isinstance(payload, dict):
            redacted: dict[str, Any] = {}
            for key, value in payload.items():
                key_str = str(key)
                if any(marker in key_str.lower() for marker in _SENSITIVE_KEY_MARKERS):
                    redacted[key_str] = "[REDACTED_SECRET]"
                else:
                    redacted[key_str] = self.redact_payload(value)
            return redacted
        return payload
