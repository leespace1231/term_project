"""Gemini 호출 (댓글 답장, RAG 답변 공용)"""
import logging
import os
import time

from google import genai
from google.genai import errors, types

logger = logging.getLogger(__name__)

_client = None

REPLY_SYSTEM = (
    "당신은 브랜드 계정의 친절한 댓글 담당자입니다. "
    "댓글 작성자에게 한국어로 1~3문장, 공손하고 간결하게 답하세요. "
    "모르는 내용은 지어내지 말고 확인 후 안내하겠다고 말하세요."
)

# 429(할당량 초과)는 재시도해도 금방 풀리지 않으므로 제외하고 일시적 서버 오류만 재시도
TRANSIENT_CODES = (500, 502, 503)


def _get_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def _get_timeout_ms() -> int:
    raw = os.getenv("GEMINI_TIMEOUT_MS", "60000")
    try:
        return max(5_000, int(raw))
    except ValueError:
        return 60_000


def client() -> genai.Client:
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY가 설정되지 않았습니다 (.env 확인)")
        _client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=_get_timeout_ms()),
        )
    return _client


def generate(prompt: str, system: str | None = None, retries: int = 1) -> str:
    config = types.GenerateContentConfig(system_instruction=system) if system else None
    model_name = _get_model()
    max_attempts = max(1, retries)

    for attempt in range(max_attempts):
        try:
            resp = client().models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            text = (resp.text or "").strip()
            if not text:
                logger.warning("Gemini 빈 응답 반환 (model=%s)", model_name)
            return text
        except errors.APIError as e:
            can_retry = (
                getattr(e, "code", None) in TRANSIENT_CODES
                and attempt < max_attempts - 1
            )
            if can_retry:
                wait_sec = min(2 ** attempt, 2)
                logger.warning(
                    "Gemini 일시 오류(%s), %s초 후 재시도 (%d/%d)",
                    getattr(e, "code", None),
                    wait_sec,
                    attempt + 1,
                    max_attempts,
                )
                time.sleep(wait_sec)
                continue
            logger.error(
                "Gemini APIError (model=%s, code=%s): %s",
                model_name,
                getattr(e, "code", None),
                e,
            )
            raise


def generate_reply(author: str, content: str) -> str:
    return generate(
        f"작성자: {author}\n댓글: {content}\n\n위 댓글에 대한 답글을 작성하세요.",
        REPLY_SYSTEM,
    )
