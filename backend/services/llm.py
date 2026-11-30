"""Gemini 호출 (댓글 답장, RAG 답변 공용)"""
import os
import time

from google import genai
from google.genai import errors, types

_client = None

REPLY_SYSTEM = (
    "당신은 브랜드 계정의 친절한 댓글 담당자입니다. "
    "댓글 작성자에게 한국어로 1~3문장, 공손하고 간결하게 답하세요. "
    "모르는 내용은 지어내지 말고 확인 후 안내하겠다고 말하세요."
)


def _get_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def client() -> genai.Client:
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY가 설정되지 않았습니다 (.env 확인)")
        _client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=60_000),  # 60초
        )
    return _client


RETRY_CODES = (429, 500, 502, 503, 504)  # 일시적 오류(과부하·속도제한)는 재시도


def generate(prompt: str, system: str | None = None, retries: int = 2) -> str:
    config = types.GenerateContentConfig(system_instruction=system) if system else None
    model_name = _get_model()
    for attempt in range(retries):
        try:
            resp = client().models.generate_content(
                model=model_name, contents=prompt, config=config
            )
            return (resp.text or "").strip()
        except errors.APIError as e:
            if e.code in RETRY_CODES and attempt < retries - 1:
                time.sleep(min(2 ** attempt, 2))
                continue
            raise
    return ""


def generate_reply(author: str, content: str) -> str:
    return generate(
        f"작성자: {author}\n댓글: {content}\n\n위 댓글에 대한 답글을 작성하세요.",
        REPLY_SYSTEM,
    )
