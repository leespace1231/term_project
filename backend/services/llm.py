"""Gemini 호출 (댓글 답장, RAG 답변 공용)"""
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from google import genai
from google.genai import errors, types

logger = logging.getLogger("llm")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
OVERALL_TIMEOUT = float(os.getenv("GEMINI_TIMEOUT", "45"))  # 한 번의 답변 생성에 허용하는 최대 시간(초)
REQUEST_TIMEOUT = float(os.getenv("GEMINI_REQUEST_TIMEOUT", "20"))  # API 호출 1회당 최대 시간(초)
RETRY_CODES = (429, 500, 502, 503, 504)  # 일시적 오류(과부하·속도제한)는 재시도
_client = None
_pool = ThreadPoolExecutor(max_workers=8)

REPLY_SYSTEM = (
    "당신은 브랜드 계정의 친절한 댓글 담당자입니다. "
    "댓글 작성자에게 한국어로 1~3문장, 공손하고 간결하게 답하세요. "
    "모르는 내용은 지어내지 말고 확인 후 안내하겠다고 말하세요."
)


def client() -> genai.Client:
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY가 설정되지 않았습니다 (.env 확인)")
        _client = genai.Client(
            api_key=key,
            # 호출 1회가 무한정 멈추지 않도록 요청 단위 타임아웃 (단위: 밀리초)
            http_options=types.HttpOptions(timeout=int(REQUEST_TIMEOUT * 1000)),
        )
    return _client


def _generate_with_retry(prompt: str, config, retries: int, trace: dict) -> str:
    """재시도 포함 호출. 진행 상황(시도 횟수, 마지막 에러)을 trace에 기록한다."""
    for attempt in range(retries):
        trace["attempt"] = attempt + 1
        try:
            resp = client().models.generate_content(model=MODEL, contents=prompt, config=config)
            text = (resp.text or "").strip()
            if not text:
                raise ValueError("Gemini가 빈 응답을 반환했습니다 (안전 필터 또는 모델 오류일 수 있음)")
            return text
        except errors.APIError as e:
            trace["last"] = f"{e.code}: {e.message}"
            logger.warning("Gemini APIError (model=%s, attempt=%d): %s", MODEL, attempt + 1, trace["last"])
            if e.code in RETRY_CODES and attempt < retries - 1:
                time.sleep(2 ** attempt)  # 1초, 2초 간격으로 재시도
                continue
            raise
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001  (네트워크 타임아웃 등)
            trace["last"] = f"{type(e).__name__}: {e}"
            logger.warning("Gemini 호출 예외 (model=%s, attempt=%d): %s", MODEL, attempt + 1, trace["last"])
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    return ""


def generate(prompt: str, system: str | None = None, retries: int = 3) -> str:
    """Gemini 호출. SDK 내부 재시도까지 겹쳐 오래 멈추는 일이 없도록 전체 시간 제한을 둔다."""
    config = types.GenerateContentConfig(system_instruction=system) if system else None
    trace: dict = {}
    future = _pool.submit(_generate_with_retry, prompt, config, retries, trace)
    try:
        return future.result(timeout=OVERALL_TIMEOUT)
    except FutureTimeout:
        last = trace.get("last", "없음 - 응답 자체가 없음")
        logger.error("Gemini 타임아웃 (model=%s, attempt=%s, last=%s)", MODEL, trace.get("attempt", 0), last)
        raise TimeoutError(
            f"Gemini 응답이 {OVERALL_TIMEOUT:.0f}초 안에 오지 않았습니다 "
            f"(모델: {MODEL}, 시도: {trace.get('attempt', 0)}회, 마지막 에러: {last})"
        ) from None


def generate_reply(author: str, content: str) -> str:
    return generate(f"작성자: {author}\n댓글: {content}\n\n위 댓글에 대한 답글을 작성하세요.", REPLY_SYSTEM)
