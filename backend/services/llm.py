"""Gemini 호출 (댓글 답장, RAG 답변 공용)

- 모델 목록(MODELS)을 순서대로 시도한다. 503/504/429/타임아웃 등이면 다음 모델로 넘어간다.
- 환경변수 GEMINI_MODELS="모델1,모델2,모델3" 로 목록을 바꿀 수 있다. (GEMINI_MODEL 하나만 써도 된다)
- 모든 시도가 실패하면 모델별 에러를 한 줄로 모아서 예외로 올린다.
"""
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from google import genai
from google.genai import errors, types

logger = logging.getLogger("llm")

DEFAULT_MODELS = ["gemini-3.5-flash-lite", "gemini-3.7-flash", "gemini-2.5-flash-lite"]


def _parse_models() -> list[str]:
    raw = os.getenv("GEMINI_MODELS") or os.getenv("GEMINI_MODEL") or ""
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or DEFAULT_MODELS


MODELS = _parse_models()
MODEL = MODELS[0]  # 다른 모듈에서 llm.MODEL 을 참조해도 깨지지 않도록 유지

OVERALL_TIMEOUT = float(os.getenv("GEMINI_TIMEOUT", "90"))  # 답변 1건에 허용하는 전체 시간(초)
REQUEST_TIMEOUT = float(os.getenv("GEMINI_REQUEST_TIMEOUT", "25"))  # API 호출 1회당 최대 시간(초)
ROUNDS = int(os.getenv("GEMINI_ROUNDS", "2"))  # 모델 목록을 몇 바퀴 돌아볼지
FALLBACK_CODES = (404, 429, 500, 502, 503, 504)  # 이 코드면 다음 모델로 넘어감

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


def _short(msg: str, n: int = 140) -> str:
    msg = " ".join(str(msg).split())
    return msg if len(msg) <= n else msg[:n] + "..."


def _generate_with_fallback(prompt: str, config, trace: dict) -> str:
    deadline = time.monotonic() + OVERALL_TIMEOUT
    errors_log: list[str] = trace.setdefault("errors", [])

    for rnd in range(ROUNDS):
        for model in MODELS:
            if time.monotonic() > deadline:
                raise TimeoutError(f"전체 제한 시간 {OVERALL_TIMEOUT:.0f}초 초과 | " + " | ".join(errors_log))
            trace["model"] = model
            try:
                resp = client().models.generate_content(model=model, contents=prompt, config=config)
                text = (resp.text or "").strip()
                if not text:
                    errors_log.append(f"{model}: 빈 응답")
                    logger.warning("Gemini 빈 응답 (model=%s)", model)
                    continue
                if errors_log:
                    logger.info("Gemini 폴백 성공 (model=%s)", model)
                return text
            except errors.APIError as e:
                errors_log.append(f"{model}: {e.code} {_short(e.message)}")
                logger.warning("Gemini APIError (model=%s, round=%d): %s %s", model, rnd + 1, e.code, _short(e.message))
                if e.code in FALLBACK_CODES:
                    continue  # 다음 모델로
                raise  # 400/401/403 등은 모델을 바꿔도 소용없으므로 바로 중단
            except Exception as e:  # noqa: BLE001  (네트워크 타임아웃 등)
                errors_log.append(f"{model}: {type(e).__name__} {_short(e)}")
                logger.warning("Gemini 호출 예외 (model=%s, round=%d): %s: %s", model, rnd + 1, type(e).__name__, _short(e))
                continue
        if rnd < ROUNDS - 1:
            time.sleep(2)  # 한 바퀴 돌고 잠깐 쉬었다가 다시 시도

    raise RuntimeError("모든 모델 호출 실패 | " + " | ".join(errors_log))


def generate(prompt: str, system: str | None = None, retries: int = 3) -> str:
    """Gemini 호출. (retries 인자는 기존 호출부 호환용이며, 재시도는 ROUNDS/모델 폴백으로 처리한다)"""
    config = types.GenerateContentConfig(system_instruction=system) if system else None
    trace: dict = {}
    future = _pool.submit(_generate_with_fallback, prompt, config, trace)
    try:
        # 워커가 스스로 시간 제한을 지키지만, 혹시 멈추는 경우를 대비한 안전장치
        return future.result(timeout=OVERALL_TIMEOUT + REQUEST_TIMEOUT + 5)
    except FutureTimeout:
        raise TimeoutError(
            f"Gemini 응답이 제한 시간 안에 오지 않았습니다 "
            f"(마지막 모델: {trace.get('model', '-')}, 기록: {' | '.join(trace.get('errors', [])) or '없음'})"
        ) from None


def generate_reply(author: str, content: str) -> str:
    return generate(f"작성자: {author}\n댓글: {content}\n\n위 댓글에 대한 답글을 작성하세요.", REPLY_SYSTEM)
