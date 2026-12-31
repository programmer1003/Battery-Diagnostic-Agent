"""One run per HTTP request. No prompts, session ids or documents in snapshots."""
import hashlib
import logging
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone

import redis
from fastapi.responses import JSONResponse
from psycopg import Error as PgError
from sqlalchemy.exc import SQLAlchemyError

from .logging_config import emit, safe_fields, AGENTS, RAG_FIELDS

ERRORS = {
    'AUTH_FAILED': 401, 'AUTH_NOT_CONFIGURED': 503, 'RATE_LIMITED': 429,
    'SESSION_NOT_FOUND': 404, 'WORKFLOW_NOT_FOUND': 404, 'CONVERSATION_BUSY': 409,
    'INVALID_REQUEST': 422, 'FILE_TOO_LARGE': 413, 'INVALID_CHEMISTRY': 400,
    'INVALID_CSV': 400, 'CSV_PARSE_FAILED': 400, 'PDF_PARSE_FAILED': 400,
    'REDIS_UNAVAILABLE': 503, 'POSTGRES_UNAVAILABLE': 503, 'DEPENDENCY_UNAVAILABLE': 503,
    'WORKFLOW_BUILD_FAILED': 503, 'LLM_CALL_FAILED': 503, 'RETRIEVAL_FAILED': 503,
    'MODEL_INFERENCE_FAILED': 500, 'GRAPH_EXECUTION_FAILED': 500, 'INTERNAL_ERROR': 500,
    'CLIENT_DISCONNECTED': 499, 'HTTP_ERROR': 400, 'MONITOR_DISABLED': 503,
    'TRACE_NOT_FOUND': 404, 'MONITOR_UNAVAILABLE': 503,
}
MESSAGES = {'CONVERSATION_BUSY': '同一会话正在处理中，请稍后重试。',
            'REDIS_UNAVAILABLE': '会话服务暂时不可用，请稍后重试',
            'POSTGRES_UNAVAILABLE': '存储服务暂时不可用，请稍后重试',
            'LLM_CALL_FAILED': '模型服务暂时不可用，请稍后重试',
            'RETRIEVAL_FAILED': '知识检索失败，请稍后重试',
            'INVALID_REQUEST': '请求参数不符合要求', 'AUTH_FAILED': '缺少或无效的访问凭证'}


def classify(exc, default='INTERNAL_ERROR'):
    # Only inspect types, never include exception text (DSNs, model prompts etc.).
    while exc is not None:
        if isinstance(exc, redis.RedisError):
            return 'REDIS_UNAVAILABLE'
        if isinstance(exc, (SQLAlchemyError, PgError)):
            return 'POSTGRES_UNAVAILABLE'
        if type(exc).__module__.split('.')[0] == 'openai':
            return 'LLM_CALL_FAILED'
        exc = exc.__cause__
    return default


def ref(value):
    return hashlib.sha256(value.encode()).hexdigest()[:20]


@dataclass
class Run:
    endpoint: str
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started: float = field(default_factory=time.perf_counter)
    values: dict = field(default_factory=dict)
    spans: list = field(default_factory=list)
    error_code: str | None = None
    done: bool = False
    closed: bool = False
    retry_pending: bool = False
    retries: int = 0

    def elapsed(self):
        return round((time.perf_counter() - self.started) * 1000, 3)

    def span(self, agent, entry, failed=False):
        if self.closed or agent not in AGENTS:
            return
        plan = entry.get('plan') or {}
        attrs = safe_fields({
            'start_ms': entry.get('start_ms'), 'unsupported': entry.get('unsupported'),
            'refusal_match': entry.get('refusal_match'),
            'route': plan.get('route'), 'complexity': plan.get('complexity'),
            'risk_level': entry.get('risk_level'), 'verdict': entry.get('verdict'),
            'next_node': entry.get('route'), 'requested_by': entry.get('requested_by'),
            'attempt': entry.get('attempt'), 'requested_evidence': bool(entry.get('requested_evidence')),
            'issue_count': len(entry.get('issues') or []), 'entry_count': len(entry.get('entries') or []),
        })
        # 补检本身不是重试，只有驳回后再次进入诊断节点才计数。
        if agent == 'reviewer':
            self.retry_pending = attrs.get('verdict') == 'REJECT'
        elif agent == 'diagnosis' and self.retry_pending:
            self.retries += 1
            self.retry_pending = False
            attrs['review_retry'] = True
        elif agent == 'finalize':
            attrs['actual_retries'] = self.retries
        rag = safe_fields({k: v for k, v in (entry.get('rag') or {}).items() if k in RAG_FIELDS})
        if rag:
            attrs.update(rag, supplementary=bool(entry.get('supplementary')), probe=agent == 'probe')
            emit('retrieval.finished', **attrs)
        status = 'failed' if failed else 'skipped' if entry.get('skipped') else (
            'rejected' if attrs.get('verdict') == 'REJECT' else 'success')
        span = dict(agent=agent, sequence=len(self.spans) + 1, status=status,
                    duration_ms=round(entry.get('seconds', 0) * 1000, 3), tokens=entry.get('tokens'),
                    attributes=attrs)
        self.spans.append(span)
        self.values.update({k: attrs[k] for k in ('route', 'complexity', 'risk_level') if k in attrs})
        emit('agent.finished', logging.ERROR if failed else logging.WARNING if status == 'rejected' else logging.INFO,
             error_code=self.error_code if failed else None, **span, **attrs)

    def snapshot(self, status, http_status):
        self.closed = True
        return (dict(request_id=self.request_id, endpoint=self.endpoint, created_at=self.created_at,
                     status=status, http_status=http_status, error_code=self.error_code,
                     duration_ms=self.elapsed(), **self.values), list(self.spans))


current: ContextVar[Run | None] = ContextVar('battery_run', default=None)


def error_body(code, message=None):
    run = current.get()
    if run:
        run.error_code = code
    return {'status': 'error', 'error_code': code, 'request_id': run.request_id if run else None,
            'message': message or MESSAGES.get(code, '服务暂时不可用，请稍后重试')}


def failure(code, message=None, headers=None, status=None):
    return JSONResponse(error_body(code, message), status_code=status or ERRORS[code], headers=headers)
