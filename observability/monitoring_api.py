"""Read-only operator API. A normal diagnosis key never grants admin access."""
import hmac
import math
import os
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response

from .request_context import failure
from .logging_config import recent_errors


class MonitorError(Exception):
    def __init__(self, code):
        self.code = code


async def monitor_error(_request, exc):
    return failure(exc.code)


def authorized(request: Request, response: Response, x_monitor_key: str = Header('')):
    response.headers['Cache-Control'] = 'no-store'
    secret = os.getenv('MONITOR_ADMIN_KEY', '').strip()
    if len(secret) < 24 or not secret.isascii() or secret in [k.strip() for k in os.getenv('API_KEYS', '').split(',')]:
        raise MonitorError('MONITOR_DISABLED')
    if not hmac.compare_digest(x_monitor_key.encode(), secret.encode()):
        raise MonitorError('AUTH_FAILED')
    store = getattr(request.app.state, 'traces', None)
    if store is None:
        raise MonitorError('MONITOR_UNAVAILABLE')
    return store


router = APIRouter(prefix='/monitor', tags=['Monitoring'])


@router.get('/errors')
def errors(hours: int = Query(24, ge=1, le=744), module: str = Query('', max_length=32),
           error_code: str = Query('', max_length=48), limit: int = Query(25, ge=1, le=100),
           offset: int = Query(0, ge=0, le=10000), _store=Depends(authorized)):
    return recent_errors(hours, module, error_code, offset, limit)


@router.get('/runs')
def list_runs(hours: int = Query(24, ge=1, le=744), status: str = Query('', max_length=20),
              risk: str = Query('', max_length=16), agent: str = Query('', max_length=24),
              error_code: str = Query('', max_length=48), limit: int = Query(25, ge=1, le=100),
              offset: int = Query(0, ge=0, le=100000), store=Depends(authorized)):
    return store.search(hours, status, risk, agent, error_code, limit, offset)


@router.get('/runs/{request_id}')
def run_detail(request_id: UUID, store=Depends(authorized)):
    return store.detail(str(request_id)) or failure('TRACE_NOT_FOUND', '未找到该请求')


@router.get('/summary')
def summary(request: Request, hours: int = Query(24, ge=1, le=744), store=Depends(authorized)):
    result = store.summary(hours)
    logs = getattr(request.app.state, 'logs', None)
    result['writer'] = {'pending': store.queue.qsize(), 'dropped': store.dropped, 'failed': store.failed,
                        'logs_dropped': logs.handler.dropped if logs else 0, 'logs_failed': logs.failures if logs else 0}
    totals = result['totals']
    costs = (os.getenv('INPUT_CNY_PER_MILLION'), os.getenv('OUTPUT_CNY_PER_MILLION'))
    if all(costs):
        try:
            prices = [float(value) for value in costs]
        except ValueError:
            prices = []
        if prices and all(math.isfinite(v) and 0 <= v < 1e9 for v in prices):
            totals['estimated_cny'] = round((totals['input_tokens'] * prices[0] +
                                             totals['output_tokens'] * prices[1]) / 1e6, 6)
    return result
