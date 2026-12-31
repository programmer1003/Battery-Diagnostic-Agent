"""Observe the entire ASGI response, including stream errors after HTTP 200."""
import asyncio
import logging

from starlette.requests import ClientDisconnect

from .logging_config import emit, BUSINESS_PATHS, PATHS
from .request_context import Run, current, classify, failure


class RequestMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        path = scope['path']
        endpoint = path if path in PATHS else 'monitor' if path.startswith('/monitor/') else 'other'
        run = Run(endpoint)
        token = current.set(run)
        http_status = 0
        complete = disconnected = False

        async def watch_receive():
            nonlocal disconnected
            message = await receive()
            if message['type'] == 'http.disconnect':
                disconnected = True
            return message

        async def watch_send(message):
            nonlocal http_status, complete, disconnected
            if message['type'] == 'http.response.start':
                http_status = message['status']
                message['headers'].append((b'x-request-id', run.request_id.encode()))
            try:
                await send(message)
            except OSError:
                disconnected = True
                raise
            if message['type'] == 'http.response.body' and not message.get('more_body'):
                complete = True

        try:
            emit('request.started', endpoint=endpoint)
            await self.app(scope, watch_receive, watch_send)
        except (asyncio.CancelledError, ClientDisconnect):
            disconnected = True
            raise
        except Exception as exc:
            if not disconnected:
                run.error_code = classify(exc)
                if not http_status:
                    await failure(run.error_code)(scope, receive, watch_send)
                elif not complete:
                    # Headers already sent: do not send a second HTTP response.
                    await watch_send({'type': 'http.response.body', 'body': b''})
        finally:
            try:
                if not complete and (disconnected or not run.error_code):
                    run.error_code = 'CLIENT_DISCONNECTED'
                elif http_status >= 400 and not run.error_code:
                    run.error_code = 'HTTP_ERROR'
                elif endpoint == '/diagnose_stream' and http_status == 200 and not run.done and not run.error_code:
                    run.error_code = 'GRAPH_EXECUTION_FAILED'
                status = 'disconnected' if run.error_code == 'CLIENT_DISCONNECTED' else (
                    'failed' if run.error_code else 'success')
                row, spans = run.snapshot(status, http_status)
                level = logging.ERROR if status == 'failed' and (http_status >= 500 or http_status == 200) else (
                    logging.WARNING if run.error_code else logging.INFO)
                emit('request.finished', level, **row)
                writer = getattr(scope['app'].state, 'traces', None)
                if writer and endpoint in BUSINESS_PATHS:
                    writer.submit(row, spans)
            finally:
                current.reset(token)
