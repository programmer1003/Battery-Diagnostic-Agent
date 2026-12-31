"""Structured application events only. Never serialize request bodies or exceptions."""
import json
import logging
import math
import os
import queue
import sys
from datetime import datetime, timezone, timedelta
from uuid import UUID
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path


AGENTS = ('planner', 'data_analyst', 'retrieval', 'safety', 'diagnosis', 'reviewer', 'finalize', 'probe')
ROUTES = ('full', 'direct', 'clarify')
RISKS = ('none', 'low', 'medium', 'high', 'critical')
LEVELS = ('simple', 'standard', 'complex')
BUSINESS_PATHS = ('/sessions', '/upload_csv', '/build_agent', '/diagnose', '/diagnose_stream')
PATHS = BUSINESS_PATHS + ('/health', 'monitor', 'other')
TIMINGS = ('code_match_ms', 'dense_recall_ms', 'bm25_recall_ms', 'merge_ms', 'rerank_ms',
           'evidence_gate_ms', 'retrieval_total_ms')
RAG_FIELDS = TIMINGS + ('dense_count', 'bm25_count', 'candidate_count', 'rerank_count', 'returned_count',
                        'top_score', 'code_hit', 'has_code', 'no_evidence', 'rewritten', 'probe', 'supplementary')
NUMBERS = RAG_FIELDS + ('start_ms', 'unsupported', 'refusal_match', 'review_retry', 'actual_retries',
                        'http_status', 'duration_ms', 'tokens', 'sequence', 'cache_hit', 'reused', 'chunks',
                        'graph_ms', 'first_status_ms', 'first_token_ms', 'total_tokens', 'review_attempts',
                        'evidence_requests', 'issue_count', 'entry_count', 'attempt', 'requested_evidence')
ENUMS = {'agent': AGENTS, 'route': ROUTES, 'risk_level': RISKS, 'complexity': LEVELS, 'endpoint': PATHS,
         'verdict': ('PASS', 'REJECT'), 'next_node': AGENTS, 'requested_by': AGENTS,
         'status': ('success', 'failed', 'skipped', 'disconnected', 'rejected'),
         'component': ('redis', 'postgres', 'checkpointer', 'tf_gdc', 'embeddings', 'reranker', 'llm', 'traces')}
EVENTS = {'request.started', 'request.finished', 'agent.finished', 'retrieval.finished', 'dependency.ready',
          'startup.failed', 'cache.evicted', 'cache.lookup', 'lock.release_failed', 'index.built',
          'trace.write_failed', 'trace.queue_full', 'lock.acquired', 'checkpoint.loaded', 'memory.saved',
          'auth.accepted', 'owner.checked', 'limit.accepted', 'trace.cleanup_failed'}
MODULES = ('api_main', 'agents', 'retrieval', 'trace_store', 'middleware', 'monitoring_api')


def event_module(event, fields):
    if fields.get('endpoint') == 'monitor':
        return 'monitoring_api'
    if fields.get('agent') == 'retrieval' or fields.get('error_code') == 'RETRIEVAL_FAILED':
        return 'retrieval'
    return {'agent': 'agents', 'retrieval': 'retrieval', 'trace': 'trace_store',
            'request': 'middleware'}.get(event.partition('.')[0], 'api_main')


def safe_fields(fields):
    # 不接受自由文本、嵌套字典或异常对象，防止问题、密钥、检索词进入日志和轨迹表。
    return {k: v for k, v in fields.items()
            if (k in NUMBERS and type(v) in (float, int, bool) and math.isfinite(v))
            or (k in ENUMS and isinstance(v, str) and v in ENUMS[k])}


logger = logging.getLogger('battery.events')
logger.propagate = False
logger.addHandler(logging.NullHandler())


def emit(event, level=logging.INFO, *, origin_id=None, **fields):
    from .request_context import current, ERRORS
    if event not in EVENTS or not logger.isEnabledFor(level):
        return
    run = current.get()
    body = {'timestamp': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'service': 'battery-agent', 'level': logging.getLevelName(level), 'event': event,
            'module': event_module(event, fields),
            'request_id': run.request_id if run else origin_id, **safe_fields(fields)}
    if fields.get('error_code') in ERRORS:
        body['error_code'] = fields['error_code']
    logger.log(level, json.dumps(body, ensure_ascii=False))


def log_folder():
    default = 'D:/project/soft/logs/battery-agent' if os.name == 'nt' else 'logs'
    return Path(os.getenv('LOG_DIR') or default)


def recent_errors(hours, module, error_code, offset, limit):
    """Read only a bounded tail of local structured errors; never expose raw lines."""
    from .request_context import ERRORS
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    budget, rows = 4 * 1024 * 1024, []
    for index in range(1 + min(100, int(os.getenv('LOG_BACKUP_COUNT', '7')))):
        path = log_folder() / ('error.jsonl' + (f'.{index}' if index else ''))
        if not budget:
            break
        try:
            with path.open('rb') as stream:
                size = stream.seek(0, 2)
                stream.seek(max(0, size-budget))
                block = stream.read(budget)
                budget -= len(block)
        except FileNotFoundError:
            continue
        for line in reversed(block.splitlines()):
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get('level') not in ('ERROR','CRITICAL') or row.get('event') not in EVENTS:
                    continue
                stamp = datetime.fromisoformat(row['timestamp'])
                name = row.get('module') or event_module(row['event'], row)
                code = row.get('error_code')
                if stamp < cutoff or name not in MODULES or (module and name != module) or (error_code and code != error_code):
                    continue
                rid = str(UUID(row['request_id'])) if row.get('request_id') else None
                rows.append(dict(timestamp=stamp.isoformat(), module=name, event=row['event'], level=row['level'],
                                 error_code=code if code in ERRORS else None, request_id=rid))
            except (KeyError, ValueError, TypeError, AttributeError, RecursionError):
                continue
            if len(rows) > offset+limit:
                return {'items': rows[offset:offset+limit], 'has_more': True}
    return {'items': rows[offset:], 'has_more': False}


class BoundedHandler(QueueHandler):
    dropped = 0

    def enqueue(self, record):
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 1000 == 0:
                print(json.dumps({'event': 'log.queue_full', 'dropped': self.dropped}), file=sys.stderr)


class EventFile(RotatingFileHandler):
    failures = 0

    def handleError(self, record):
        # 不把底层异常和日志原文回显到控制台，也不递归写回同一个文件。
        self.failures += 1
        if self.failures == 1 or self.failures % 1000 == 0:
            print(json.dumps({'event': 'log.write_failed', 'failures': self.failures}), file=sys.stderr)


class LogWriter:
    def __init__(self):
        folder = log_folder()
        folder.mkdir(parents=True, exist_ok=True)
        self.handler = BoundedHandler(queue.Queue(max(1, int(os.getenv('LOG_QUEUE_SIZE', '5000')))))
        outputs = [logging.StreamHandler()]
        for name, level in [('app', logging.DEBUG), ('error', logging.ERROR)]:
            file = EventFile(folder / f'{name}.jsonl', encoding='utf-8',
                             maxBytes=max(1, int(os.getenv('LOG_MAX_BYTES', '10485760'))),
                             backupCount=max(1, int(os.getenv('LOG_BACKUP_COUNT', '7'))))
            file.setLevel(level)
            outputs.append(file)
        self.listener = QueueListener(self.handler.queue, *outputs, respect_handler_level=True)
        logger.setLevel(os.getenv('LOG_LEVEL', 'INFO').upper())
        self.listener.start()
        logger.addHandler(self.handler)

    @property
    def failures(self):
        return sum(h.failures for h in self.listener.handlers if isinstance(h, EventFile))

    def close(self):
        logger.removeHandler(self.handler)
        self.handler.queue.join()
        self.listener.stop()
        for output in self.listener.handlers:
            output.close()
