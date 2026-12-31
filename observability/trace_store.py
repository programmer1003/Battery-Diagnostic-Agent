"""PostgreSQL telemetry, separate from chat history and checkpoints."""
import logging
import os
import queue
import time
from datetime import datetime, timedelta, timezone
from threading import Thread

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, MetaData,
                        String, Table, create_engine, func, select)

from .logging_config import TIMINGS, emit


schema = MetaData()
runs = Table('diagnosis_runs', schema,
             Column('request_id', String(36), primary_key=True),
             Column('created_at', DateTime(timezone=True), nullable=False, index=True),
             Column('endpoint', String(32), nullable=False), Column('caller_ref', String(20)),
             Column('conversation_ref', String(20)), Column('status', String(20), index=True),
             Column('error_code', String(48), index=True), Column('http_status', Integer),
             Column('route', String(16)), Column('complexity', String(16)), Column('risk_level', String(16)),
             Column('cache_hit', Boolean),
             *(Column(k, Integer) for k in ('input_tokens', 'output_tokens', 'total_tokens',
                                            'review_attempts', 'evidence_requests')),
             *(Column(k, Float) for k in ('graph_ms', 'duration_ms', 'first_status_ms', 'first_token_ms')))
spans = Table('agent_spans', schema,
              Column('request_id', ForeignKey('diagnosis_runs.request_id', ondelete='CASCADE'), primary_key=True),
              Column('sequence', Integer, primary_key=True), Column('agent', String(24), index=True),
              Column('duration_ms', Float), Column('status', String(20)), Column('tokens', Integer),
              Column('attributes', JSON, nullable=False))


class TraceStore:
    def __init__(self, engine):
        # 独立小连接池，监控查询不占用业务记忆的数据库连接。
        options = engine.url.query.get('options', '') + ' -c statement_timeout=8000'
        self.engine = create_engine(engine.url, pool_size=2, max_overflow=1, pool_timeout=3,
                                    pool_pre_ping=True, hide_parameters=True,
                                    connect_args={'connect_timeout': 3, 'options': options})
        schema.create_all(self.engine)
        self.queue = queue.Queue(max(1, int(os.getenv('TRACE_QUEUE_SIZE', '1000'))))
        self.dropped = self.failed = 0
        self.retention_days = int(os.getenv('TRACE_RETENTION_DAYS', '0'))
        if not 0 <= self.retention_days <= 36500:
            raise ValueError('invalid TRACE_RETENTION_DAYS')
        self.worker = Thread(target=self._consume, name='trace-writer', daemon=True)
        self.worker.start()
        emit('dependency.ready', component='traces')

    def submit(self, row, steps):
        try:
            self.queue.put_nowait((row, steps))
        except queue.Full:
            self.dropped += 1
            emit('trace.queue_full', logging.ERROR)

    def prune(self, days, *, dry_run=True, request_id=None):
        """One bounded batch. Only monitor spans cascade, never messages or checkpoints."""
        if not 1 <= days <= 36500:
            raise ValueError('invalid retention period')
        expired = runs.c.created_at < since(days*24)
        if request_id:
            expired = expired & (runs.c.request_id == request_id)
        with self.engine.begin() as conn:
            if dry_run:
                return conn.scalar(select(func.count()).select_from(runs).where(expired))
            batch = select(runs.c.request_id).where(expired).order_by(runs.c.created_at).limit(500)
            return conn.execute(runs.delete().where(runs.c.request_id.in_(batch))).rowcount

    def _consume(self):
        next_cleanup = 0
        while True:
            if self.retention_days and time.monotonic() >= next_cleanup:
                next_cleanup = time.monotonic() + 3600
                try:
                    if self.prune(self.retention_days, dry_run=False) == 500:
                        next_cleanup = time.monotonic() + 60
                except Exception:
                    emit('trace.cleanup_failed', logging.ERROR, error_code='POSTGRES_UNAVAILABLE')
            try:
                item = self.queue.get(timeout=60 if self.retention_days else None)
            except queue.Empty:
                continue
            try:
                if item is None:
                    return
                row, steps = item
                # 同一请求和它的全部节点使用一个事务，读端不会看到半条轨迹。
                with self.engine.begin() as conn:
                    conn.execute(runs.insert(), row)
                    if steps:
                        conn.execute(spans.insert(), [dict(request_id=row['request_id'], **s) for s in steps])
            except Exception:
                self.failed += 1
                emit('trace.write_failed', logging.ERROR, origin_id=row['request_id'],
                     component='traces', error_code='POSTGRES_UNAVAILABLE')
            finally:
                self.queue.task_done()

    def close(self):
        self.queue.put(None)
        self.worker.join()
        self.engine.dispose()

    def detail(self, request_id):
        with self.engine.connect() as conn:
            row = conn.execute(select(runs).where(runs.c.request_id == request_id)).mappings().first()
            if not row:
                return None
            steps = conn.execute(select(spans).where(spans.c.request_id == request_id)
                                 .order_by(spans.c.sequence)).mappings()
            return {'run': dict(row), 'spans': [dict(s) for s in steps]}

    def search(self, hours, status, risk, agent, error_code, limit, offset):
        r, s = runs.c, spans.c
        query = select(runs).where(r.created_at >= since(hours))
        for column, value in ((r.status, status), (r.risk_level, risk), (r.error_code, error_code)):
            if value:
                query = query.where(column == value)
        if agent:
            query = query.where(select(s.request_id).where(s.agent == agent, s.request_id == r.request_id).exists())
        query = query.order_by(r.created_at.desc(), r.request_id).limit(limit+1).offset(offset)
        with self.engine.connect() as conn:
            rows = conn.execute(query).mappings().all()
        return {'items': [dict(row) for row in rows[:limit]], 'has_more': len(rows) > limit}

    def summary(self, hours):
        r, s = runs.c, spans.c
        window = (r.created_at >= since(hours)) & r.endpoint.in_(('/diagnose', '/diagnose_stream'))
        ok = r.status == 'success'
        midnight = datetime.now(timezone(timedelta(hours=8))).replace(hour=0, minute=0, second=0, microsecond=0)
        count = func.count
        pct = func.percentile_cont
        totals = select(
            count().label('requests'), count().filter(ok).label('success'),
            count().filter(r.status == 'failed').label('failed'),
            count().filter(r.status == 'disconnected').label('disconnected'),
            *(pct(p/100).within_group(r.duration_ms).filter(ok).label(f'p{p}_ms') for p in (50, 95, 99)),
            *(pct(0.5).within_group(col).filter(ok).label('p50_'+col.name)
              for col in (r.first_status_ms, r.first_token_ms, r.graph_ms)),
            *(func.coalesce(func.sum(col), 0).label(col.name) for col in (r.input_tokens, r.output_tokens, r.total_tokens)),
            func.avg(r.review_attempts).label('avg_rejections'),
            count().filter(r.evidence_requests > 0).label('supplemented'),
            count().filter(r.cache_hit).label('hits'), count(r.cache_hit).label('lookups'),
        ).where(window)
        joined = runs.join(spans)
        agents = select(s.agent, count().label('executions'), count().filter(s.status == 'skipped').label('skipped'),
                        count().filter(s.status == 'rejected').label('rejected'),
                        func.avg(s.duration_ms).filter(s.status != 'skipped').label('avg_ms'),
                        pct(.95).within_group(s.duration_ms).filter(s.status != 'skipped').label('p95_ms'),
                        func.sum(s.tokens).label('tokens')).select_from(joined).where(
                            window, s.agent != 'probe').group_by(s.agent).order_by(s.agent)
        # 探针单独存储，不参与线上检索均值；首检与补检分别聚合。
        a = s.attributes
        outcomes = select(
            func.avg(a['actual_retries'].as_integer()).label('avg_retries'),
            count().filter(a['unsupported'].as_boolean()).label('unsupported'),
            count().filter(a['unsupported'].as_boolean(), a['refusal_match'].as_boolean()).label('refusals'),
        ).select_from(joined).where(window, ok, s.agent == 'finalize')
        supplementary = a['supplementary'].as_boolean()
        valid = (window & (s.agent == 'retrieval') & (s.status == 'success') &
                 a['retrieval_total_ms'].as_float().is_not(None))
        candidates = a['candidate_count'].as_integer()
        distribution = select(supplementary.label('supplementary'), candidates.label('candidates'),
                              count().label('calls')).select_from(joined).where(valid).group_by(supplementary, candidates)
        rag = select(supplementary.label('supplementary'), count().label('calls'),
                     *(func.avg(a[k].as_float()).label(k) for k in TIMINGS + ('candidate_count', 'returned_count')),
                     count().filter(a['has_code'].as_boolean()).label('code_queries'),
                     count().filter(a['code_hit'].as_boolean()).label('code_hits'),
                     count().filter(a['no_evidence'].as_boolean()).label('empty')).select_from(joined).where(
                         valid).group_by(supplementary)
        routes = select(r.route, r.complexity, count().label('requests')).where(
            window, r.route.is_not(None)).group_by(r.route, r.complexity)
        with self.engine.connect() as conn:
            result = {'totals': dict(conn.execute(totals).mappings().one())}
            result['totals'].update(conn.execute(outcomes).mappings().one())
            result['totals']['today'] = conn.scalar(select(count()).select_from(runs).where(
                r.created_at >= midnight, r.endpoint.in_(('/diagnose', '/diagnose_stream'))))
            for key, query in [('agents', agents), ('retrieval', rag), ('routes', routes), ('distribution', distribution)]:
                result[key] = [dict(row) for row in conn.execute(query).mappings()]
            return result


def since(hours):
    return datetime.now(timezone.utc) - timedelta(hours=hours)
