# ==========================================
# Battery diagnosis API (multi-agent)
# ==========================================
# Every dependency below is required. Startup fails if any of them is missing,
# and a request fails with 503 if one breaks at runtime. There is no in-process
# fallback: no in-memory checkpointer, no unlocked graph, no retrieval without the reranker.
import os # 导入 Python 的操作系统工具模块，后面会用它读取环境变量

# Model downloads go through the mirror; local paths and HF_HUB_OFFLINE are unaffected.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import asyncio # 异步编程工具
import logging
import hashlib
import hmac
import io  # 用于在内存中包装文件字节。后面 CSV 和 PDF 都可以不先写入磁盘，而是从内存中读取
import json # 用于读写 JSON。后面会处理 Redis 中的元数据，以及 SSE 的事件内容
import sys
import threading # 提供线程同步工具。后面工作流缓存会用 threading.Lock()，避免多个线程同时修改缓存时互相干扰。
import time # 读取当前时间、计算耗时、实现每分钟限流窗口等
import uuid # 生成唯一 ID。后端创建上传数据会话时会用到，前端收到它后保存为 session_id
from collections import OrderedDict # 用作 LRU 缓存
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault('LANGSMITH_HIDE_INPUTS', 'true')
os.environ.setdefault('LANGSMITH_HIDE_OUTPUTS', 'true')

import pandas as pd #  后端读取和处理 CSV 数据时使用 pandas
import redis  # 后面会用它保存短期 CSV 数据、会话归属、限流计数和分布式会话锁
import torch
import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
#  - FastAPI：创建后端应用。
# - File、UploadFile：接收上传文件。
# - Form：接收普通表单字段，例如电芯体系和 session_id。
# - Header：从 HTTP 请求头取值，例如 API Key。
# - Depends：告诉 FastAPI 调用某个依赖函数，例如先做鉴权。
# - Request：表示一次 HTTP 请求对象。
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from langsmith import Client, tracing_context
from langsmith.utils import tracing_is_enabled
from observability.logging_config import emit, LogWriter, safe_fields
from observability.middleware import RequestMiddleware
from observability.monitoring_api import router, MonitorError, monitor_error
from observability.trace_store import TraceStore
from observability.request_context import current, error_body, failure, classify, ref
from langchain_core.callbacks import get_usage_metadata_callback # 创建 Token 使用量统计回调。后面诊断完成后会统计模型调用的输入、输出和总 Token 数
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
                                                                        # LangChain 的消息类型：
                                                                            # - HumanMessage：用户消息。
                                                                            # - AIMessage：助手消息。
                                                                            # - BaseMessage：消息类型的通用父类型
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from PyPDF2 import PdfReader

from agents import build_diagnosis_graph, turn_contexts
from chunking import split_manual_text
from memory_store import MemoryStore
from retrieval import HybridRetriever, build_documents, build_vectorstore
from tf_gdc import TF_GDC

# Windows consoles default to GBK; Chinese log lines would raise UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
BUILTIN_MANUAL = ROOT / 'Battery_RAG' / 'battery_manual_full.txt'
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
TFGDC_WEIGHTS = os.getenv("TFGDC_WEIGHTS", str(ROOT / "best_model.pth"))
# Vectors are persisted here and reused by content hash; empty keeps them in memory.
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR") or None
CSV_TTL_SECONDS = int(os.getenv("CSV_TTL_SECONDS", "3600"))
CHEMISTRIES = {"NCM", "LFP"}
# Upload limits: the CSV is parsed in memory and cached in Redis, so it must stay small.
MAX_CSV_BYTES = int(os.getenv("MAX_CSV_MB", "5")) * 1024 * 1024
MAX_CSV_ROWS = int(os.getenv("MAX_CSV_ROWS", "50000"))
MAX_PDF_BYTES = int(os.getenv("MAX_PDF_MB", "20")) * 1024 * 1024
# In-process cache of built retrievers; evicted sessions are rebuilt from PostgreSQL on demand.
WORKFLOW_CACHE_SIZE = int(os.getenv("WORKFLOW_CACHE_SIZE", "32"))
# Requests per API key per minute, counted in Redis so all instances share the budget.
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
# The extra raw-question retrieval is only for evaluation; production requests skip it.
ENABLE_EVAL_PROBE = os.getenv("ENABLE_EVAL_PROBE", "false").lower() == "true"


class InfraUnavailable(RuntimeError):
    """A required dependency cannot be reached or loaded."""


class ConversationBusy(RuntimeError):
    """Another request currently owns this conversation."""


class Services:
    """Process-wide clients and models, filled in by startup()."""

    redis_client: redis.Redis | None = None
    memory_store: MemoryStore | None = None
    checkpointer = None
    checkpoint_pool = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf_gdc = None
    embeddings = None
    reranker = None
    llm = None
    json_llm = None
    tracing_client = None


services = Services()


class WorkflowCache:
    """Bounded LRU of compiled workflows. The graphs are stateless (state lives in
    PostgresSaver), so evicting one only costs a rebuild from agent_sessions."""

    def __init__(self, capacity: int):
        self.capacity = max(1, capacity)
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str):
        with self._lock:
            workflow = self._items.get(session_id)
            if workflow is not None:
                self._items.move_to_end(session_id)
            return workflow

    def put(self, session_id: str, workflow) -> None:
        with self._lock:
            self._items[session_id] = workflow
            self._items.move_to_end(session_id)
            while len(self._items) > self.capacity:
                evicted, _ = self._items.popitem(last=False)
                emit('cache.evicted')

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, session_id: str) -> bool:
        return session_id in self._items


user_workflows = WorkflowCache(WORKFLOW_CACHE_SIZE)


# ------------------------------------------
# Auth and rate limiting
# ------------------------------------------
class Caller(BaseModel):
    """Who is calling: a short, non-reversible id derived from the API key."""

    id: str


def configured_api_keys() -> list[str]:
    return [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]


def caller_id(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


class ApiError(Exception):
    def __init__(self, code: str, message: str, headers: dict | None = None):
        self.code, self.message, self.headers = code, message, headers or {}


def authenticate(x_api_key: str | None = Header(None)) -> Caller:
    keys = configured_api_keys()
    if not keys:
        raise ApiError('AUTH_NOT_CONFIGURED', '鉴权服务尚未配置')
    # Compare each candidate with compare_digest, never log the supplied header.
    if not x_api_key or not any(hmac.compare_digest(x_api_key, key) for key in keys):
        raise ApiError('AUTH_FAILED', '缺少或无效的 X-API-Key')
    caller = Caller(id=caller_id(x_api_key))
    if run := current.get():
        run.values['caller_ref'] = ref(caller.id)
    emit('auth.accepted')
    started = time.perf_counter()
    enforce_rate_limit(caller)
    emit('limit.accepted', duration_ms=round((time.perf_counter()-started)*1000, 3))
    return caller


def enforce_rate_limit(caller: Caller) -> None:
    """Fixed one-minute window per caller in Redis."""
    window = int(time.time() // 60)
    key = f"ratelimit:{caller.id}:{window}"
    try:
        pipe = services.redis_client.pipeline()
        pipe.incr(key)
        pipe.expire(key, 61)
        count = pipe.execute()[0]
    except (AttributeError, redis.RedisError) as exc:
        raise ApiError('REDIS_UNAVAILABLE', '限流服务不可用') from exc
    if count > RATE_LIMIT_PER_MINUTE:
        retry = 60 - int(time.time()) % 60
        raise ApiError('RATE_LIMITED', f"请求过于频繁，每分钟最多 {RATE_LIMIT_PER_MINUTE} 次", {"Retry-After": str(retry)})


def owner_key(session_id: str) -> str:
    return f"battery:owner:{session_id}"


def check_owner(session_id: str, caller: Caller) -> None:
    """A session belongs to the key that uploaded it. Others get 404, so session
    ids cannot be probed."""
    owner = services.redis_client.get(owner_key(session_id))
    if owner is None:
        owner = services.memory_store.get_session_owner(session_id)
    if owner != caller.id:
        raise ApiError('SESSION_NOT_FOUND', '未找到该会话')
    emit('owner.checked')


# ------------------------------------------
# Startup: each loader raises InfraUnavailable with the component name.
# ------------------------------------------
def psycopg_conninfo(database_url: str) -> str:
    """PostgresSaver talks to psycopg directly, which rejects SQLAlchemy driver
    suffixes such as postgresql+psycopg://."""
    scheme, sep, rest = database_url.partition("://")
    if sep and scheme.startswith("postgresql+"):
        return f"postgresql://{rest}"
    return database_url


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise InfraUnavailable(f"{name} is not set")
    return value


def connect_redis(url: str) -> redis.Redis:
    try:
        client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=3)
        client.ping()
        return client
    except Exception as exc:
        raise InfraUnavailable(f"redis: {exc}") from exc


def open_memory_store() -> MemoryStore:
    try:
        store = MemoryStore()
        if os.getenv("AUTO_CREATE_DB_TABLES", "false").lower() == "true":
            store.create_tables()
        store.check()
        return store
    except Exception as exc:
        raise InfraUnavailable(f"postgres memory store: {exc}") from exc


def open_checkpointer(database_url: str):
    """PostgresSaver on a connection pool, so concurrent conversations do not share
    one connection. Returns (saver, pool)."""
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            psycopg_conninfo(database_url),
            min_size=1,
            max_size=int(os.getenv("CHECKPOINT_POOL_SIZE", "10")),
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=False,
        )
        pool.open(wait=True, timeout=10)
    except Exception as exc:
        raise InfraUnavailable(f"checkpointer: {exc}") from exc
    try:
        saver = PostgresSaver(pool)
        saver.setup()
        return saver, pool
    except Exception as exc:
        pool.close()
        raise InfraUnavailable(f"checkpointer: {exc}") from exc


def load_tf_gdc(path: str, device):
    try:
        model = TF_GDC(win_size=512, input_c=3, patch_size=16)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model.to(device)
    except Exception as exc:
        raise InfraUnavailable(f"tf_gdc ({path}): {exc}") from exc


def load_embeddings(name: str):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=name, encode_kwargs={"normalize_embeddings": True})
    except Exception as exc:
        raise InfraUnavailable(f"embedding model ({name}): {exc}") from exc


def load_reranker(name: str):
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(name)
    except Exception as exc:
        raise InfraUnavailable(f"reranker ({name}): {exc}") from exc


def build_llms():
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise InfraUnavailable("llm: DEEPSEEK_API_KEY or OPENAI_API_KEY is not set")
    llm = ChatOpenAI(
        openai_api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        temperature=0.1,
    )
    # Planner and Reviewer answer in JSON; their prompts contain the word "JSON" as the API requires.
    return llm, llm.bind(response_format={"type": "json_object"})


def trace_fields(fields: dict) -> dict:
    # SDK 还会单独处理异常堆栈和运行环境，不能只隐藏输入输出。
    if 'error' in fields:
        return {'error': 'redacted'}
    try:
        return {'request_id': str(uuid.UUID(str(fields.get('request_id'))))}
    except ValueError:
        return {}


def startup() -> None:
    database_url = require_env("DATABASE_URL")
    services.redis_client = connect_redis(REDIS_URL)
    emit('dependency.ready', component='redis')
    services.memory_store = open_memory_store()
    emit('dependency.ready', component='postgres')
    services.checkpointer, services.checkpoint_pool = open_checkpointer(database_url)
    emit('dependency.ready', component='checkpointer')
    services.llm, services.json_llm = build_llms()
    if tracing_is_enabled():
        # LangGraph 会自动附加 thread_id 等元数据，远端只保留请求编号。
        services.tracing_client = Client(hide_inputs=True, hide_outputs=True, anonymizer=trace_fields,
                                         hide_metadata=trace_fields, omit_traced_runtime_info=True)
    services.tf_gdc = load_tf_gdc(TFGDC_WEIGHTS, services.device)
    emit('dependency.ready', component='tf_gdc')
    services.embeddings = load_embeddings(EMBEDDING_MODEL)
    emit('dependency.ready', component='embeddings')
    services.reranker = load_reranker(RERANKER_MODEL)
    emit('dependency.ready', component='reranker')


def shutdown() -> None:
    if services.tracing_client is not None:
        services.tracing_client.close()
        services.tracing_client = None
    if services.checkpoint_pool is not None:
        services.checkpoint_pool.close()
    if services.memory_store is not None:
        services.memory_store.close()
    if services.redis_client is not None:
        services.redis_client.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # A failure here aborts uvicorn startup: the service never runs half-configured.
    logs = LogWriter()
    _app.state.logs = logs
    try:
        try:
            startup()
            _app.state.traces = TraceStore(services.memory_store.engine)
        except Exception as exc:
            emit('startup.failed', logging.CRITICAL, error_code=classify(exc, 'DEPENDENCY_UNAVAILABLE'))
            raise InfraUnavailable('Startup failed; check dependencies and configuration') from None
        yield
    finally:
        try:
            if getattr(_app.state, 'traces', None):
                _app.state.traces.close()
                _app.state.traces = None
            shutdown()
        finally:
            logs.close()


app = FastAPI(title="新能源电池诊断多智能体 API", version="v2.1", lifespan=lifespan)
app.add_middleware(RequestMiddleware)
app.add_exception_handler(MonitorError, monitor_error)
app.include_router(router)


@app.exception_handler(ApiError)
async def api_error_handler(_request: Request, exc: ApiError):
    return failure(exc.code, exc.message, exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_failed(_request: Request, _exc: RequestValidationError):
    return failure('INVALID_REQUEST')


@app.exception_handler(StarletteHTTPException)
async def http_failed(_request: Request, exc: StarletteHTTPException):
    return failure('HTTP_ERROR', '请求路径、方法或格式不正确', headers=exc.headers, status=exc.status_code)


# ------------------------------------------
# Session data (Redis, short-lived)
# ------------------------------------------
def data_key(session_id: str) -> str:
    return f"battery:data:{session_id}"


def meta_key(session_id: str) -> str:
    return f"battery:meta:{session_id}"


def has_data(session_id: str) -> bool:
    return bool(session_id) and bool(services.redis_client.exists(data_key(session_id)))


def load_data(session_id: str):
    cached = services.redis_client.get(data_key(session_id))
    if not cached:
        return None, {}
    meta = services.redis_client.get(meta_key(session_id))
    return pd.read_json(io.StringIO(cached)), json.loads(meta) if meta else {}


class InvalidUpload(ValueError):
    pass


def process_csv_in_background(content_bytes: bytes) -> tuple[str, int]:
    """Parse and validate in a worker thread so large uploads do not block the event loop.
    Only the columns the Data Analyst uses are kept."""
    from data_analyst import pick_columns

    df = pd.read_csv(io.BytesIO(content_bytes), nrows=MAX_CSV_ROWS + 1)
    if len(df) > MAX_CSV_ROWS:
        raise InvalidUpload(f"CSV 超过 {MAX_CSV_ROWS} 行")
    if df.empty:
        raise InvalidUpload("CSV 没有数据行")
    cols = pick_columns(df)
    missing = [name for name in ("voltage", "current", "temperature") if not cols[name]]
    if missing:
        raise InvalidUpload(f"CSV 缺少数值列: {', '.join(missing)}（需要电压、电流、温度）")
    keep = [c for c in (cols["time"], cols["voltage"], cols["current"], cols["temperature"]) if c]
    return df[keep].to_json(), len(df)


async def read_limited(file: UploadFile, limit: int) -> bytes:
    """Read at most limit bytes; reject instead of buffering an oversized upload."""
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise ApiError('FILE_TOO_LARGE', f"文件超过 {limit // (1024 * 1024)} MB 上限")
    return content


# ------------------------------------------
# Graph execution guards
# ------------------------------------------
def graph_config(session_id: str, conversation_id: str) -> dict:
    """Keep graph identity stable while bounding one execution."""
    return {
        'metadata': {'request_id': current.get().request_id} if current.get() else {},
        "configurable": {
            "session_id": session_id,
            "thread_id": conversation_id,
        },
        "recursion_limit": int(os.getenv("GRAPH_RECURSION_LIMIT", "40")),
    }


def conversation_lock(conversation_id: str):
    """Serialize graph runs per conversation; concurrent writes to one thread
    were the cause of the old mixed-up memory (HTTP 400) bug."""
    if services.redis_client is None:
        raise InfraUnavailable("redis: not connected, conversation lock unavailable")
    return services.redis_client.lock(
        f"lock:conversation:{conversation_id}",
        timeout=int(os.getenv("GRAPH_LOCK_TIMEOUT", "300")),
        blocking_timeout=int(os.getenv("GRAPH_LOCK_WAIT", "5")),
    )


@contextmanager
def held_conversation_lock(conversation_id: str):
    """Acquire the conversation lock or raise ConversationBusy / InfraUnavailable."""
    lock = conversation_lock(conversation_id)
    try:
        acquired = lock.acquire()
    except redis.RedisError as exc:
        raise InfraUnavailable(f"redis lock: {exc}") from exc
    if not acquired:
        raise ConversationBusy(conversation_id)
    emit('lock.acquired')
    try:
        yield
    finally:
        try:
            lock.release()
        except redis.RedisError as exc:
            # The lock expires by itself after GRAPH_LOCK_TIMEOUT.
            emit('lock.release_failed', logging.WARNING, component='redis')


# ------------------------------------------
# Workflows
# ------------------------------------------
def create_workflow_from_chunks(session_id: str, chunks: list[str]):
    docs = build_documents(chunks)
    started = time.perf_counter()
    store, collection_name, reused = build_vectorstore(docs, services.embeddings, EMBEDDING_MODEL, CHROMA_PERSIST_DIR)
    emit('index.built', chunks=len(docs), reused=reused, duration_ms=round((time.perf_counter()-started)*1000, 2))
    retriever = HybridRetriever(docs, vectorstore=store, reranker=services.reranker)
    workflow = build_diagnosis_graph(
        retriever=retriever,
        llm=services.llm,
        json_llm=services.json_llm,
        load_data=load_data,
        has_data=has_data,
        model=services.tf_gdc,
        device=services.device,
        checkpointer=services.checkpointer,
    )
    workflow.retriever = retriever
    workflow.collection_name = collection_name
    return workflow


# 同一进程并发首次建库时，不能让另一个请求把写到一半的 Chroma 集合当作过期索引。
_build_lock = threading.RLock()


def prepare_manual(session_id: str, owner: str, chunks: list[str] | None = None):
    with _build_lock:
        source = 'custom'
        if chunks is None:
            if find_workflow(session_id) is not None:
                return 'existing'
            source = 'builtin'
            text = BUILTIN_MANUAL.read_text(encoding='utf-8')
            chunks = split_manual_text(text, strategy='entry')
            if not chunks:
                raise InfraUnavailable('empty built-in manual')
        workflow = create_workflow_from_chunks(session_id, chunks)
        # Save first: the cache must never publish a workflow that cannot be restored.
        services.memory_store.save_agent_session(session_id, workflow.collection_name, chunks, owner=owner)
        user_workflows.put(session_id, workflow)
        return source


def restore_workflow(session_id: str):
    """Rebuild a session workflow from PostgreSQL metadata after process restart.
    Returns None only when the session was never built; storage errors raise."""
    metadata = services.memory_store.get_agent_session(session_id)
    if not metadata:
        return None
    workflow = create_workflow_from_chunks(session_id, metadata["chunks"])
    user_workflows.put(session_id, workflow)
    return workflow


def find_workflow(session_id: str):
    try:
        cached = user_workflows.get(session_id)
        if run := current.get():
            run.values['cache_hit'] = cached is not None
        emit('cache.lookup', cache_hit=cached is not None)
        if cached is not None:
            return cached
        with _build_lock:
            return user_workflows.get(session_id) or restore_workflow(session_id)
    except InfraUnavailable:
        raise
    except Exception as exc:
        raise InfraUnavailable(f"workflow restore: {exc}") from exc


def restore_memory_messages(items: list[dict]) -> list[BaseMessage]:
    """Rebuild chat history from short/long-term memory when the checkpoint is empty."""
    restored = []
    for item in items:
        role, content = item.get("role", "user"), item.get("content", "")
        if role == "assistant":
            restored.append(AIMessage(content=content))
        elif role == "user":
            restored.append(HumanMessage(content=content))
    return restored


def persist_conversation(conversation_id: str, query: str, answer: str, risk_level: str) -> None:
    try:
        services.memory_store.append_message(conversation_id, "user", query)
        services.memory_store.append_message(conversation_id, "assistant", answer)
        services.memory_store.save_diagnosis(conversation_id, query, answer, risk_level=risk_level)
    except Exception as exc:
        raise InfraUnavailable(f"memory persistence: {exc}") from exc


STATUS_LABELS = {
    "planner": "Planner Agent",
    "data_analyst": "Data Analyst Agent",
    "retrieval": "Retrieval Agent",
    "safety": "Safety Agent",
    "diagnosis": "Diagnosis Agent",
    "reviewer": "Reviewer Agent",
    "finalize": "Final Response",
}


def status_text(node: str, update: dict) -> str:
    """One readable progress line per agent, built from that agent's trace entry."""
    entry = (update.get("trace") or [{}])[-1]
    label = STATUS_LABELS.get(node, node)
    if node == "planner":
        plan = entry.get("plan", {})
        flags = [name for key, name in (("need_data", "时序分析"), ("need_retrieval", "知识检索"),
                                        ("need_safety", "安全评估")) if plan.get(key)]
        route = plan.get("route", "full")
        if route == "direct":
            return f"{label}：简单问题，直接回复"
        if route == "clarify":
            return f"{label}：信息不足，先向用户追问"
        level = {"complex": "复杂问题", "standard": "常规问题"}.get(plan.get("complexity"), "")
        return f"{label}：{level + '，' if level else ''}本轮调用 {'、'.join(flags) or '无专家'}"
    if entry.get("skipped"):
        return f"{label}：本轮跳过"
    if node == "data_analyst":
        entries = entry.get("entries") or []
        return f"{label}：数据判定 {entry.get('status')}" + (f"，对应条目 {', '.join(entries)}" if entries else "")
    if node == "retrieval":
        if entry.get("supplementary"):
            requester = STATUS_LABELS.get(entry.get("requested_by"), entry.get("requested_by"))
            found = ", ".join(str(e) for e in entry.get("entries", [])) or "无新条目"
            return f"{label}：按 {requester} 申请补充检索「{entry.get('search_query')}」，新增 {found}"
        if entry.get("no_evidence"):
            return f"{label}：手册中未检索到相关证据"
        return f"{label}：命中条目 {', '.join(str(e) for e in entry.get('entries', []))}"
    if node == "safety":
        required = entry.get("required") or []
        return f"{label}：风险等级 {entry.get('risk_level')}" + (f"，必须执行 {', '.join(required)}" if required else "")
    if node == "diagnosis":
        if entry.get("requested_evidence"):
            return f"{label}：证据不足，申请补充检索「{entry['requested_evidence']}」"
        return f"{label}：生成诊断方案（第 {entry.get('attempt', 0) + 1} 版）"
    if node == "reviewer":
        if entry.get("verdict") == "PASS":
            return f"{label}：审核通过"
        if entry.get("route") == "retrieval":
            return f"{label}：驳回，证据缺失，退回 Retrieval Agent 补充检索"
        return f"{label}：驳回，{len(entry.get('issues', []))} 项需修正"
    return f"{label}：输出最终方案"


def run_diagnosis(workflow, session_id: str, conversation_id: str, query: str, on_update=None,
                  include_probe: bool = False) -> dict:
    """Run one turn under the conversation lock. Synchronous: callers use a worker thread."""
    config = graph_config(session_id, conversation_id)
    started = time.perf_counter()
    node_path = []
    run = current.get()
    with held_conversation_lock(conversation_id), get_usage_metadata_callback() as usage_cb, \
            tracing_context(client=services.tracing_client):
        existing = workflow.get_state(config)
        emit('checkpoint.loaded')
        history = []
        if not existing.values.get("messages"):
            # New checkpoint thread for a known conversation: seed it from Redis / PostgreSQL.
            try:
                history = restore_memory_messages(services.memory_store.recent_messages(conversation_id))
            except Exception as exc:
                raise InfraUnavailable(f"memory read: {exc}") from exc
        inputs = {"query": query, "messages": history + [HumanMessage(content=query)]}

        for event in workflow.stream(inputs, config=config, stream_mode="updates"):
            for node_name, update in event.items():
                node_path.append(node_name)
                text = status_text(node_name, update or {})
                if run:
                    run.span(node_name, ((update or {}).get('trace') or [{}])[-1])
                if on_update is not None:
                    on_update(node_name, text)

        graph_seconds = time.perf_counter() - started
        state = workflow.get_state(config).values
        answer = state.get("final_answer", "")
        # probe_contexts: one retrieval on the raw question, isolating retriever quality
        # from agent behaviour. Evaluation only: it costs a full rerank per request.
        probe_contexts = []
        if include_probe and ENABLE_EVAL_PROBE:
            probe = workflow.retriever.retrieve(query)
            probe_contexts = [doc.page_content for doc in probe.docs]
            if run:
                run.span('probe', {'rag': probe.metrics, 'seconds': probe.metrics['retrieval_total_ms']/1000})
        risk_level = (state.get("safety_report") or {}).get("risk_level", "none")
        persist_conversation(conversation_id, query, answer, risk_level)
        emit('memory.saved')

    tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for model_usage in usage_cb.usage_metadata.values():
        for key in tokens:
            tokens[key] += int(model_usage.get(key, 0) or 0)
    if run:
        run.values.update(tokens, graph_ms=round(graph_seconds * 1000, 3),
                          **safe_fields({'review_attempts': state.get('review_attempts', 0),
                                         'evidence_requests': state.get('evidence_requests', 0),
                                         'risk_level': risk_level}))
    return {
        "status": "success",
        "query": query,
        "conversation_id": conversation_id,
        "diagnosis": answer,
        "contexts": turn_contexts(state),
        "probe_contexts": probe_contexts,
        "plan": state.get("plan", {}),
        "safety": {k: v for k, v in (state.get("safety_report") or {}).items() if k != "actions_text"},
        "review": state.get("review", {}),
        "metrics": {
            "graph_seconds": round(graph_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "node_path": node_path,
            "review_attempts": state.get("review_attempts", 0),
            "evidence_requests": state.get("evidence_requests", 0),
            "route": (state.get("plan") or {}).get("route", "full"),
            "complexity": (state.get("plan") or {}).get("complexity"),
            "risk_level": risk_level,
            "agent_trace": state.get("trace", []),
            **tokens,
        },
    }


# ==========================================
# API
# ==========================================
@app.get("/health", summary="0. 基础设施健康检查")
def health():
    """Live probe of every required dependency. 200 only when all of them work."""
    checks = {}
    try:
        checks["redis"] = "ok" if services.redis_client is not None and services.redis_client.ping() else "unavailable"
    except Exception as exc:
        checks["redis"] = 'unavailable'
    try:
        if services.memory_store is None:
            checks["postgres"] = "unavailable"
        else:
            services.memory_store.check()
            checks["postgres"] = "ok"
    except Exception as exc:
        checks["postgres"] = 'unavailable'
    try:
        if services.checkpoint_pool is None:
            checks["checkpointer"] = "unavailable"
        else:
            with services.checkpoint_pool.connection() as conn:
                conn.execute("SELECT 1")
            checks["checkpointer"] = "ok"
    except Exception as exc:
        checks["checkpointer"] = 'unavailable'
    checks["tf_gdc"] = "ok" if services.tf_gdc is not None else "unavailable"
    checks["embeddings"] = "ok" if services.embeddings is not None else "unavailable"
    checks["reranker"] = "ok" if services.reranker is not None else "unavailable"
    checks["llm"] = "ok" if services.llm is not None else "unavailable"
    healthy = all(value == "ok" for value in checks.values())
    body = {
        "status": "ok" if healthy else "unavailable",
        "checks": checks,
        "config": {
            "checkpointer": type(services.checkpointer).__name__ if services.checkpointer is not None else None,
            "embedding_model": EMBEDDING_MODEL,
            "reranker_model": RERANKER_MODEL,
            "chunk_strategy": os.getenv("CHUNK_STRATEGY", "recursive"),
            "rerank_min_score": os.getenv("RERANK_MIN_SCORE", "0"),
            "chroma_persist_dir": CHROMA_PERSIST_DIR or "memory",
            "graph": "multi_agent",
            "agent_callbacks": os.getenv("ENABLE_AGENT_CALLBACKS", "1") != "0",
            "planner_routing": os.getenv("ENABLE_PLANNER_ROUTING", "1") != "0",
            "workflow_cache": f"{len(user_workflows)}/{user_workflows.capacity}",
            "rate_limit_per_minute": RATE_LIMIT_PER_MINUTE,
            "auth": "api_key" if configured_api_keys() else "not_configured",
        },
    }
    return JSONResponse(body, status_code=200 if healthy else 503)


@app.post('/sessions', summary='使用内置示例手册开始问诊，已有手册则复用')
def start_session(session_id: str | None = Form(None, max_length=100), caller: Caller = Depends(authenticate)):
    if session_id:
        check_owner(session_id, caller)
    else:
        session_id = str(uuid.uuid4())
    try:
        source = prepare_manual(session_id, caller.id)
    except Exception as exc:
        return failure(classify(exc, 'WORKFLOW_BUILD_FAILED'), '手册加载失败，请稍后重试或上传自定义 PDF')
    return {'status': 'success', 'session_id': session_id, 'source': source}


@app.post("/upload_csv", summary="1. 上传电池时序数据")
async def upload_csv(file: UploadFile = File(...), chemistry: str | None = Form(None),
                     session_id: str | None = Form(None, max_length=100),
                     caller: Caller = Depends(authenticate)):
    if session_id:
        await asyncio.to_thread(check_owner, session_id, caller)
    if chemistry and chemistry.upper() not in CHEMISTRIES:
        return failure('INVALID_CHEMISTRY', f"chemistry 只支持 {sorted(CHEMISTRIES)}")
    content = await read_limited(file, MAX_CSV_BYTES)
    try:
        json_str, row_count = await asyncio.to_thread(process_csv_in_background, content)
    except InvalidUpload as exc:
        return failure('INVALID_CSV', str(exc))
    except Exception as exc:
        return failure('CSV_PARSE_FAILED', 'CSV 解析失败，请检查格式和编码')
    session_id = session_id or str(uuid.uuid4())
    try:
        pipe = services.redis_client.pipeline()
        pipe.set(data_key(session_id), json_str, ex=CSV_TTL_SECONDS)
        # The owner outlives the CSV so the manual and conversations stay reachable.
        pipe.set(owner_key(session_id), caller.id)
        if chemistry:
            pipe.set(meta_key(session_id), json.dumps({"chemistry": chemistry.upper()}), ex=CSV_TTL_SECONDS)
        else:
            pipe.delete(meta_key(session_id))
        pipe.execute()
    except redis.RedisError as exc:
        return failure('REDIS_UNAVAILABLE')
    return {
        "status": "success",
        "message": f"挂载成功！共 {row_count} 行数据",
        "ttl_seconds": CSV_TTL_SECONDS,
        "filename": file.filename,
        "session_id": session_id,
    }


@app.post("/build_agent", summary="2. 上传 PDF 手册并组装多智能体")
async def build_agent(file: UploadFile = File(...), session_id: str | None = Form(None, max_length=100),
                      caller: Caller = Depends(authenticate)):
    if session_id:
        await asyncio.to_thread(check_owner, session_id, caller)
    else:
        session_id = str(uuid.uuid4())
    content = await read_limited(file, MAX_PDF_BYTES)
    try:
        text = "".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages)
    except Exception as exc:
        return failure('PDF_PARSE_FAILED', 'PDF 解析失败，请检查文件')
    chunks = split_manual_text(text)
    if not chunks:
        return failure('PDF_PARSE_FAILED', 'PDF 中没有可提取的文本')
    try:
        await asyncio.to_thread(prepare_manual, session_id, caller.id, chunks)
    except Exception as exc:
        return failure(classify(exc, 'WORKFLOW_BUILD_FAILED'), '多智能体构建失败')
    return {"status": "success", "message": "多智能体诊断图与 Hybrid RAG 组装完毕！",
            "session_id": session_id, "source": "custom"}


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)
    conversation_id: str | None = Field(None, max_length=100)
    # Evaluation only; ignored unless ENABLE_EVAL_PROBE=true.
    include_probe: bool = False


def conversation_for(request: QueryRequest, caller: Caller) -> str:
    """Conversation ids are namespaced by caller so two keys cannot share a thread."""
    conversation = f"{caller.id}:{request.conversation_id or request.session_id}"
    if run := current.get():
        run.values['conversation_ref'] = ref(conversation)
    return conversation


def diagnosis_error(exc):
    if isinstance(exc, ConversationBusy):
        return 'CONVERSATION_BUSY'
    run = current.get()
    default = 'DEPENDENCY_UNAVAILABLE' if isinstance(exc, InfraUnavailable) else 'GRAPH_EXECUTION_FAILED'
    return classify(exc, (run.error_code if run else None) or default)


@app.post("/diagnose", summary="3. 发起智能诊断对话")
async def diagnose(request: QueryRequest, caller: Caller = Depends(authenticate)):
    try:
        await asyncio.to_thread(check_owner, request.session_id, caller)
        workflow = await asyncio.to_thread(find_workflow, request.session_id)
        if workflow is None:
            return failure('WORKFLOW_NOT_FOUND', '请先初始化内置手册或上传自定义 PDF')
        conversation_id = conversation_for(request, caller)
        return await asyncio.to_thread(run_diagnosis, workflow, request.session_id, conversation_id,
                                       request.query, None, request.include_probe)
    except ApiError:
        raise
    except Exception as exc:
        return failure(diagnosis_error(exc))


@app.post("/diagnose_stream", summary="3.1 发起智能诊断对话 (SSE 流式)")
async def diagnose_stream(request: QueryRequest, caller: Caller = Depends(authenticate)):
    await asyncio.to_thread(check_owner, request.session_id, caller)
    try:
        workflow = await asyncio.to_thread(find_workflow, request.session_id)
    except InfraUnavailable as exc:
        return failure(diagnosis_error(exc))
    if workflow is None:
        return failure('WORKFLOW_NOT_FOUND', '请先初始化内置手册或上传自定义 PDF')
    conversation_id = conversation_for(request, caller)
    run = current.get()

    def sse(payload: dict) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def event_generator():
        # Stage 1: one status event per agent while the graph runs in a worker thread.
        # Stage 2: the reviewed answer, chunked like a typewriter.
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        done = object()

        def on_update(_node: str, text: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, text)

        def worker():
            try:
                return run_diagnosis(workflow, request.session_id, conversation_id, request.query, on_update)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, done)

        task = asyncio.create_task(asyncio.to_thread(worker))
        try:
            while (item := await queue.get()) is not done:
                if run:
                    run.values.setdefault('first_status_ms', run.elapsed())
                yield sse({"type": "status", "content": item})
            result = await task
        except (asyncio.CancelledError, GeneratorExit):
            # 已提交给线程池的推理可能继续，断连后也要收取任务异常。
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
            raise
        except Exception as exc:
            body = error_body(diagnosis_error(exc))
            yield sse({'type': 'error', 'content': body['message'], **body})
            return

        answer = result["diagnosis"]
        chunk_size = 3
        for i in range(0, len(answer), chunk_size):
            if i == 0 and run:
                run.values['first_token_ms'] = run.elapsed()
            yield sse({"type": "token", "content": answer[i:i + chunk_size]})
            await asyncio.sleep(0.02)
        if run:
            run.done = True
        yield sse({"type": "done", "metrics": {k: v for k, v in result["metrics"].items() if k != "agent_trace"}})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
