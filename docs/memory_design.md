# Memory Design

## Responsibilities

| Store | Holds | Lifetime |
|---|---|---|
| LangGraph PostgresSaver | graph state per `thread_id`: messages, plan, evidence, review | durable, survives restart |
| Redis | recent-turn window, uploaded CSV, chemistry, conversation lock | TTL (24 h messages, 1 h CSV) |
| PostgreSQL tables | every message (`conversation_messages`), diagnosis with risk level (`diagnostic_records`), manual chunks to rebuild a session (`agent_sessions`) | durable |
| Chroma | repair-manual vectors, reused by content hash | durable; not user memory |

Short-term memory is the checkpointed `messages` list of the thread (the
agents read the last 6 messages) plus the Redis window. Long-term memory is
the PostgreSQL tables.

## Conversation identifiers

- `session_id`: one uploaded CSV and one built manual index.
- `conversation_id`: one multi-turn conversation; defaults to `session_id`.
- `thread_id`: the LangGraph checkpoint key; always equal to `conversation_id`.

## Turn lifecycle

1. Acquire the Redis lock `lock:conversation:{id}`; a second request for the
   same conversation gets 409.
2. If the checkpoint thread is empty (new thread for a known conversation),
   seed `messages` from Redis; when the Redis window has expired, load it from
   PostgreSQL and warm Redis again.
3. Run the graph. The planner resets every per-turn field, so the previous
   turn's evidence and retry count never leak into this one.
4. Write the question and answer to PostgreSQL, then to Redis, and the
   diagnosis record with the Safety agent's risk level.

## No fallbacks

Every component is required. `api_main.startup()` runs in the FastAPI lifespan
and raises `InfraUnavailable` when Redis, PostgreSQL, the PostgresSaver
checkpointer (on a psycopg connection pool), the LLM key, TF-GDC weights, the
embedding model or the reranker is missing, so uvicorn never starts half
configured. At runtime a storage error during a turn returns 503 instead of
continuing without memory or without the lock.

`GET /health` probes Redis, PostgreSQL and the checkpointer pool live and
returns 503 unless every check is `ok`.