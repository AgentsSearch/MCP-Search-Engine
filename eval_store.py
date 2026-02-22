# eval_store.py
import sqlite3, json, time
from typing import Any, Optional

DB_PATH = "eval_store.sqlite"

def _conn():
    c = sqlite3.connect(DB_PATH)
    c.execute("PRAGMA journal_mode=WAL;")
    return c

def init_db():
    with _conn() as db:
        db.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
          kind TEXT NOT NULL,          -- 'server_desc' or 'query'
          key TEXT NOT NULL,           -- server_id or query text
          model TEXT NOT NULL,
          vec_json TEXT NOT NULL,
          updated_at REAL NOT NULL,
          PRIMARY KEY(kind, key, model)
        )""")
        db.execute("""
        CREATE TABLE IF NOT EXISTS runs (
          query TEXT NOT NULL,
          server_id TEXT NOT NULL,
          chat_model TEXT NOT NULL,
          eval_model TEXT NOT NULL,
          answer TEXT,
          trace_json TEXT,
          output_score REAL,
          trace_score REAL,
          output_reason TEXT,
          trace_reason TEXT,
          tool_calls INTEGER,
          created_at REAL NOT NULL,
          PRIMARY KEY(query, server_id, chat_model, eval_model)
        )""")
        db.execute("""
        CREATE TABLE IF NOT EXISTS belief (
          server_id TEXT PRIMARY KEY,
          n INTEGER NOT NULL,
          ema REAL NOT NULL,
          updated_at REAL NOT NULL
        )""")

def get_embedding(kind: str, key: str, model: str) -> Optional[list[float]]:
    with _conn() as db:
        row = db.execute(
            "SELECT vec_json FROM embeddings WHERE kind=? AND key=? AND model=?",
            (kind, key, model),
        ).fetchone()
    return json.loads(row[0]) if row else None

def put_embedding(kind: str, key: str, model: str, vec: list[float]):
    with _conn() as db:
        db.execute(
            "INSERT OR REPLACE INTO embeddings(kind,key,model,vec_json,updated_at) VALUES(?,?,?,?,?)",
            (kind, key, model, json.dumps(vec), time.time()),
        )

def get_run(query: str, server_id: str, chat_model: str, eval_model: str) -> Optional[dict[str, Any]]:
    with _conn() as db:
        row = db.execute("""
          SELECT answer, trace_json, output_score, trace_score, output_reason, trace_reason, tool_calls
          FROM runs WHERE query=? AND server_id=? AND chat_model=? AND eval_model=?
        """, (query, server_id, chat_model, eval_model)).fetchone()
    if not row:
        return None
    answer, trace_json, out_s, tr_s, out_r, tr_r, tool_calls = row
    return {
        "answer": answer,
        "trace": json.loads(trace_json) if trace_json else None,
        "output_score": out_s,
        "trace_score": tr_s,
        "output_reason": out_r,
        "trace_reason": tr_r,
        "tool_calls": tool_calls,
    }

def put_run(query: str, server_id: str, chat_model: str, eval_model: str, rec: dict[str, Any]):
    with _conn() as db:
        db.execute("""
          INSERT OR REPLACE INTO runs(
            query, server_id, chat_model, eval_model,
            answer, trace_json, output_score, trace_score,
            output_reason, trace_reason, tool_calls, created_at
          ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            query, server_id, chat_model, eval_model,
            rec.get("answer"),
            json.dumps(rec.get("trace"), ensure_ascii=False),
            float(rec.get("output_score", 0.0)),
            float(rec.get("trace_score", 0.0)),
            rec.get("output_reason",""),
            rec.get("trace_reason",""),
            int(rec.get("tool_calls", 0)),
            time.time(),
        ))

def get_belief(server_id: str) -> tuple[int, float]:
    with _conn() as db:
        row = db.execute("SELECT n, ema FROM belief WHERE server_id=?", (server_id,)).fetchone()
    return (row[0], row[1]) if row else (0, 0.5)

def update_belief(server_id: str, value_0_1: float, alpha: float = 0.2):
    n, ema = get_belief(server_id)
    ema = (1 - alpha) * ema + alpha * float(value_0_1)
    n += 1
    with _conn() as db:
        db.execute(
            "INSERT OR REPLACE INTO belief(server_id,n,ema,updated_at) VALUES(?,?,?,?)",
            (server_id, n, ema, time.time()),
        )