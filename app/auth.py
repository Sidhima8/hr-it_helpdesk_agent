"""Authentication, session management, user account settings, and per-user chat history."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import psycopg
from fastapi import HTTPException, Request, Response
from psycopg.rows import dict_row

from app.config import get_settings

SESSION_COOKIE_NAME = "helpdesk_session"
SESSION_TTL_DAYS = 7

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_RE = re.compile(r"^[0-9+\-()\s]{7,24}$")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id BIGSERIAL PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    phone TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    theme TEXT NOT NULL DEFAULT 'light' CHECK (theme IN ('light', 'dark')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS user_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions (user_id);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_updated ON chat_sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'text',
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages (session_id, id ASC);
"""


def _conn() -> psycopg.Connection[Any]:
    return psycopg.connect(get_settings().database_url, row_factory=dict_row)


# ---- Strong password hashing (stdlib scrypt, salted, constant-time verify) ----

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    n, r, p = 2**14, 8, 1
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return "scrypt${n}${r}${p}${salt}${dk}".format(
        n=n,
        r=r,
        p=p,
        salt=base64.b64encode(salt).decode("ascii"),
        dk=base64.b64encode(derived).decode("ascii"),
    )


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, n_s, r_s, p_s, salt_b64, dk_b64 = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(dk_b64)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def validate_password_strength(password: str) -> None:
    if len(password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters long.")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise HTTPException(status_code=400, detail="Password must include at least one letter and one number.")


def _public_user(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "phone": row["phone"],
        "theme": row["theme"],
        "created_at": str(row["created_at"]),
    }


def ensure_auth_schema_and_seed() -> None:
    """Create auth/history tables if missing and seed the demo account securely from env."""
    demo_username = os.getenv("DEMO_USERNAME", "demo_user").strip()
    demo_email = os.getenv("DEMO_EMAIL", "demo@example.com").strip().lower()
    demo_password = os.getenv("DEMO_PASSWORD", "Demo@12345")
    demo_phone = os.getenv("DEMO_PHONE", "+91-90000-00001").strip()

    with _conn() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
        cur.execute(
            "SELECT id FROM users WHERE username = %s OR email = %s",
            (demo_username, demo_email),
        )
        if cur.fetchone() is None:
            pw_hash = hash_password(demo_password)
            cur.execute(
                """
                INSERT INTO users (username, email, phone, password_hash, theme)
                VALUES (%s, %s, %s, %s, 'light')
                ON CONFLICT DO NOTHING
                """,
                (demo_username, demo_email, demo_phone, pw_hash),
            )
        conn.commit()


# ---- User Registration & Login ----

def register_user(username: str, email: str, password: str, phone: str = "") -> dict[str, Any]:
    uname = (username or "").strip()
    mail = (email or "").strip().lower()
    ph = (phone or "").strip()

    if not USERNAME_RE.match(uname):
        raise HTTPException(
            status_code=400,
            detail="Username must be 3-32 characters (letters, numbers, _, ., -).",
        )
    if not EMAIL_RE.match(mail):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if ph and not PHONE_RE.match(ph):
        raise HTTPException(status_code=400, detail="Please enter a valid phone number.")
    validate_password_strength(password)

    pw_hash = hash_password(password)
    with _conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(%s)", (uname,))
        if cur.fetchone():
            raise HTTPException(status_code=409, detail="Username is already taken.")
        cur.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(%s)", (mail,))
        if cur.fetchone():
            raise HTTPException(status_code=409, detail="Email is already registered.")
        cur.execute(
            """
            INSERT INTO users (username, email, phone, password_hash, theme)
            VALUES (%s, %s, %s, %s, 'light')
            RETURNING id, username, email, phone, theme, created_at
            """,
            (uname, mail, ph, pw_hash),
        )
        row = cur.fetchone()
        conn.commit()
    return _public_user(row)


def authenticate_user(identifier: str, password: str) -> dict[str, Any]:
    ident = (identifier or "").strip()
    if not ident or not password:
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")

    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, username, email, phone, password_hash, theme, created_at
            FROM users
            WHERE LOWER(username) = LOWER(%s) OR LOWER(email) = LOWER(%s)
            """,
            (ident, ident),
        )
        row = cur.fetchone()
    if not row or not verify_password(password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")
    return _public_user(row)


# ---- Session Cookies ----

def create_session(user_id: int, response: Response) -> str:
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_token(raw_token)
    expires_at = datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)

    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM user_sessions WHERE expires_at < NOW()",
        )
        cur.execute(
            """
            INSERT INTO user_sessions (token_hash, user_id, expires_at)
            VALUES (%s, %s, %s)
            """,
            (token_hash, user_id, expires_at),
        )
        conn.commit()

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=os.getenv("COOKIE_SECURE", "false").lower() == "true",
        max_age=SESSION_TTL_DAYS * 86400,
        path="/",
    )
    return raw_token


def delete_session(request: Request, response: Response) -> None:
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_token:
        with _conn() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM user_sessions WHERE token_hash = %s", (_hash_token(raw_token),))
            conn.commit()
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def get_optional_user(request: Request) -> dict[str, Any] | None:
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if not raw_token:
        return None
    token_hash = _hash_token(raw_token)
    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT u.id, u.username, u.email, u.phone, u.theme, u.created_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = %s AND s.expires_at > NOW()
            """,
            (token_hash,),
        )
        row = cur.fetchone()
    return _public_user(row) if row else None


def require_user(request: Request) -> dict[str, Any]:
    user = get_optional_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    return user


# ---- Account Settings ----

def update_user_profile(user_id: int, username: str, email: str, phone: str) -> dict[str, Any]:
    uname = (username or "").strip()
    mail = (email or "").strip().lower()
    ph = (phone or "").strip()

    if not USERNAME_RE.match(uname):
        raise HTTPException(status_code=400, detail="Username must be 3-32 characters (letters, numbers, _, ., -).")
    if not EMAIL_RE.match(mail):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if ph and not PHONE_RE.match(ph):
        raise HTTPException(status_code=400, detail="Please enter a valid phone number.")

    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(%s) AND id <> %s",
            (uname, user_id),
        )
        if cur.fetchone():
            raise HTTPException(status_code=409, detail="Username is already taken.")
        cur.execute(
            "SELECT id FROM users WHERE LOWER(email) = LOWER(%s) AND id <> %s",
            (mail, user_id),
        )
        if cur.fetchone():
            raise HTTPException(status_code=409, detail="Email is already registered.")
        cur.execute(
            """
            UPDATE users
            SET username = %s, email = %s, phone = %s, updated_at = NOW()
            WHERE id = %s
            RETURNING id, username, email, phone, theme, created_at
            """,
            (uname, mail, ph, user_id),
        )
        row = cur.fetchone()
        conn.commit()
    return _public_user(row)


def change_user_password(user_id: int, current_password: str, new_password: str) -> None:
    validate_password_strength(new_password)
    with _conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT password_hash FROM users WHERE id = %s", (user_id,))
        row = cur.fetchone()
        if not row or not verify_password(current_password, row["password_hash"]):
            raise HTTPException(status_code=400, detail="Current password is incorrect.")
        new_hash = hash_password(new_password)
        cur.execute(
            "UPDATE users SET password_hash = %s, updated_at = NOW() WHERE id = %s",
            (new_hash, user_id),
        )
        conn.commit()


def update_user_theme(user_id: int, theme: str) -> dict[str, Any]:
    val = (theme or "").strip().lower()
    if val not in {"light", "dark"}:
        raise HTTPException(status_code=400, detail="Theme must be 'light' or 'dark'.")
    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE users SET theme = %s, updated_at = NOW()
            WHERE id = %s
            RETURNING id, username, email, phone, theme, created_at
            """,
            (val, user_id),
        )
        row = cur.fetchone()
        conn.commit()
    return _public_user(row)


# ---- Per-User Chat History ----

def create_chat_session(user_id: int, title: str = "New conversation") -> dict[str, Any]:
    sid = str(uuid.uuid4())
    clean_title = (title or "New conversation").strip()[:72] or "New conversation"
    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chat_sessions (id, user_id, title)
            VALUES (%s, %s, %s)
            RETURNING id, title, created_at, updated_at
            """,
            (sid, user_id, clean_title),
        )
        row = cur.fetchone()
        conn.commit()
    return {
        "id": row["id"],
        "title": row["title"],
        "message_count": 0,
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def list_chat_sessions(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                s.id,
                s.title,
                s.created_at,
                s.updated_at,
                COUNT(m.id)::INT AS message_count
            FROM chat_sessions s
            LEFT JOIN chat_messages m ON m.session_id = s.id AND m.user_id = %s
            WHERE s.user_id = %s
            GROUP BY s.id
            ORDER BY s.updated_at DESC
            LIMIT %s
            """,
            (user_id, user_id, limit),
        )
        rows = cur.fetchall()
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "message_count": r["message_count"],
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]


def get_chat_session_with_messages(user_id: int, session_id: str) -> dict[str, Any]:
    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, title, created_at, updated_at FROM chat_sessions WHERE id = %s AND user_id = %s",
            (session_id, user_id),
        )
        session = cur.fetchone()
        if not session:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        cur.execute(
            """
            SELECT id, role, content, channel, metadata_json, created_at
            FROM chat_messages
            WHERE session_id = %s AND user_id = %s
            ORDER BY id ASC
            """,
            (session_id, user_id),
        )
        messages = cur.fetchall()
    return {
        "id": session["id"],
        "title": session["title"],
        "created_at": str(session["created_at"]),
        "updated_at": str(session["updated_at"]),
        "messages": [
            {
                "id": m["id"],
                "role": m["role"],
                "content": m["content"],
                "channel": m["channel"],
                "metadata": m["metadata_json"] or {},
                "created_at": str(m["created_at"]),
            }
            for m in messages
        ],
    }


def delete_chat_session(user_id: int, session_id: str) -> None:
    with _conn() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chat_sessions WHERE id = %s AND user_id = %s RETURNING id",
            (session_id, user_id),
        )
        deleted = cur.fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")


def ensure_session_and_append_turn(
    user_id: int,
    session_id: str | None,
    user_message: str,
    assistant_result: dict[str, Any],
    channel: str = "text",
) -> str:
    """Ensure a user-owned chat session exists and persist both user & assistant messages."""
    title_seed = " ".join((user_message or "").split())[:68] or "New conversation"
    metadata = {
        "route": assistant_result.get("route"),
        "answerable": assistant_result.get("answerable"),
        "guardrails": assistant_result.get("guardrails"),
        "sources": assistant_result.get("sources"),
        "suggested_questions": assistant_result.get("suggested_questions"),
        "llm_used": assistant_result.get("llm_used"),
        "mcp_calls": assistant_result.get("mcp_calls"),
        "ticket_created": assistant_result.get("ticket_created"),
    }
    safe_channel = "voice" if channel == "voice" else "text"

    with _conn() as conn, conn.cursor() as cur:
        resolved_id = session_id
        if resolved_id:
            cur.execute(
                "SELECT id, title FROM chat_sessions WHERE id = %s AND user_id = %s",
                (resolved_id, user_id),
            )
            existing = cur.fetchone()
            if not existing:
                resolved_id = None
            elif existing["title"] == "New conversation":
                cur.execute(
                    "UPDATE chat_sessions SET title = %s, updated_at = NOW() WHERE id = %s",
                    (title_seed, resolved_id),
                )
        if not resolved_id:
            resolved_id = str(uuid.uuid4())
            cur.execute(
                "INSERT INTO chat_sessions (id, user_id, title) VALUES (%s, %s, %s)",
                (resolved_id, user_id, title_seed),
            )

        cur.execute(
            """
            INSERT INTO chat_messages (session_id, user_id, role, content, channel, metadata_json)
            VALUES (%s, %s, 'user', %s, %s, '{}'::jsonb)
            """,
            (resolved_id, user_id, user_message, safe_channel),
        )
        cur.execute(
            """
            INSERT INTO chat_messages (session_id, user_id, role, content, channel, metadata_json)
            VALUES (%s, %s, 'assistant', %s, %s, %s::jsonb)
            """,
            (
                resolved_id,
                user_id,
                assistant_result.get("answer", ""),
                safe_channel,
                json.dumps(metadata),
            ),
        )
        cur.execute(
            "UPDATE chat_sessions SET updated_at = NOW() WHERE id = %s AND user_id = %s",
            (resolved_id, user_id),
        )
        conn.commit()
    return resolved_id
