"""Standalone MCP server exposing safe, parameterized Postgres tools for HR/IT helpdesk."""

from __future__ import annotations

import os
import re
from typing import Any

import psycopg
from mcp.server.fastmcp import FastMCP
from psycopg.rows import dict_row

MCP_HOST = os.getenv("MCP_SERVER_HOST", "0.0.0.0")
MCP_PORT = int(os.getenv("MCP_SERVER_PORT", "8001"))
DATABASE_URL = os.getenv(
    "MCP_DATABASE_URL",
    os.getenv(
        "DATABASE_URL",
        "postgresql://helpdesk_admin:change_me_in_prod@localhost:5432/helpdesk",
    ),
)

EMPLOYEE_ID_RE = re.compile(r"^E\d{3,6}$")
TICKET_ID_RE = re.compile(r"^TKT-\d{3,8}$")

mcp = FastMCP(
    "hr-it-helpdesk-postgres-mcp",
    host=MCP_HOST,
    port=MCP_PORT,
    streamable_http_path="/mcp",
)


def _normalize_employee_id(employee_id: str) -> str:
    emp_id = employee_id.strip().upper()
    if not EMPLOYEE_ID_RE.match(emp_id):
        raise ValueError(f"Invalid employee_id format '{employee_id}'. Expected format like E102.")
    return emp_id


def _get_conn() -> psycopg.Connection[Any]:
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


@mcp.tool()
def get_leave_balance(employee_id: str, year: int = 2026) -> dict[str, Any]:
    """Fetch an employee's annual, sick, and casual leave entitlement, used, and remaining days."""
    emp_id = _normalize_employee_id(employee_id)
    if year < 2020 or year > 2100:
        return {"error": f"Invalid year: {year}"}

    sql = """
        SELECT
            e.employee_id,
            e.full_name,
            e.department,
            lb.year,
            lb.annual_total,
            lb.annual_used,
            (lb.annual_total - lb.annual_used) AS annual_remaining,
            lb.sick_total,
            lb.sick_used,
            (lb.sick_total - lb.sick_used) AS sick_remaining,
            lb.casual_total,
            lb.casual_used,
            (lb.casual_total - lb.casual_used) AS casual_remaining
        FROM employees e
        JOIN leave_balances lb ON lb.employee_id = e.employee_id
        WHERE e.employee_id = %s AND lb.year = %s
    """
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, (emp_id, year))
        row = cur.fetchone()
    if not row:
        return {"found": False, "message": f"No leave balance found for {emp_id} in {year}."}
    return {"found": True, **dict(row)}


@mcp.tool()
def search_employee_by_name(name_query: str) -> dict[str, Any]:
    """Find employees in Postgres by partial first/last name (parameterized ILIKE, no raw SQL)."""
    cleaned = re.sub(r"[^A-Za-z\s'-]", "", (name_query or "")).strip()[:60]
    if len(cleaned) < 2:
        return {"found": False, "matches": [], "message": "Please provide at least 2 letters of the employee name."}

    sql = """
        SELECT employee_id, full_name, department, job_title, location
        FROM employees
        WHERE full_name ILIKE %s
        ORDER BY full_name
        LIMIT 5
    """
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, (f"%{cleaned}%",))
        rows = cur.fetchall()
    return {
        "found": len(rows) > 0,
        "matches": [dict(r) for r in rows],
    }


@mcp.tool()
def get_employee_profile(employee_id: str) -> dict[str, Any]:
    """Fetch an employee's basic directory profile (role, department, location, manager, hire date)."""
    emp_id = _normalize_employee_id(employee_id)
    sql = """
        SELECT
            employee_id,
            full_name,
            department,
            job_title,
            location,
            manager_id,
            work_email,
            phone,
            hire_date::TEXT AS hire_date,
            employment_status
        FROM employees
        WHERE employee_id = %s
    """
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, (emp_id,))
        row = cur.fetchone()
    if not row:
        return {"found": False, "message": f"No employee record found for {emp_id}."}
    return {"found": True, **dict(row)}


@mcp.tool()
def get_it_assets(employee_id: str) -> dict[str, Any]:
    """List IT hardware and security assets currently assigned to an employee."""
    emp_id = _normalize_employee_id(employee_id)
    sql = """
        SELECT
            asset_tag,
            asset_type,
            model,
            serial_number,
            assigned_date::TEXT AS assigned_date,
            status
        FROM it_assets
        WHERE employee_id = %s
        ORDER BY assigned_date DESC
    """
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, (emp_id,))
        rows = cur.fetchall()
    return {
        "found": len(rows) > 0,
        "employee_id": emp_id,
        "assets": [dict(r) for r in rows],
    }


@mcp.tool()
def list_tickets(employee_id: str | None = None, ticket_id: str | None = None) -> dict[str, Any]:
    """Look up HR/IT helpdesk tickets by ticket ID, by employee ID, or list the latest 10 tickets."""
    with _get_conn() as conn, conn.cursor() as cur:
        if ticket_id:
            tid = ticket_id.strip().upper()
            if not TICKET_ID_RE.match(tid):
                return {"found": False, "message": f"Invalid ticket ID format '{ticket_id}'."}
            cur.execute(
                """
                SELECT ticket_id, employee_id, category, priority, subject, description,
                       status, created_channel, created_at::TEXT AS created_at
                FROM tickets WHERE ticket_id = %s
                """,
                (tid,),
            )
            rows = cur.fetchall()
        elif employee_id:
            emp_id = _normalize_employee_id(employee_id)
            cur.execute(
                """
                SELECT ticket_id, employee_id, category, priority, subject, description,
                       status, created_channel, created_at::TEXT AS created_at
                FROM tickets WHERE employee_id = %s
                ORDER BY created_at DESC LIMIT 20
                """,
                (emp_id,),
            )
            rows = cur.fetchall()
        else:
            cur.execute(
                """
                SELECT ticket_id, employee_id, category, priority, subject, description,
                       status, created_channel, created_at::TEXT AS created_at
                FROM tickets
                ORDER BY created_at DESC LIMIT 10
                """
            )
            rows = cur.fetchall()

    return {"found": len(rows) > 0, "tickets": [dict(r) for r in rows]}


@mcp.tool()
def create_ticket(
    category: str,
    subject: str,
    description: str,
    employee_id: str | None = None,
    priority: str = "Medium",
    channel: str = "text",
) -> dict[str, Any]:
    """Create a new HR or IT helpdesk ticket in Postgres (bonus mock ticketing tool)."""
    cat = category.strip().upper()
    if cat not in {"HR", "IT"}:
        raise ValueError("category must be 'HR' or 'IT'.")

    prio = priority.strip().capitalize()
    if prio not in {"Low", "Medium", "High", "Critical"}:
        prio = "Medium"

    emp_id = _normalize_employee_id(employee_id) if employee_id else None
    clean_subject = subject.strip()[:140]
    clean_desc = description.strip()[:1000]
    if not clean_subject:
        raise ValueError("subject cannot be empty.")

    safe_channel = "voice" if channel.strip().lower() == "voice" else "text"

    sql = """
        INSERT INTO tickets (ticket_id, employee_id, category, priority, subject, description, status, created_channel)
        VALUES ('TKT-' || nextval('ticket_num_seq')::TEXT, %s, %s, %s, %s, %s, 'Open', %s)
        RETURNING ticket_id, employee_id, category, priority, subject, status, created_channel, created_at::TEXT AS created_at
    """
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, (emp_id, cat, prio, clean_subject, clean_desc, safe_channel))
        row = cur.fetchone()
        conn.commit()
    return {"created": True, **dict(row)}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
