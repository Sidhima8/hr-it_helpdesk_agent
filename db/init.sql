-- Enable pgvector extension for RAG embeddings
CREATE EXTENSION IF NOT EXISTS vector;

-- HR & IT policy document chunks (1536 dims matches OpenAI text-embedding-3-small)
CREATE TABLE IF NOT EXISTS policy_chunks (
    id BIGSERIAL PRIMARY KEY,
    doc_name TEXT NOT NULL,
    doc_title TEXT NOT NULL,
    section TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('HR', 'IT')),
    content TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_doc_name ON policy_chunks (doc_name);
CREATE INDEX IF NOT EXISTS idx_policy_chunks_category ON policy_chunks (category);
-- Cosine distance index (ivfflat works cleanly once rows are inserted; exact scan is fast for small corpora)

-- Employees directory (note: email/phone/ssn_last4 are sensitive PII — guardrails redact PII on output)
CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    department TEXT NOT NULL,
    job_title TEXT NOT NULL,
    location TEXT NOT NULL,
    manager_id TEXT REFERENCES employees(employee_id),
    work_email TEXT NOT NULL,
    phone TEXT NOT NULL,
    hire_date DATE NOT NULL,
    employment_status TEXT NOT NULL DEFAULT 'Active'
);

-- Leave balances per employee per calendar year
CREATE TABLE IF NOT EXISTS leave_balances (
    id BIGSERIAL PRIMARY KEY,
    employee_id TEXT NOT NULL REFERENCES employees(employee_id) ON DELETE CASCADE,
    year INT NOT NULL,
    annual_total INT NOT NULL,
    annual_used INT NOT NULL,
    sick_total INT NOT NULL,
    sick_used INT NOT NULL,
    casual_total INT NOT NULL,
    casual_used INT NOT NULL,
    UNIQUE (employee_id, year)
);

-- IT hardware/software assets assigned to employees
CREATE TABLE IF NOT EXISTS it_assets (
    asset_tag TEXT PRIMARY KEY,
    employee_id TEXT REFERENCES employees(employee_id) ON DELETE SET NULL,
    asset_type TEXT NOT NULL,
    model TEXT NOT NULL,
    serial_number TEXT NOT NULL,
    assigned_date DATE NOT NULL,
    status TEXT NOT NULL DEFAULT 'Assigned'
);

-- Helpdesk tickets (supports bonus create_ticket tool)
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    employee_id TEXT,
    category TEXT NOT NULL CHECK (category IN ('HR', 'IT')),
    priority TEXT NOT NULL CHECK (priority IN ('Low', 'Medium', 'High', 'Critical')) DEFAULT 'Medium',
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Open',
    created_channel TEXT NOT NULL DEFAULT 'text',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE SEQUENCE IF NOT EXISTS ticket_num_seq START 1003;

-- Authenticated user accounts, sessions, and per-user persistent chat history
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

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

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

-- Seed Employees
INSERT INTO employees (employee_id, full_name, department, job_title, location, manager_id, work_email, phone, hire_date, employment_status)
VALUES
    ('E101', 'Aarav Mehta', 'Engineering', 'Senior Software Engineer', 'Bengaluru', NULL, 'aarav.mehta@acme-corp.example', '+91-98765-43210', '2022-03-14', 'Active'),
    ('E102', 'Priya Nair', 'Product', 'Product Manager', 'Mumbai', 'E101', 'priya.nair@acme-corp.example', '+91-98201-55443', '2023-07-01', 'Active'),
    ('E103', 'Rohan Kapoor', 'People Operations', 'HR Business Partner', 'Delhi', NULL, 'rohan.kapoor@acme-corp.example', '+91-99100-77889', '2021-11-22', 'Active'),
    ('E104', 'Sara Thomas', 'IT Support', 'IT Systems Engineer', 'Hyderabad', 'E101', 'sara.thomas@acme-corp.example', '+91-90001-22334', '2024-01-15', 'Active'),
    ('E105', 'Daniel Brooks', 'Finance', 'Financial Analyst', 'Remote - Austin', 'E103', 'daniel.brooks@acme-corp.example', '+1-512-555-0194', '2023-02-10', 'Active')
ON CONFLICT (employee_id) DO NOTHING;

-- Seed Leave Balances (2026)
INSERT INTO leave_balances (employee_id, year, annual_total, annual_used, sick_total, sick_used, casual_total, casual_used)
VALUES
    ('E101', 2026, 20, 6, 12, 2, 6, 1),
    ('E102', 2026, 20, 8, 12, 3, 6, 2),
    ('E103', 2026, 20, 4, 12, 1, 6, 0),
    ('E104', 2026, 20, 5, 12, 0, 6, 3),
    ('E105', 2026, 20, 12, 12, 4, 6, 2)
ON CONFLICT (employee_id, year) DO NOTHING;

-- Seed IT Assets
INSERT INTO it_assets (asset_tag, employee_id, asset_type, model, serial_number, assigned_date, status)
VALUES
    ('LAP-2041', 'E101', 'Laptop', 'MacBook Pro 14 M3', 'SN-MBP-88341', '2024-02-01', 'Assigned'),
    ('MON-1102', 'E101', 'Monitor', 'Dell UltraSharp U2723QE', 'SN-DL-11029', '2024-02-01', 'Assigned'),
    ('LAP-2088', 'E102', 'Laptop', 'Lenovo ThinkPad X1 Carbon Gen 11', 'SN-TP-44512', '2023-07-05', 'Assigned'),
    ('YUB-0912', 'E102', 'Security Key', 'YubiKey 5C NFC', 'SN-YK-99120', '2023-07-05', 'Assigned'),
    ('LAP-2110', 'E104', 'Laptop', 'MacBook Air 15 M3', 'SN-MBA-77310', '2024-01-18', 'Assigned'),
    ('LAP-2135', 'E105', 'Laptop', 'Dell Latitude 7440', 'SN-DL-55401', '2023-02-15', 'Assigned')
ON CONFLICT (asset_tag) DO NOTHING;

-- Seed existing tickets
INSERT INTO tickets (ticket_id, employee_id, category, priority, subject, description, status, created_channel)
VALUES
    ('TKT-1001', 'E102', 'IT', 'High', 'VPN disconnects on macOS', 'GlobalProtect drops connection every 15 minutes when on home Wi-Fi.', 'In Progress', 'text'),
    ('TKT-1002', 'E105', 'HR', 'Low', 'Expense reimbursement status', 'Submitted internet stipend receipt for November 2026.', 'Open', 'text')
ON CONFLICT (ticket_id) DO NOTHING;
