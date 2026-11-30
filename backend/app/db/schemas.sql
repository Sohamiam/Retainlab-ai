-- RetainLab AI — PostgreSQL schema with pgvector
-- Executed automatically by docker-compose on first boot.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ============================================================
-- 1. Customers (B2B SaaS accounts)
-- ============================================================
CREATE TABLE IF NOT EXISTS customers (
    customer_id       TEXT PRIMARY KEY,
    company_name      TEXT NOT NULL,
    tier              TEXT NOT NULL CHECK (tier IN ('Starter', 'Growth', 'Enterprise')),
    signup_date       DATE NOT NULL,
    tenure_months     INTEGER NOT NULL CHECK (tenure_months >= 0),
    contract_type     TEXT NOT NULL CHECK (contract_type IN ('monthly', 'annual', 'multi-year')),
    is_churned        BOOLEAN NOT NULL DEFAULT FALSE,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_customers_tier       ON customers (tier);
CREATE INDEX IF NOT EXISTS idx_customers_churned    ON customers (is_churned);
CREATE INDEX IF NOT EXISTS idx_customers_signup     ON customers (signup_date);

-- ============================================================
-- 2. Subscriptions / Billing
-- ============================================================
CREATE TABLE IF NOT EXISTS subscriptions_billing (
    invoice_id        TEXT PRIMARY KEY,
    customer_id       TEXT NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    mrr_usd           NUMERIC(12, 2) NOT NULL CHECK (mrr_usd >= 0),
    billing_cycle     TEXT NOT NULL CHECK (billing_cycle IN ('monthly', 'annual')),
    payment_status    TEXT NOT NULL CHECK (payment_status IN ('paid', 'pending', 'failed', 'refunded')),
    retry_count       INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    invoice_date      DATE NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_billing_customer  ON subscriptions_billing (customer_id);
CREATE INDEX IF NOT EXISTS idx_billing_date      ON subscriptions_billing (invoice_date);
CREATE INDEX IF NOT EXISTS idx_billing_status    ON subscriptions_billing (payment_status);

-- ============================================================
-- 3. Experiment Assignments (ACID-exclusion via UNIQUE)
-- ============================================================
CREATE TABLE IF NOT EXISTS experiment_assignments (
    experiment_id     TEXT NOT NULL,
    customer_id       TEXT NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    variant           TEXT NOT NULL CHECK (variant IN ('control', 'flat_discount', 'ai_playbook')),
    assigned_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    retained_30d      BOOLEAN,
    net_mrr_30d       NUMERIC(12, 2),
    PRIMARY KEY (experiment_id, customer_id),
    CONSTRAINT uq_experiment_customer UNIQUE (experiment_id, customer_id)
);

CREATE INDEX IF NOT EXISTS idx_exp_variant ON experiment_assignments (variant);

-- ============================================================
-- 4. Retention Playbooks (with pgvector HNSW index)
-- ============================================================
CREATE TABLE IF NOT EXISTS retention_playbooks (
    playbook_id         TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    target_tier         TEXT NOT NULL CHECK (target_tier IN ('Starter', 'Growth', 'Enterprise', 'All')),
    max_discount_pct    NUMERIC(5, 2) NOT NULL CHECK (max_discount_pct BETWEEN 0 AND 100),
    category            TEXT NOT NULL,
    content             TEXT NOT NULL,
    resolution_outcome  TEXT,
    embedding           vector(384),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_playbooks_tier    ON retention_playbooks (target_tier);
CREATE INDEX IF NOT EXISTS idx_playbooks_cat     ON retention_playbooks (category);

-- HNSW cosine index on embeddings (built after initial seed via CONCURRENTLY-safe pattern)
CREATE INDEX IF NOT EXISTS idx_playbooks_embedding
    ON retention_playbooks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ============================================================
-- 5. Updated-at trigger
-- ============================================================
CREATE OR REPLACE FUNCTION trg_set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_customers_updated ON customers;
CREATE TRIGGER trg_customers_updated
    BEFORE UPDATE ON customers
    FOR EACH ROW EXECUTE FUNCTION trg_set_updated_at();
