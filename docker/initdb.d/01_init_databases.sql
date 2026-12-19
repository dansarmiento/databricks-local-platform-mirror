-- Idempotent database initialization for dbx-lakebase-mirror (PostgreSQL 17).
-- Uses psql \gexec because CREATE DATABASE cannot run inside a DO transaction block.

SELECT 'CREATE DATABASE mlflow_db'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow_db')\gexec

SELECT 'CREATE DATABASE lakebase_sessions'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'lakebase_sessions')\gexec

SELECT 'CREATE DATABASE prior_auth'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'prior_auth')\gexec

SELECT 'CREATE DATABASE lakehouse_apps'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'lakehouse_apps')\gexec
