from alembic import op

revision = "001"
down_revision = None


def upgrade():
    op.execute("""
    CREATE TABLE projects (
        id text PRIMARY KEY, rev integer NOT NULL DEFAULT 0, deleted boolean NOT NULL DEFAULT false,
        cap bigint NOT NULL DEFAULT 0 CHECK(cap>=0), frozen boolean NOT NULL DEFAULT false
    );
    CREATE TABLE revisions (
        project text REFERENCES projects NOT NULL, rev integer NOT NULL, sha text NOT NULL,
        payload bytea NOT NULL, created timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(project,rev)
    );
    CREATE TABLE receipts (scope text PRIMARY KEY, fingerprint text NOT NULL, response jsonb NOT NULL);
    CREATE TABLE uploads (id text PRIMARY KEY, project text NOT NULL REFERENCES projects,
        name text NOT NULL, bytes bigint NOT NULL, sha text, complete boolean NOT NULL DEFAULT false);
    CREATE TABLE jobs (
        id text PRIMARY KEY, project text NOT NULL REFERENCES projects, kind text NOT NULL,
        request jsonb NOT NULL, fingerprint text NOT NULL, state text NOT NULL DEFAULT 'queued',
        stage text NOT NULL DEFAULT 'queued', created timestamptz NOT NULL DEFAULT now(),
        updated timestamptz NOT NULL DEFAULT now(), fence integer NOT NULL DEFAULT 0,
        worker text, expires timestamptz, canceled boolean NOT NULL DEFAULT false,
        result jsonb, error jsonb, allocation bigint NOT NULL CHECK(allocation >= 0),
        bucket text NOT NULL DEFAULT 'reserved', intent text UNIQUE, provider_receipt text
    );
    CREATE INDEX claim ON jobs(state,created);
    CREATE TABLE attempts (job text REFERENCES jobs, fence integer, worker text NOT NULL,
        started timestamptz DEFAULT now(), PRIMARY KEY(job,fence));
    CREATE TABLE ledger (event_key text PRIMARY KEY, project text NOT NULL REFERENCES projects,
        job text NOT NULL REFERENCES jobs, kind text NOT NULL, amount bigint NOT NULL,
        evidence text NOT NULL, created timestamptz NOT NULL DEFAULT now());
    CREATE TABLE events (cursor bigserial PRIMARY KEY, project text NOT NULL REFERENCES projects,
        data jsonb NOT NULL, created timestamptz NOT NULL DEFAULT now());
    CREATE INDEX replay ON events(project,cursor);
    CREATE TABLE workers (id text PRIMARY KEY, heartbeat timestamptz NOT NULL);
    """)


def downgrade():
    op.execute(
        "DROP TABLE workers, events, ledger, attempts, jobs, uploads, receipts, revisions, projects"
    )
