CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA app;
CREATE SCHEMA domain;

CREATE TABLE app.identities (
    namespace text NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    role text NOT NULL CHECK (role IN ('user', 'operator')),
    PRIMARY KEY (namespace, user_id)
);
CREATE TABLE app.tokens (
    token_hash text PRIMARY KEY,
    namespace text NOT NULL,
    user_id text NOT NULL,
    FOREIGN KEY (namespace, user_id) REFERENCES app.identities
);
CREATE TABLE app.conversations (
    id uuid PRIMARY KEY,
    namespace text NOT NULL,
    user_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (namespace, user_id) REFERENCES app.identities
);
CREATE TABLE app.requests (
    id uuid PRIMARY KEY,
    namespace text NOT NULL,
    user_id text NOT NULL,
    conversation_id uuid NOT NULL REFERENCES app.conversations,
    idempotency_key text NOT NULL,
    body_hash text NOT NULL,
    text text NOT NULL,
    status text NOT NULL CHECK (status IN ('running', 'completed', 'cancelled', 'error')),
    answer text NOT NULL DEFAULT '',
    config jsonb NOT NULL,
    trace_id text,
    metrics jsonb NOT NULL DEFAULT '{}',
    events jsonb NOT NULL DEFAULT '[]',
    started_at timestamptz NOT NULL DEFAULT now(),
    ended_at timestamptz,
    UNIQUE (namespace, user_id, idempotency_key)
);
CREATE UNIQUE INDEX one_active_request ON app.requests (conversation_id) WHERE status = 'running';
CREATE TABLE app.messages (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id uuid NOT NULL REFERENCES app.conversations,
    request_id uuid NOT NULL REFERENCES app.requests,
    role text NOT NULL CHECK (role IN ('user', 'assistant')),
    content text NOT NULL,
    UNIQUE (request_id, role)
);
CREATE TABLE app.memories (
    namespace text NOT NULL,
    user_id text NOT NULL,
    key text NOT NULL,
    value text NOT NULL,
    version integer NOT NULL,
    deleted boolean NOT NULL DEFAULT false,
    PRIMARY KEY (namespace, user_id, key),
    FOREIGN KEY (namespace, user_id) REFERENCES app.identities
);
CREATE TABLE app.memory_vectors (
    namespace text NOT NULL,
    user_id text NOT NULL,
    key text NOT NULL,
    version integer NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (namespace, user_id, key, version)
);
CREATE TABLE app.documents (
    namespace text NOT NULL,
    document_id text NOT NULL,
    version integer NOT NULL,
    title text NOT NULL,
    text text NOT NULL,
    scope text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    tenant_id text,
    status text NOT NULL CHECK (status IN ('current', 'obsolete')),
    source_kind text NOT NULL,
    PRIMARY KEY (namespace, document_id, version)
);
CREATE UNIQUE INDEX one_current_document ON app.documents (namespace, document_id) WHERE status = 'current';
CREATE TABLE app.chunks (
    namespace text NOT NULL,
    document_id text NOT NULL,
    version integer NOT NULL,
    chunk_id integer NOT NULL,
    text text NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (namespace, document_id, version, chunk_id),
    FOREIGN KEY (namespace, document_id, version) REFERENCES app.documents
);
CREATE TABLE app.proposals (
    id uuid PRIMARY KEY,
    namespace text NOT NULL,
    user_id text NOT NULL,
    conversation_id uuid NOT NULL REFERENCES app.conversations,
    request_id uuid NOT NULL REFERENCES app.requests,
    payload jsonb NOT NULL,
    payload_hash text NOT NULL,
    status text NOT NULL CHECK (status IN ('pending', 'superseded', 'confirmed')),
    ticket_id text,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE app.confirmations (
    namespace text NOT NULL,
    user_id text NOT NULL,
    idempotency_key text NOT NULL,
    proposal_id uuid NOT NULL REFERENCES app.proposals,
    PRIMARY KEY (namespace, user_id, idempotency_key)
);
CREATE TABLE app.deployment (
    id boolean PRIMARY KEY DEFAULT true CHECK (id),
    active_config text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO app.deployment (active_config) VALUES ('baseline');
CREATE TABLE app.faults (
    namespace text NOT NULL,
    kind text NOT NULL,
    remaining integer NOT NULL CHECK (remaining >= 0),
    PRIMARY KEY (namespace, kind)
);
CREATE TABLE domain.accounts (
    namespace text NOT NULL,
    tenant_id text NOT NULL,
    data jsonb NOT NULL,
    PRIMARY KEY (namespace, tenant_id)
);
CREATE TABLE domain.statuses (
    namespace text NOT NULL,
    service_id text NOT NULL,
    region text NOT NULL,
    data jsonb NOT NULL,
    PRIMARY KEY (namespace, service_id, region)
);
CREATE TABLE domain.tickets (
    namespace text NOT NULL,
    ticket_id text NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    idempotency_key text,
    body_hash text,
    data jsonb NOT NULL,
    PRIMARY KEY (namespace, ticket_id),
    UNIQUE (namespace, user_id, idempotency_key)
);
