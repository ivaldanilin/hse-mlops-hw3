from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, RootModel


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Service(str, Enum):
    upload = "upload"
    auth = "auth"
    search = "search"


class TicketInput(StrictModel):
    service_id: Service
    subject: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    priority: str = Field(default="P3", pattern="^P[123]$")


class AccountOutput(StrictModel):
    source: Literal["account_api"] = "account_api"
    history_available: Literal[False] = False
    tenant_id: str
    name: str
    plan: Literal["Starter", "Team", "Business"]
    region: Literal["eu", "us"]
    storage_used_gib: int = Field(ge=0)
    storage_limit_gib: int = Field(gt=0)
    storage_free_gib: int = Field(ge=0)


class StatusOutput(StrictModel):
    source: Literal["status_api"] = "status_api"
    history_available: Literal[False] = False
    service_id: Service
    region: Literal["eu", "us"]
    status: Literal["operational", "degraded", "outage"]
    incident_id: str | None
    description: str


class TicketOutput(TicketInput):
    source: Literal["ticket_api"] = "ticket_api"
    history_available: Literal[False] = False
    ticket_id: str
    user_id: str
    tenant_id: str
    status: Literal["open", "in_progress", "closed"]


class SearchInput(StrictModel):
    query: str = Field(min_length=1, max_length=1000)


class StatusInput(StrictModel):
    service_id: Service
    region: str = Field(pattern="^(eu|us)$")


class TicketLookup(StrictModel):
    ticket_id: str = Field(pattern="^T[0-9A-Fa-f-]{1,40}$")


class EmptyInput(StrictModel):
    pass


class MessageInput(StrictModel):
    conversation_id: UUID
    text: str = Field(min_length=1, max_length=4000)
    idempotency_key: str = Field(min_length=1, max_length=128)


class MemoryInput(StrictModel):
    value: str = Field(min_length=1, max_length=1000)


class ConfirmInput(StrictModel):
    proposal_id: UUID
    payload_hash: str = Field(pattern="^[a-f0-9]{64}$")
    idempotency_key: str = Field(min_length=1, max_length=128)


class SearchChunk(StrictModel):
    document_id: str
    version: int
    chunk_id: int
    title: str
    text: str
    scope: Literal["public", "tenant", "operator"]
    source_kind: str
    semantic_score: float
    lexical_score: float
    score: float
    source: str


class SearchOutput(RootModel[list[SearchChunk]]):
    pass


class ProposalOutput(StrictModel):
    proposal_id: UUID
    payload_hash: str
    payload: TicketInput
    status: Literal["pending"]
    confirmation_required: Literal[True]


TOOL_RESULTS = {"search_knowledge": SearchOutput, "get_account": AccountOutput,
                "get_service_status": StatusOutput, "get_ticket": TicketOutput,
                "propose_ticket": ProposalOutput, "create_ticket": TicketOutput}


TOOLS = {
    "search_knowledge": (SearchInput, "Найти действующие доступные документы NimbusDesk."),
    "get_account": (EmptyInput, "Получить текущий тариф, регион, квоту и свободное место своей организации."),
    "get_service_status": (StatusInput, "Получить текущее состояние сервиса в регионе своей организации."),
    "get_ticket": (TicketLookup, "Прочитать текущий снимок обращения по известному идентификатору; история изменений недоступна."),
    "propose_ticket": (TicketInput, "Подготовить или заменить черновик обращения; отправка требует отдельного подтверждения."),
}


def tool_schemas():
    return [{"type": "function", "function": {"name": name, "description": description,
             "parameters": model.model_json_schema()}} for name, (model, description) in TOOLS.items()]
