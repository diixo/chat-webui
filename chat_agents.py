"""Chat agent metadata and a shared JSON-backed API, independent of model loading."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field


DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_AGENTS_PATH = DATA_DIR / "chat_agents.json"
log = logging.getLogger(__name__)


class ChatAgentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=50000)
    instructions: str = Field(default="", max_length=50000)
    instructionsSummary: str = Field(default="", max_length=50000)
    welcomeMessage: str = Field(default="", max_length=5000)
    suggestedPrompts: list[Annotated[str, Field(min_length=1, max_length=1000)]] = Field(
        default_factory=list, max_length=3,
    )


class ChatAgent(ChatAgentInput):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
    createdBy: str = Field(default="Me", min_length=1, max_length=200)
    isMine: bool = True
    ownerPermission: bool = True
    lastModified: datetime
    inboundAccess: bool = False


class ChatAgentFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    agents: list[ChatAgent] = Field(default_factory=list)


class ChatAgentStorageError(RuntimeError):
    pass


class ChatAgentPermissionError(RuntimeError):
    pass


class ChatAgentStore:
    """Serialize requests in one server process and replace the file atomically."""

    def __init__(self, path: Path = DEFAULT_AGENTS_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read(self) -> ChatAgentFile:
        try:
            if self.path.exists():
                document = ChatAgentFile.model_validate_json(self.path.read_text(encoding="utf-8"))
            else:
                document = ChatAgentFile()
            ids = [agent.id for agent in document.agents]
            if len(ids) != len(set(ids)):
                raise ChatAgentStorageError("Duplicate agent IDs in storage")
        except (OSError, ValueError) as exc:
            raise ChatAgentStorageError("Cannot read chat agent storage") from exc

        if not self.path.exists():
            self._write(document)
        return document

    def _write(self, document: ChatAgentFile) -> None:
        temporary_path: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=".chat-agents-", suffix=".tmp", delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(document.model_dump_json(indent=2) + "\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self.path)
        except OSError as exc:
            raise ChatAgentStorageError("Cannot save chat agent storage") from exc
        finally:
            if temporary_path is not None:
                with suppress(OSError):
                    temporary_path.unlink(missing_ok=True)

    def list(self) -> list[ChatAgent]:
        with self._lock:
            return self._read().agents

    def get(self, agent_id: str) -> ChatAgent | None:
        with self._lock:
            return next((agent for agent in self._read().agents if agent.id == agent_id), None)

    def create(self, payload: ChatAgentInput) -> ChatAgent:
        with self._lock:
            document = self._read()
            agent = ChatAgent(
                **payload.model_dump(),
                id=str(uuid.uuid4()),
                lastModified=datetime.now(timezone.utc),
            )
            document.agents.append(agent)
            self._write(document)
            return agent

    def update(self, agent_id: str, payload: ChatAgentInput) -> ChatAgent | None:
        with self._lock:
            document = self._read()
            for index, agent in enumerate(document.agents):
                if agent.id != agent_id:
                    continue
                if not agent.ownerPermission:
                    raise ChatAgentPermissionError("This agent cannot be edited")
                updated = ChatAgent.model_validate({
                    **agent.model_dump(),
                    **payload.model_dump(),
                    "lastModified": datetime.now(timezone.utc),
                })
                document.agents[index] = updated
                self._write(document)
                return updated
            return None


def create_chat_agents_router(
    store: ChatAgentStore,
    check_auth: Callable[[Request], None],
) -> APIRouter:
    router = APIRouter(prefix="/api/chat-agents", dependencies=[Depends(check_auth)])

    def storage_failure(exc: ChatAgentStorageError) -> HTTPException:
        log.exception("Chat agent storage operation failed")
        return HTTPException(status_code=500, detail="Chat agent storage is unavailable")

    @router.get("", response_model=list[ChatAgent])
    def list_agents() -> list[ChatAgent]:
        try:
            return store.list()
        except ChatAgentStorageError as exc:
            raise storage_failure(exc) from exc

    @router.get("/{agent_id}", response_model=ChatAgent)
    def get_agent(agent_id: str) -> ChatAgent:
        try:
            agent = store.get(agent_id)
        except ChatAgentStorageError as exc:
            raise storage_failure(exc) from exc
        if agent is None:
            raise HTTPException(status_code=404, detail="Chat agent not found")
        return agent

    @router.post("", response_model=ChatAgent, status_code=201)
    def create_agent(payload: ChatAgentInput) -> ChatAgent:
        try:
            return store.create(payload)
        except ChatAgentStorageError as exc:
            raise storage_failure(exc) from exc

    @router.put("/{agent_id}", response_model=ChatAgent)
    def update_agent(agent_id: str, payload: ChatAgentInput) -> ChatAgent:
        try:
            agent = store.update(agent_id, payload)
        except ChatAgentPermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ChatAgentStorageError as exc:
            raise storage_failure(exc) from exc
        if agent is None:
            raise HTTPException(status_code=404, detail="Chat agent not found")
        return agent

    return router
