"""Run with: python -m unittest test_chat_agents -v (no model download required)."""

from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from chat_agents import (
    ChatAgentInput,
    ChatAgentStorageError,
    ChatAgentStore,
    create_chat_agents_router,
)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "data" / "chat_agents.json"
        self.store = ChatAgentStore(self.path)

    def test_missing_file_starts_with_an_empty_catalog(self):
        self.assertEqual(self.store.list(), [])
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), {"version": 1, "agents": []})

    def test_creates_persist_in_one_file_with_unicode_and_server_metadata(self):
        first = self.store.create(ChatAgentInput(name="  Помічник  ", description="Український текст"))
        second = self.store.create(ChatAgentInput(name="Second", instructions="Use short answers."))
        restarted = ChatAgentStore(self.path)
        self.assertEqual([item.name for item in restarted.list()], ["Помічник", "Second"])
        self.assertEqual(restarted.get(first.id).description, "Український текст")
        self.assertNotEqual(first.id, second.id)
        self.assertIsNotNone(first.lastModified.tzinfo)
        self.assertEqual(first.createdBy, "Me")
        self.assertEqual(len(list(self.path.parent.glob("*.json"))), 1)

    def test_concurrent_requests_do_not_lose_records(self):
        with ThreadPoolExecutor(max_workers=8) as executor:
            created = list(executor.map(
                lambda index: self.store.create(ChatAgentInput(name=f"Agent {index}")),
                range(24),
            ))
        saved = self.store.list()
        self.assertEqual({agent.id for agent in saved}, {agent.id for agent in created})
        self.assertEqual(len(saved), 24)
        self.assertEqual(len(json.loads(self.path.read_text(encoding="utf-8"))["agents"]), 24)

    def test_corrupt_storage_is_never_replaced_with_an_empty_catalog(self):
        self.path.parent.mkdir(parents=True)
        for contents in ('{"agents":', '{"version":2,"agents":[]}'):
            with self.subTest(contents=contents):
                self.path.write_text(contents, encoding="utf-8")
                with self.assertRaises(ChatAgentStorageError):
                    self.store.create(ChatAgentInput(name="Do not overwrite"))
                self.assertEqual(self.path.read_text(encoding="utf-8"), contents)

    def test_failed_replace_preserves_previous_file_and_removes_temporary_file(self):
        self.store.create(ChatAgentInput(name="Keep this agent"))
        original = self.path.read_bytes()
        with patch("chat_agents.os.replace", side_effect=PermissionError("test failure")):
            with self.assertRaises(ChatAgentStorageError):
                self.store.create(ChatAgentInput(name="Failed save"))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.glob(".chat-agents-*.tmp")), [])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "chat_agents.json"
        self.store = ChatAgentStore(self.path)

        def check_auth(request: Request):
            if request.headers.get("Authorization") != "Bearer test-key":
                raise HTTPException(status_code=401, detail="Unauthorized")

        app = FastAPI()
        app.include_router(create_chat_agents_router(self.store, check_auth))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.headers = {"Authorization": "Bearer test-key"}

    def test_all_endpoints_require_authentication(self):
        for method, url in (("get", "/api/chat-agents"), ("get", "/api/chat-agents/example"), ("post", "/api/chat-agents")):
            with self.subTest(method=method, url=url):
                response = self.client.request(method, url, json={"name": "Agent"})
                self.assertEqual(response.status_code, 401)
        self.assertFalse(self.path.exists())

    def test_create_list_details_and_missing_agent(self):
        response = self.client.post("/api/chat-agents", headers=self.headers, json={
            "name": "Test agent", "description": "A description", "instructionsSummary": "Be precise."
        })
        self.assertEqual(response.status_code, 201)
        created = response.json()
        self.assertEqual(self.client.get("/api/chat-agents", headers=self.headers).json(), [created])
        self.assertEqual(self.client.get(f"/api/chat-agents/{created['id']}", headers=self.headers).json(), created)
        self.assertEqual(self.client.get("/api/chat-agents/missing", headers=self.headers).status_code, 404)
        self.assertEqual(ChatAgentStore(self.path).get(created["id"]).name, "Test agent")

    def test_invalid_input_does_not_write_a_file(self):
        for payload in ({"name": "   "}, {"name": "x" * 201}, {"name": "A", "description": "x" * 50001}, {"name": "A", "id": "spoofed"}, {"name": "A", "ownerPermission": False}):
            with self.subTest(payload_keys=list(payload)):
                response = self.client.post("/api/chat-agents", headers=self.headers, json=payload)
                self.assertEqual(response.status_code, 422)
        self.assertFalse(self.path.exists())

    def test_storage_error_is_reported_without_overwriting_data(self):
        self.path.write_text("broken json", encoding="utf-8")
        with self.assertLogs("chat_agents", level="ERROR"):
            response = self.client.get("/api/chat-agents", headers=self.headers)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Chat agent storage is unavailable")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "broken json")


class ServerIntegrationTests(unittest.TestCase):
    def test_server_registers_authenticated_agent_api_before_static_routes(self):
        import server

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat_agents.json"
            with patch.object(server.chat_agent_store, "path", path), patch.object(server.ARGS, "api_key", "integration-key"), TestClient(server.app) as client:
                self.assertEqual(client.get("/api/chat-agents").status_code, 401)
                headers = {"Authorization": "Bearer integration-key"}
                response = client.post("/api/chat-agents", headers=headers, json={"name": "Integrated"})
                self.assertEqual(response.status_code, 201)
                self.assertEqual(client.get("/api/chat-agents", headers=headers).json()[0]["name"], "Integrated")


if __name__ == "__main__":
    unittest.main()
