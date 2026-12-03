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
    ChatAgentPermissionError,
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

    def test_update_preserves_identity_other_agents_and_survives_restart(self):
        original = self.store.create(ChatAgentInput(name="Original"))
        other = self.store.create(ChatAgentInput(name="Unchanged", instructions="Keep me."))
        updated = self.store.update(original.id, ChatAgentInput(
            name="Updated", description="New description", instructions="Analyze sentences.",
            instructionsSummary="Precise analysis", welcomeMessage="Вітаю!",
            suggestedPrompts=["Analyze a sentence", "Find the subject"],
        ))
        self.assertEqual(updated.id, original.id)
        self.assertEqual(updated.createdBy, original.createdBy)
        self.assertEqual(updated.ownerPermission, original.ownerPermission)
        self.assertGreater(updated.lastModified, original.lastModified)
        restarted = ChatAgentStore(self.path)
        self.assertEqual(restarted.get(original.id), updated)
        self.assertEqual(restarted.get(other.id), other)
        self.assertEqual(updated.welcomeMessage, "Вітаю!")
        self.assertEqual(updated.suggestedPrompts, ["Analyze a sentence", "Find the subject"])
        self.assertEqual(len(restarted.list()), 2)

    def test_missing_and_readonly_updates_preserve_existing_catalog(self):
        original = self.store.create(ChatAgentInput(name="Read only"))
        contents = json.loads(self.path.read_text(encoding="utf-8"))
        contents["agents"][0]["ownerPermission"] = False
        self.path.write_text(json.dumps(contents), encoding="utf-8")
        before = self.path.read_bytes()
        self.assertIsNone(self.store.update("missing", ChatAgentInput(name="No new agent")))
        with self.assertRaises(ChatAgentPermissionError):
            self.store.update(original.id, ChatAgentInput(name="Do not change"))
        self.assertEqual(self.path.read_bytes(), before)

    def test_corrupt_storage_is_never_replaced_with_an_empty_catalog(self):
        self.path.parent.mkdir(parents=True)
        for contents in ('{"agents":', '{"version":2,"agents":[]}'):
            with self.subTest(contents=contents):
                self.path.write_text(contents, encoding="utf-8")
                with self.assertRaises(ChatAgentStorageError):
                    self.store.create(ChatAgentInput(name="Do not overwrite"))
                self.assertEqual(self.path.read_text(encoding="utf-8"), contents)

    def test_failed_replace_preserves_previous_file_and_removes_temporary_file(self):
        agent = self.store.create(ChatAgentInput(name="Keep this agent"))
        original = self.path.read_bytes()
        with patch("chat_agents.os.replace", side_effect=PermissionError("test failure")):
            with self.assertRaises(ChatAgentStorageError):
                self.store.create(ChatAgentInput(name="Failed save"))
            with self.assertRaises(ChatAgentStorageError):
                self.store.update(agent.id, ChatAgentInput(name="Failed update"))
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
        for method, url in (("get", "/api/chat-agents"), ("get", "/api/chat-agents/example"), ("post", "/api/chat-agents"), ("put", "/api/chat-agents/example")):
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

    def test_update_returns_saved_fields_and_rejects_missing_agent(self):
        original = self.store.create(ChatAgentInput(name="Before"))
        response = self.client.put(f"/api/chat-agents/{original.id}", headers=self.headers, json={
            "name": "After", "description": "Updated description", "instructions": "Be precise.",
            "welcomeMessage": "Welcome", "suggestedPrompts": ["First question", "Second question"],
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], original.id)
        self.assertEqual(response.json()["welcomeMessage"], "Welcome")
        self.assertEqual(response.json()["suggestedPrompts"], ["First question", "Second question"])
        self.assertEqual(self.client.get(f"/api/chat-agents/{original.id}", headers=self.headers).json(), response.json())
        self.assertEqual(self.client.put("/api/chat-agents/missing", headers=self.headers, json={"name": "Missing"}).status_code, 404)
        self.assertEqual(len(self.store.list()), 1)

    def test_invalid_updates_do_not_modify_the_catalog(self):
        original = self.store.create(ChatAgentInput(name="Keep"))
        before = self.path.read_bytes()
        for payload in (
            {"name": " "}, {"name": "A", "id": "changed-id"}, {"name": "A", "ownerPermission": False},
            {"name": "A", "welcomeMessage": "x" * 5001}, {"name": "A", "suggestedPrompts": ["x"] * 4},
            {"name": "A", "suggestedPrompts": [" "]}, {"name": "A", "suggestedPrompts": ["x" * 1001]},
        ):
            with self.subTest(payload_keys=list(payload)):
                response = self.client.put(f"/api/chat-agents/{original.id}", headers=self.headers, json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(self.path.read_bytes(), before)

    def test_readonly_agent_cannot_be_updated(self):
        original = self.store.create(ChatAgentInput(name="Read only"))
        contents = json.loads(self.path.read_text(encoding="utf-8"))
        contents["agents"][0]["ownerPermission"] = False
        self.path.write_text(json.dumps(contents), encoding="utf-8")
        before = self.path.read_bytes()
        response = self.client.put(f"/api/chat-agents/{original.id}", headers=self.headers, json={"name": "Changed"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.path.read_bytes(), before)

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
                agent_id = response.json()["id"]
                updated = client.put(f"/api/chat-agents/{agent_id}", headers=headers, json={"name": "Edited", "welcomeMessage": "Hello"})
                self.assertEqual(updated.status_code, 200)
                self.assertEqual(ChatAgentStore(path).get(agent_id).welcomeMessage, "Hello")


if __name__ == "__main__":
    unittest.main()
