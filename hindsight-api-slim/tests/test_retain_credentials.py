"""Text retain validation with synthetic credentials."""

import json

import pytest

from hindsight_api.engine.audit import AuditEntry
from hindsight_api.extensions import RetainContext


@pytest.fixture
def guard():
    from hindsight_api.extensions.builtin.credentials import CredentialGuard

    return CredentialGuard({})


MARKER = "ghp_" + "Z" * 36
TURN = {"role": "user", "content": "abc\n" + MARKER}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item",
    [
        {"content": MARKER},
        {"content": json.dumps(TURN)},
        {"content": json.dumps(TURN, indent=2)},
        {"content": '{"session":123}\n' + json.dumps(TURN)},
        {"content": json.dumps({"content": "one\u2028two"}, ensure_ascii=False) + "\n" + json.dumps(TURN)},
        {"content": "notes\n" + json.dumps(TURN)},
        {"content": json.dumps({"nested": json.dumps(TURN)})},
        {"content": '{"content":' + json.dumps(TURN["content"]) + ',"content":"later"}'},
        {"content": json.dumps([{"content": '{"password": "fixture-value"}'}])},
        {"content": json.dumps({"content": "abc"}) + "\n" + json.dumps({"content": "abc\t" + MARKER})},
        {"content": "sk-ant-" + "X" * 40},
        {"content": "-----BEGIN " + "PRIVATE KEY-----"},
        {"content": "Authorization: Bearer fixture-value"},
        {"content": "authorization: Basic YWJjOmRlZg=="},
        {"content": "senha = 'fixture-value'"},
        {"content": '{"password": "fixture-value"}'},
        {"content": "API_KEY=fixture-value"},
        {"content": MARKER[:8] + "\x00" + MARKER[8:]},
        {"content": "page1\f" + MARKER},
        {"content": "page1\v" + MARKER},
        {"content": "page1\x1e" + MARKER},
        {"content": json.dumps({"content": "page1\f" + MARKER})},
        {"content": "ordinary", "metadata": {"page1\f" + MARKER: "example"}},
        {"content": "ordinary note", "context": MARKER},
        {"content": "ordinary note", "metadata": {"nested": {"password": "fixture-value"}}},
        {"content": "ordinary note", "metadata": {MARKER: "fixture"}},
        {"content": "ordinary note", "tags": [MARKER]},
        {"content": "ordinary note", "entities": [{"text": MARKER}]},
        {"content": "ordinary note", "observation_scopes": [["one", MARKER]]},
        {"content": "ordinary note", "document_id": MARKER},
        {"content": "ordinary note", "metadata": {"Authorization": "Bearer fixture-value"}},
        {"content": "ordinary note", "metadata": {"Proxy-Authorization": "Basic YWJjOmRlZg=="}},
        {"content": "api-key: fixture-value"},
        {"content": "DB_PASSWORD=fixture-value"},
        {"content": "pAsSwOrD=fixture-value"},
        {"content": "PASSWORD = 'two words'"},
        {"content": "clientSecret: fixture-value"},
        {"content": "token=fixture-value"},
        {"content": "refreshToken=fixture-value"},
        {"content": "auth_token=fixture-value"},
        {"content": "ordinary note", "metadata": {"aws_secret_access_key": "A" * 40}},
        {"content": "AWS_SECRET_ACCESS_KEY=" + "A" * 40},
        {"content": 'password=";fixture"'},
        {"content": 'password="[fixture]"'},
        {"content": "senha='{fixture}'"},
        {"content": "凭证为Authorization: Bearer fixture"},
        {"content": "键为API_KEY=fixture"},
        {"content": "密碼password=fixture"},
    ],
)
async def test_guard_refuses_the_whole_group_without_echoing_the_match(guard, request_context, item):
    ctx = RetainContext("lab", [{"content": "ordinary note"}, item], request_context)
    result = await guard.validate_retain(ctx)
    assert not result.allowed
    assert result.status_code == 422
    assert result.reason == "Credentials are not allowed in retain requests"
    assert result.contents is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Tuesday's meeting starts at 09:00.",
        "Password rotation, API keys and tokens are on the agenda.",
        "Definir senha depois da reunião.",
        json.dumps({"content": "Anotações\nTrocar a senha amanhã."}),
        '{"session":123}\n' + json.dumps({"content": "abc\nordinary"}, indent=2),
        "notes\n" + json.dumps({"nested": "abc\nordinary"}),
        "path = C:\\temp\\example.txt",
        "password=",
        "Use a password manager.",
        "The basic form names the bearer of a document.",
        "API_KEY_COUNT=3",
        "The token count is not a credential.",
        "GRANT_TYPE=client_credentials",
        "https://example.invalid/find?token_count=12",
        "Authorization to represent a client is pending.",
        "password = ''",
        'password = ""',
        "mytoken=counter",
        "API key rotation month: January",
        "0" * 40,
        "version 1.4.1",
        "A calendar event at 2026-12-28T10:00:00Z",
    ],
)
async def test_guard_leaves_ordinary_text_unchanged(guard, request_context, text):
    ctx = RetainContext("lab", [{"content": text}], request_context)
    result = await guard.validate_retain(ctx)
    assert result.allowed
    assert result.contents is None
    assert ctx.contents == [{"content": text}]


@pytest.fixture
def guarded_api(api_client, memory, monkeypatch, guard):
    assert memory._operation_validator is None
    monkeypatch.setattr(memory, "_operation_validator", guard)
    monkeypatch.setattr(memory.audit_logger, "omit_retain_bodies", guard.omit_retain_audit_bodies)
    return api_client


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [True, False])
@pytest.mark.parametrize("in_tags", [True, False])
async def test_guard_rejects_before_writes(guarded_api, deferred, in_tags):
    bank = f"lab-credential-{int(deferred)}-{int(in_tags)}"
    path = f"/v1/default/banks/{bank}"
    response = await guarded_api.put(path, json={})
    assert response.status_code == 200
    items = [{"content": "ordinary note"}, {"content": "second note" if in_tags else MARKER}]
    payload = {"items": items, "async": deferred, "document_tags": [MARKER] if in_tags else ["lab"]}
    reply = await guarded_api.post(path + "/memories", json=payload)
    assert reply.status_code == 422
    assert "Credentials are not allowed" in reply.text
    assert MARKER not in reply.text
    for resource in ("/operations", "/memories/list"):
        response = await guarded_api.get(path + resource)
        assert response.status_code == 200
        assert response.json()["total"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [True, False])
async def test_guard_preserves_audit_event_without_the_refused_request(guarded_api, memory, deferred):
    path = f"/v1/default/banks/credential-audit-{int(deferred)}"
    assert (await guarded_api.put(path, json={})).status_code == 200
    policy = await guarded_api.patch(path + "/config", json={"updates": {"audit_log_enabled": True}})
    assert policy.status_code == 200
    reply = await guarded_api.post(path + "/memories", json={"items": [{"content": MARKER}], "async": deferred})
    assert reply.status_code == 422
    await memory.audit_logger.drain()
    entries = await guarded_api.get(path + "/audit-logs", params={"action": "retain"})
    assert entries.status_code == 200
    [event] = entries.json()["items"]
    detail = await guarded_api.get(path + "/audit-logs/" + event["id"])
    assert detail.status_code == 200
    assert detail.json()["request"] is None
    assert MARKER not in detail.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport, action",
    [("mcp", "retain"), ("mcp", "sync_retain"), ("system", "batch_retain"), ("http", "recall")],
)
async def test_guard_only_omits_retain_bodies(guarded_api, memory, transport, action):
    bank = f"audit-{action.replace('_', '-')}"
    path = f"/v1/default/banks/{bank}"
    assert (await guarded_api.put(path, json={})).status_code == 200
    audit = memory.audit_logger
    payload = {"value": "sample"}
    audit.log_fire_and_forget(
        AuditEntry(
            action=action,
            transport=transport,
            bank_id=bank,
            request=payload,
            response=payload,
            response_json='{"value":"sample"}',
            metadata={"sequence": 1},
        )
    )
    await audit.drain()
    entries = await guarded_api.get(path + "/audit-logs", params={"action": action})
    [event] = entries.json()["items"]
    detail = (await guarded_api.get(path + "/audit-logs/" + event["id"])).json()
    assert detail["metadata"] == {"sequence": 1}
    assert detail["request"] == detail["response"] == (payload if action == "recall" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("second_document", ["a", "b", None])
async def test_guard_checks_the_combined_body_only_for_a_shared_document(guard, request_context, second_document):
    items = [
        {"document_id": "a", "content": "password:"},
        {"document_id": second_document, "content": "fixture-value"},
    ]
    result = await guard.validate_retain(RetainContext("lab", items, request_context))
    if second_document == "a":
        assert not result.allowed and result.status_code == 422
    else:
        assert result.allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("document_id,deferred", [("shared", False), (None, False), (None, True)])
async def test_retain_refuses_a_password_split_across_document_parts(guarded_api, document_id, deferred):
    path = f"/v1/default/banks/guard-shared-{document_id}-{int(deferred)}".lower()
    assert (await guarded_api.put(path, json={})).status_code == 200
    items = [{"document_id": document_id, "content": text} for text in ("password:", "fixture-value")]
    response = await guarded_api.post(path + "/memories", json={"items": items, "async": deferred})
    assert response.status_code == 422
    assert "fixture-value" not in response.text
    assert (await guarded_api.get(path + "/documents")).json()["total"] == 0
    assert (await guarded_api.get(path + "/operations")).json()["total"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "separator", ["\r", "\n", "\r\n", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
)
async def test_json_records_follow_the_conversation_line_boundaries(guard, request_context, separator):
    first = json.dumps({"content": "one\u2028two"}, ensure_ascii=False)
    for text, allowed in [("ordinary", True), (MARKER, False)]:
        content = first + separator + json.dumps({"content": "abc\n" + text})
        result = await guard.validate_retain(RetainContext("lab", [{"content": content}], request_context))
        assert result.allowed is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("document_id", ["", "\x00", None])
async def test_empty_document_id_is_distinct_from_missing_in_a_shared_batch(guard, request_context, document_id):
    items = [{"document_id": document_id, "content": text} for text in ("password:", "fixture-value")]
    items.extend({"document_id": "other", "content": "ordinary"} for _ in range(2))
    result = await guard.validate_retain(RetainContext("lab", items, request_context))
    assert result.allowed is (document_id is None)


@pytest.mark.asyncio
async def test_scan_can_keep_an_oversized_anonymous_conversation_together(guard, request_context):
    parts = [json.dumps({"content": "hello"}), "ordinary " * 10_010 + "password:", "fixture-value"]
    ctx = RetainContext("lab", [{"content": part} for part in parts], request_context)
    result = await guard.validate_retain(ctx)
    assert not result.allowed and result.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True])
async def test_anonymous_items_share_a_document_only_in_an_anonymous_batch(guard, request_context, mixed):
    items = [{"content": "password:"}, {"content": "fixture-value"}]
    if mixed:
        items.append({"document_id": "other", "content": "unrelated"})
    result = await guard.validate_retain(RetainContext("lab", items, request_context))
    assert result.allowed is mixed


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
async def test_split_batch_rejects_anonymous_child_before_writes(guarded_api, deferred):
    path = f"/v1/default/banks/guard-split-{int(deferred)}"
    assert (await guarded_api.put(path, json={})).status_code == 200
    items = [
        {"content": "password:"},
        {"content": "fixture-value"},
        {"content": "unrelated " * 12_000, "document_id": "other"},
    ]
    response = await guarded_api.post(path + "/memories", json={"items": items, "async": deferred})
    assert response.status_code == 422
    assert (await guarded_api.get(path + "/operations")).json()["total"] == 0
    assert (await guarded_api.get(path + "/documents")).json()["total"] == 0
