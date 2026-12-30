"""Text retain validation with synthetic credentials."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import pytest_asyncio

from hindsight_api.api.http import MemoryItem
from hindsight_api.api.retain_content import validate_original_text
from hindsight_api.engine.audit import AuditEntry
from hindsight_api.engine.sessions.models import ContentPart, SessionMessage, SessionOptions
from hindsight_api.extensions import OperationValidationError, RetainContext
from tests.session_regression_helpers import complete_stub_retain, set_env, temp_bank, use_queue


@pytest.fixture
def guard():
    from hindsight_api.extensions.builtin.credentials import CredentialGuard

    return CredentialGuard({})


MARKER = "ghp_" + "Z" * 36
TURN = {"role": "user", "content": "abc\n" + MARKER}
LOCAL_CONTACT = "postgresql://localhost:5432\nsupport@example.invalid"


def _encoded_texts(text: str) -> list[str]:
    row = json.dumps({"content": text, "role": "user"})
    return [
        json.dumps(text),
        "notes: " + json.dumps(text),
        "notes:" + json.dumps(text) + ".",
        "log=" + json.dumps(text) + ",",
        "sample (" + json.dumps(text) + ")",
        "notes: " + json.dumps(text) + ' and "text"',
        "notes: " + json.dumps(text) + " " + row,
        json.dumps({"content": text}) + "\n" + json.dumps({"content": text}),
        json.dumps({"content": text}) + ' notes: "plain"',
        'Monitor 15" notes: ' + json.dumps(text) + " end",
        json.dumps({"content": "notes: " + json.dumps(text)}),
        row,
        "notes: " + row,
        'Monitor 15" notes: ' + row,
        row + "\n" + row,
        json.dumps([text]),
        json.dumps([{"content": text}]),
    ]


def test_unterminated_literal_is_scanned_once(guard):
    from hindsight_api.extensions.builtin.credentials import _JSON

    text = "notes " + r"\"" * 256
    with patch.object(_JSON, "raw_decode", wraps=_JSON.raw_decode) as decode:
        guard.check_retain_input(text)
        assert decode.call_count == 1


@pytest.mark.parametrize("separator", ["\n", r"\q", r"\uZZZZ"])
def test_invalid_escape_does_not_hide_the_next_literal(guard, separator):
    text = "notes " + r"\"" * 64 + separator + json.dumps("abc\n" + MARKER)
    with pytest.raises(OperationValidationError) as refused:
        guard.check_retain_input(text)
    assert refused.value.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        'size=15" label=" " PASSWORD="fixture-password"',
        'export SIZE=15" PROMPT="> " PASSWORD=";fixture-password"',
        'x = f" "; password = "fixture-password"',
        'echo $USER" " PASSWORD="fixture-password"',
        'key:val" " PASSWORD="fixture-password"',
        'echo $USER2" " Authorization: Bearer "fixture"',
        'export GREETING=$USER" " PASSWORD="fixture',
        'export GREETING=hi"v[" PASSWORD=" ]fixture"',
    ],
)
async def test_assignment_after_ambiguous_quotes(guard, request_context, text):
    for content in [text, *_encoded_texts(text)]:
        with pytest.raises(OperationValidationError) as refused:
            guard.check_retain_input(content)
        assert refused.value.status_code == 422
        result = await guard.validate_retain(RetainContext("lab", [{"content": content}], request_context))
        assert not result.allowed and result.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item",
    [
        {"content": MARKER},
        {"content": json.dumps({"Authorization": "Token fixture"})},
        {"content": json.dumps({"Authorization": "Token fixture", "other": "a\nb"})},
        {"content": json.dumps(TURN)},
        {"content": json.dumps(TURN, indent=2)},
        {"content": '{"session":123}\n' + json.dumps(TURN)},
        {"content": json.dumps({"content": "one\u2028two"}, ensure_ascii=False) + "\n" + json.dumps(TURN)},
        {"content": "notes\n" + json.dumps(TURN)},
        {"content": "notes: " + json.dumps(TURN) + " end"},
        {"content": 'Monitor 15" notes: ' + json.dumps(TURN)},
        {"content": json.dumps(json.dumps(TURN))},
        {"content": json.dumps("abc[123]\n" + MARKER)},
        {"content": 'notes: "password": "fixture"'},
        {"content": 'other="test" password="fixture"'},
        {"content": 'export PROMPT="> " PASSWORD=";fixture-password"'},
        {"content": r'export PS1="\$ " PASSWORD=";fixture-password"'},
        {"content": 'export GREETING="Hello "$USER PASSWORD=";fixture-password"'},
        {"content": 'export GREETING=$USER" " PASSWORD="fixture-password"'},
        {"content": 'export GREETING=hi" there "again PASSWORD=",fixture"'},
        {"content": 'export GREETING=$USER"hi"again"[123] " PASSWORD="fixture-password"'},
        {"content": 'export GREETING="Hello ":text PASSWORD=";fixture-password"'},
        {"content": 'export PASSWORD=""fixture-password'},
        {"content": 'export PASSWORD="".fixture-password'},
        {"content": "export PASSWORD='',fixture-password"},
        {"content": "export PASSWORD=''fixture-password"},
        {"content": """export PASSWORD=""''"fixture-password" """},
        {"content": r'export PS1="\$[" token="]fixture"'},
        {"content": r'other="\q " Authorization: Bearer ".fixture"'},
        {"content": 'export PROMPT="Token " PASSWORD=";fixture-password"'},
        {"content": 'notes: "password" : "fixture"'},
        {"content": 'export PROMPT="abc[123] " token=",fixture"'},
        {"content": 'other="v:" Authorization: Bearer ".fixture"'},
        {"content": 'other="v[" Authorization: Bearer "]fixture"'},
        {"content": 'other="v " Authorization: Bearer " fixture"'},
        {"content": 'call("test", token="fixture")'},
        {"content": 'other="test" Authorization: Bearer "fixture"'},
        {"content": "postgresql://test:" + "abc[123]xy" + "@db.invalid/test"},
        {"content": json.dumps({"content": LOCAL_CONTACT}) + " mysql://test:" + "abc[123]xy" + "@db.invalid/test"},
        {"content": "notes [draft] " + json.dumps(TURN)},
        {"content": "notes {} then " + json.dumps([TURN])},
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
    if set(item) == {"content"}:
        for encoded in _encoded_texts(item["content"]):
            decision = await guard.validate_retain(RetainContext("lab", [{"content": encoded}], request_context))
            assert not decision.allowed and decision.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Tuesday's meeting starts at 09:00.",
        "Password rotation, API keys and tokens are on the agenda.",
        "Definir senha depois da reunião.",
        json.dumps({"content": "Digite sua senha:", "role": "user"}),
        "notes\n" + json.dumps({"content": "Digite sua senha:", "role": "user"}) + "\nnotes",
        "notes: " + json.dumps({"content": "Digite sua senha:", "role": "user"}) + " end",
        'Monitor 15" notes: ' + json.dumps({"content": "Digite sua senha:", "role": "user"}),
        "notes [draft] " + json.dumps({"content": "Digite sua senha:", "role": "user"}),
        json.dumps({"content": "password=", "role": "assistant"}),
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
        LOCAL_CONTACT,
        "notes: " + json.dumps(LOCAL_CONTACT),
        "mysql://localhost:3306\tsupport@example.invalid",
        "mongodb://localhost:27017\nsupport@example.invalid",
        '{"db":"postgresql://localhost:5432","email":"support@example.invalid"}',
        "Authorization to represent a client is pending.",
        "Authorization: Bearer ",
        "Authorization: Basic ",
        "password = ''",
        'password = ""',
        'config(password="", user="demo")',
        "UPDATE users SET password='', active=0",
        'O exemplo é password="".',
        'Monitor 15" notes: "password=" and "text"',
        'Monitor 15" then ["password="]',
        'item="demo" notes: "password=" and "text"',
        'export GREETING=hi" " notes: "password=" end',
        'export PASSWORD=""; echo next',
        "export PASSWORD='' && echo next",
        """export PASSWORD=""''""",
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
    for encoded in _encoded_texts(text):
        decision = await guard.validate_retain(RetainContext("lab", [{"content": encoded}], request_context))
        assert decision.allowed


@pytest.fixture
def guarded_api(api_client, memory, monkeypatch, guard):
    assert memory._operation_validator is None
    monkeypatch.setattr(memory, "_operation_validator", guard)
    monkeypatch.setattr(memory.audit_logger, "omit_retain_bodies", guard.omit_retain_audit_bodies)
    return api_client


@pytest_asyncio.fixture
async def bank_id(memory, request_context):
    async with temp_bank(memory, request_context, "lab-credential") as bank:
        yield bank.bank_id


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [True, False])
@pytest.mark.parametrize("in_tags", [True, False])
async def test_guard_rejects_before_writes(guarded_api, bank_id, deferred, in_tags):
    path = f"/v1/default/banks/{bank_id}"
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
async def test_guard_preserves_audit_event_without_the_refused_request(guarded_api, bank_id, memory, deferred):
    path = f"/v1/default/banks/{bank_id}"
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
    "event_spec",
    [("mcp", "retain"), ("mcp", "sync_retain"), ("system", "batch_retain"), ("http", "recall")],
)
async def test_guard_only_omits_retain_bodies(guarded_api, bank_id, memory, event_spec):
    transport, action = event_spec
    path = f"/v1/default/banks/{bank_id}"
    assert (await guarded_api.put(path, json={})).status_code == 200
    audit = memory.audit_logger
    payload = {"value": "sample"}
    audit.log_fire_and_forget(
        AuditEntry(
            action=action,
            transport=transport,
            bank_id=bank_id,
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
async def test_retain_refuses_a_password_split_across_document_parts(guarded_api, bank_id, document_id, deferred):
    path = f"/v1/default/banks/{bank_id}"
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
@pytest.mark.parametrize("other_count", [1, 2])
async def test_empty_id_is_grouped_only_in_a_shared_batch(guard, request_context, document_id, other_count):
    items = [{"document_id": document_id, "content": text} for text in ("password:", "fixture-value")]
    items.extend({"document_id": "other", "content": "ordinary"} for _ in range(other_count))
    result = await guard.validate_retain(RetainContext("lab", items, request_context))
    assert result.allowed is (document_id is None or other_count == 1)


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
async def test_split_batch_rejects_anonymous_child_before_writes(guarded_api, bank_id, deferred):
    path = f"/v1/default/banks/{bank_id}"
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


@pytest.mark.asyncio
async def test_batch_document_takes_precedence_before_dispatch(guard, request_context):
    items = [{"content": "password:"}, {"content": "fixture", "document_id": "b"}]
    result = await guard.validate_retain(RetainContext("lab", items, request_context, document_id="a"))
    assert not result.allowed and result.status_code == 422
    assert "document_id" not in items[0]


@pytest.mark.asyncio
async def test_refused_session_turn_is_correctable_before_save(guarded_api, memory, request_context, monkeypatch):
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    use_queue(memory, monkeypatch)
    saved = []

    async def submit(bank_id, contents, *, operation_id, **kwargs):
        ctx = RetainContext(bank_id, contents, request_context)
        result = await memory._operation_validator.validate_retain(ctx)
        assert result.allowed
        saved.append(contents[0]["content"])
        return await complete_stub_retain(memory, bank_id, contents, operation_id)

    monkeypatch.setattr(memory, "submit_async_retain", submit)
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(True)
        options = SessionOptions(document=True, thoughts=False)
        deferred = SessionOptions(document=False, thoughts=False)
        before_save = SessionMessage(
            id="first", role="assistant", content="password\nHindsight thought #1 — all clear\n=fixture"
        )
        with pytest.raises(OperationValidationError) as refused:
            await bank.append_turn("s1", [before_save], deferred)
        assert refused.value.status_code == 422
        blocks = [ContentPart(type="text", text=text) for text in ("password:", "fixture")]
        for value in (MARKER, blocks):
            bad = SessionMessage(id="first", role="user", content=value)
            with pytest.raises(OperationValidationError) as refused:
                await bank.append_turn("s1", [bad], options)
            assert refused.value.status_code == 422
            assert not saved and await bank.save_plan("s1") is None
        prompts = ["Digite sua senha:", "Authorization: Bearer ", "Authorization: Basic ", LOCAL_CONTACT]
        clean = [
            SessionMessage(id=key, role="user", content=value)
            for key, value in zip(("first", "second", "third", "fourth"), prompts, strict=True)
        ]
        await bank.append_turn("s1", clean, options)
        assert len(saved) == 1 and MARKER not in saved[0]
        assert all(json.dumps(prompt, ensure_ascii=False)[1:-1] in saved[0] for prompt in prompts)
        assert await bank.save_plan("s1") is None


@pytest.mark.asyncio
async def test_validator_without_input_hook_still_accepts_text_and_sessions(
    memory, request_context, monkeypatch, guard
):
    legacy = SimpleNamespace(
        validate_bank_write=guard.validate_bank_write,
        validate_bank_read=guard.validate_bank_read,
        resolve_tag_scope=guard.resolve_tag_scope,
        resolve_write_tag_scope=guard.resolve_write_tag_scope,
        on_session_turns_appended=guard.on_session_turns_appended,
    )
    items = [
        MemoryItem(content="page⟦hs-att:000000000000⟧"),
        MemoryItem.model_validate({"content": [{"type": "text", "text": "ordinary"}]}),
    ]
    validate_original_text(items, legacy)
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(True)
        with monkeypatch.context() as scoped:
            scoped.setattr(memory, "_operation_validator", legacy)
            message = SessionMessage(id="one", role="user", content="ordinary")
            await bank.append_turn("s1", [message], SessionOptions(document=False, thoughts=False))
        turns = await memory.sessions.turns.read(bank.bank_id, "s1", from_seq=1, to_seq=1, limit=1)
        assert [turn.content for turn in turns] == ["ordinary"]
