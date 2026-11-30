import json
from unittest.mock import Mock

import pytest
import requests

import engine
from tools import execute_tool, get_webpage_content


def response(status, payload):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode("utf-8")
    return result


@pytest.mark.parametrize("jina_key", ["jina-test", None])
def test_monid_webpage_content(monkeypatch, jina_key):
    monkeypatch.setenv("MONID_API_KEY", "monid-test")
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    post = Mock(return_value=response(200, {"output": {"content": "# Example"}}))
    monkeypatch.setattr(requests, "post", post)
    get = Mock(side_effect=AssertionError("Unexpected GET"))
    monkeypatch.setattr(requests, "get", get)

    url = "https://example.com/网页"
    result = execute_tool("get_webpage_content", {"url": url}, jina_api_key=jina_key)

    assert result == "# Example"
    post.assert_called_once()
    assert post.call_args.args == ("https://api.monid.ai/v1/run",)
    assert post.call_args.kwargs["headers"] == {
        "Authorization": "Bearer monid-test",
        "Content-Type": "application/json; charset=utf-8",
    }
    data = post.call_args.kwargs["data"]
    assert url.encode("utf-8") in data
    assert json.loads(data) == {
        "provider": "litescrape",
        "endpoint": "/web/fetch",
        "input": {
            "queryParams": {"timeout": 10},
            "body": {"url": url, "respond_with": "markdown", "token_budget": 100_000},
        },
    }
    get.assert_not_called()


def test_engine_registers_webpage_tool_with_monid_only(monkeypatch):
    monkeypatch.setenv("MONID_API_KEY", "monid-test")
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    monkeypatch.setattr(engine, "Sandbox", Mock())
    thinking_loop = Mock(return_value=[])
    monkeypatch.setattr(engine, "thinking_loop", thinking_loop)
    monkeypatch.setattr(engine, "send_message_to_api", Mock(return_value={"content": "Done"}))

    engine.complete_reasoning_task("Read a webpage", api_key="model-test")

    thinking_loop.assert_called_once()
    registered_tools = thinking_loop.call_args.args[2]
    assert any(tool["function"]["name"] == "get_webpage_content" for tool in registered_tools)


def test_monid_provider_error_matches_jina(monkeypatch):
    monkeypatch.setenv("MONID_API_KEY", "monid-test")
    post = Mock(return_value=response(200, {
        "status": "COMPLETED",
        "providerResponse": {"httpStatus": 404, "error": {"message": "Not found"}},
    }))
    monkeypatch.setattr(requests, "post", post)

    assert get_webpage_content("https://example.com/missing") == (
        "Failed to retrieve content. Status code: 404"
    )


def test_monid_polls_until_completed(monkeypatch):
    monkeypatch.setenv("MONID_API_KEY", "monid-test")
    monkeypatch.setattr("tools.time.sleep", Mock())
    monkeypatch.setattr(requests, "post", Mock(return_value=response(202, {"runId": "run-1"})))
    get = Mock(side_effect=[
        response(200, {"status": "RUNNING"}),
        response(200, {"status": "COMPLETED", "output": {"content": "# Example"}}),
    ])
    monkeypatch.setattr(requests, "get", get)

    assert get_webpage_content("https://example.com") == "# Example"
    assert get.call_count == 2
    for call in get.call_args_list:
        assert call.args == ("https://api.monid.ai/v1/runs/run-1",)
        assert call.kwargs["headers"] == {"Authorization": "Bearer monid-test"}
        assert 0 < call.kwargs["timeout"] <= 10


def test_webpage_content_without_monid_key(monkeypatch):
    monkeypatch.delenv("MONID_API_KEY", raising=False)
    get = Mock(return_value=Mock(status_code=200, text="# Example"))
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", Mock(side_effect=AssertionError("Unexpected POST")))

    assert get_webpage_content("https://example.com") == "Error: Jina API key not provided"
    assert get_webpage_content("https://example.com", "jina-test") == "# Example"
    get.assert_called_once_with(
        "https://r.jina.ai/https%3A%2F%2Fexample.com",
        headers={"Authorization": "Bearer jina-test"},
        timeout=10,
    )
