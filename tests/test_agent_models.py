from fastapi.testclient import TestClient

from acetate import agent


def test_model_catalog_groups_flatten_to_unique_allowlist():
    grouped = [model for group in agent.MODEL_GROUPS for model in group["models"]]
    selections = [agent.model_id(model) for model in agent.MODELS]

    assert agent.MODELS == grouped
    assert len(agent.MODELS) == 5
    assert len(set(selections)) == len(agent.MODELS)
    assert len({model["label"] for model in agent.MODELS}) == len(agent.MODELS)
    assert agent.ALLOWED == set(selections)


def test_default_model_uses_only_allowlisted_overrides(monkeypatch):
    monkeypatch.delenv("ACETATE_LLM_MODEL", raising=False)
    assert agent.default_model() == "z-ai/glm-5.2"

    monkeypatch.setenv("ACETATE_LLM_MODEL", "openai/gpt-6.2-sol")
    assert agent.default_model() == "openai/gpt-6.2-sol"

    monkeypatch.setenv("ACETATE_LLM_MODEL", "openai/gpt-5.6-luna")
    assert agent.default_model() == "z-ai/glm-5.2"


def test_web_model_selection_falls_back_for_retired_or_unlisted_models(monkeypatch):
    monkeypatch.delenv("ACETATE_LLM_MODEL", raising=False)

    assert agent.resolve_model("openai/gpt-6.3-astra") == "openai/gpt-6.3-astra"
    assert agent.resolve_model("vendor/unlisted-model") == "z-ai/glm-5.2"
    assert agent.resolve_model("openai/gpt-oss-120b@cerebras") == "z-ai/glm-5.2"


def test_fast_selection_prefers_openai_fast_endpoint(monkeypatch):
    fast = "openai/gpt-6.2-sol@fast"
    monkeypatch.setattr(agent, "MODEL_PREFIX", "")
    assert agent.resolve_model(fast) == fast
    assert agent.model_request_kwargs(fast) == {
        "model": "openai/gpt-6.2-sol",
        "extra_body": {"provider": {"order": ["openai/fast"]}},
    }

    monkeypatch.setattr(agent, "MODEL_PREFIX", "openrouter/")
    assert agent.model_request_kwargs(fast) == {
        "model": "openrouter/openai/gpt-6.2-sol",
        "extra_body": {"provider": {"order": ["openai/fast"]}},
    }
    assert agent.model_request_kwargs("openai/gpt-6.2-sol") == {
        "model": "openrouter/openai/gpt-6.2-sol",
    }


def test_chat_page_renders_grouped_model_picker(conn, monkeypatch):
    path = conn.execute("PRAGMA database_list").fetchone()["file"]
    monkeypatch.setenv("ACETATE_DB", path)
    monkeypatch.setenv("ACETATE_AUTH_MODE", "local")
    monkeypatch.delenv("ACETATE_LLM_MODEL", raising=False)
    from acetate import auth

    monkeypatch.setattr(auth, "load_credentials", lambda: None)
    from acetate import web

    page = TestClient(web.app).get("/chat")

    assert page.status_code == 200
    assert '<optgroup label="Everyday">' in page.text
    assert '<optgroup label="Premium">' in page.text
    assert page.text.count("<option") == len(agent.MODELS)
    assert 'value="z-ai/glm-5.2" selected' in page.text
    assert 'value="openai/gpt-6.2-sol@fast"' in page.text
