"""Tests for scripts/audit_deps.py."""

import scripts.audit_deps as audit_deps


def test_repo_health_rest_fallback_projects_fields_without_overwriting_name(monkeypatch):
    monkeypatch.setattr(audit_deps, "which", lambda _cmd: None)
    monkeypatch.setattr(
        audit_deps,
        "get_json",
        lambda url, payload=None, token="": {
            "name": "python-certifi",
            "archived": False,
            "pushed_at": "2026-12-01T00:00:00Z",
            "stargazers_count": 900,
            "open_issues_count": 4,
            "default_branch": "main",
        },
    )

    health = audit_deps.repo_health("https://github.com/certifi/python-certifi")
    assert health == {
        "archived": False,
        "pushed_at": "2026-12-01T00:00:00Z",
        "stars": 900,
        "issues": 4,
        "full_name": "certifi/python-certifi",
    }
    assert "name" not in health

    rep = {"name": "certifi", "pinned": "2026.1.1"}
    rep.update(health)
    assert rep["name"] == "certifi"
    assert rep["stars"] == 900
