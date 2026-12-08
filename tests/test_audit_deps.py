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


def test_parse_lock_handles_multiline_via_and_recursive_in_includes(tmp_path):
    """#31: Multi-line `# via` blocks and `-r` includes in `.in` files classify direct deps."""
    base_in = tmp_path / "requirements.in"
    base_in.write_text("anyio>=4.0\nbeautifulsoup4[lxml]>=4.12\n", encoding="utf-8")
    dev_in = tmp_path / "requirements-dev.in"
    dev_in.write_text("-r requirements.in\npytest>=9.0\n", encoding="utf-8")
    dev_txt = tmp_path / "requirements-dev.txt"
    dev_txt.write_text(
        "anyio==4.16.0 \\\n"
        "    --hash=sha256:aaa\n"
        "    # via\n"
        "    #   -r requirements.in\n"
        "    #   httpx\n"
        "beautifulsoup4==4.15.0\n"
        "    # via\n"
        "    #   -r requirements.in\n"
        "    #   markdownify\n"
        "pytest==9.2.0\n"
        "    # via -r requirements-dev.in\n"
        "transitive==1.0.0\n"
        "    # via anyio\n",
        encoding="utf-8",
    )
    pinned, direct = audit_deps.parse_lock(str(dev_txt))
    assert len(pinned) == 4
    assert direct == {"anyio", "beautifulsoup4", "pytest"}


def test_parse_lock_on_real_requirements_dev():
    """#31: Verify real requirements-dev.txt catches multi-line `# via -r requirements.in` deps."""
    _pinned, direct = audit_deps.parse_lock("requirements-dev.txt")
    # Previously missed due to multi-line `# via` blocks + `-r requirements.in`.
    assert {"anyio", "beautifulsoup4", "httpx", "pytest", "jsonschema"}.issubset(direct)


def test_osv_error_kept_separate_and_fails_closed_under_fail_on_vulnerable(
    tmp_path, monkeypatch, capsys
):
    """#31: OSV errors aren't overwritten by repo_health errors and fail closed under --fail-on vulnerable."""
    req = tmp_path / "reqs.txt"
    req.write_text("demo==1.0.0\n    # via -r reqs.in\n", encoding="utf-8")

    monkeypatch.setattr(
        audit_deps,
        "pypi_report",
        lambda name, pinned: {
            "name": name,
            "pinned": pinned,
            "latest_stable": pinned,
            "published": "2026-12-01",
            "age_days": 5,
            "pinned_yanked": False,
            "deprecated": [],
            "repo": "https://github.com/org/demo",
        },
    )
    monkeypatch.setattr(audit_deps, "repo_health", lambda url: {"error": "HTTP 403"})
    monkeypatch.setattr(audit_deps, "osv_report", lambda name, ver: ([], "OSV query failed: timeout"))

    rc = audit_deps.main(["-r", str(req), "--fail-on", "vulnerable"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "repo lookup failed: HTTP 403" in out
    assert "OSV lookup failed: OSV query failed: timeout" in out

    # --fail-on none still exits 0 even on OSV outage.
    rc_none = audit_deps.main(["-r", str(req), "--fail-on", "none"])
    assert rc_none == 0


def test_repo_idle_fails_under_fail_on_stale(tmp_path, monkeypatch):
    """#31: REPO-IDLE (rank 5) must trigger exit 1 under --fail-on stale."""
    req = tmp_path / "reqs.txt"
    req.write_text("demo==1.0.0\n    # via -r reqs.in\n", encoding="utf-8")

    monkeypatch.setattr(
        audit_deps,
        "pypi_report",
        lambda name, pinned: {
            "name": name,
            "pinned": pinned,
            "latest_stable": pinned,
            "published": "2026-11-01",
            "age_days": 30,
            "pinned_yanked": False,
            "deprecated": [],
            "repo": "https://github.com/org/demo",
        },
    )
    monkeypatch.setattr(
        audit_deps,
        "repo_health",
        lambda url: {
            "archived": False,
            "pushed_at": "2020-01-01T00:00:00Z",
            "stars": 10,
            "issues": 1,
            "full_name": "org/demo",
        },
    )
    monkeypatch.setattr(audit_deps, "osv_report", lambda name, ver: ([], ""))

    assert audit_deps.main(["-r", str(req), "--fail-on", "stale"]) == 1
    assert audit_deps.main(["-r", str(req), "--fail-on", "vulnerable"]) == 0


def test_pypi_lookup_error_does_not_crash_and_fails_closed(tmp_path, monkeypatch, capsys):
    """#46: PyPI errors are reported per-package instead of crashing pool.map and fail closed."""
    req = tmp_path / "requirements.txt"
    req.write_text("demo==1.0.0\n", encoding="utf-8")

    def boom(url, *args, **kwargs):
        raise OSError("network unreachable")

    monkeypatch.setattr(audit_deps, "get_json", boom)
    monkeypatch.setattr(audit_deps, "osv_report", lambda name, ver: ([], ""))

    rc_stale = audit_deps.main(["-r", str(req), "--repos", "off", "--fail-on", "stale"])
    out = capsys.readouterr().out
    assert rc_stale == 1
    assert "PyPI lookup failed" in out
    assert "OUTDATED" not in out

    rc_none = audit_deps.main(["-r", str(req), "--repos", "off", "--fail-on", "none"])
    assert rc_none == 0
