"""Tests for decompose_triage_task — the DB-layer atomic fan-out
from the triage column. LLM-free by design.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_graph import decompose_triage_task
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _create_triage(conn, title="rough idea", body=None, assignee=None, tenant=None):
    return kb.create_task(
        conn,
        title=title,
        body=body,
        assignee=assignee,
        tenant=tenant,
        triage=True,
    )


def test_decompose_creates_children_and_promotes_root(kanban_home):
    with kbc.connect() as conn:
        tid = _create_triage(conn, title="ship a feature")
        assert kb.get_task(conn, tid).status == "triage"

    children = [
        {"title": "research", "body": "look at prior art", "assignee": "researcher", "parents": []},
        {"title": "build it", "body": "write code", "assignee": "engineer", "parents": [0]},
    ]
    with kbc.connect() as conn:
        child_ids = decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=children,
            author="decomposer",
        )
    assert child_ids is not None
    assert len(child_ids) == 2

    with kbc.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, child_ids[0])
        c1 = kb.get_task(conn, child_ids[1])

    # Root flipped to todo with orchestrator assignee, gated by children.
    assert root.status == "todo"
    assert root.assignee == "orchestrator"
    # First child has no internal parents → ready on recompute_ready.
    assert c0.status == "ready"
    assert c0.assignee == "researcher"
    # Second child has parents=[0] → stays in todo until c0 completes.
    assert c1.status == "todo"
    assert c1.assignee == "engineer"


def test_decompose_records_audit_comment_and_event(kanban_home):
    with kbc.connect() as conn:
        tid = _create_triage(conn)
        child_ids = decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[{"title": "task A", "assignee": "researcher"}],
            author="alice",
        )
    assert child_ids is not None

    with kbc.connect() as conn:
        comments = kb.list_comments(conn, tid)
        events = kb.list_events(conn, tid)

    assert comments
    assert any(ev.kind == "decomposed" for ev in events)






# --- data-key ordering (local patch, 30 Dec 2026) ---------------------------


def test_data_key_order_rejects_required_before_added():
    from hermes_cli.kanban_db_graph import _validate_children_graph

    children = [
        {"title": "make shield required in the loader", "assignee": "dev",
         "needs_keys": ["enemies.shield"]},
        {"title": "add shield:0 to the enemy data", "assignee": "dev",
         "parents": [0], "adds_keys": ["enemies.shield"]},
    ]
    with pytest.raises(ValueError, match="needs data key"):
        _validate_children_graph(children)


def test_data_key_order_accepts_adder_before_needer():
    from hermes_cli.kanban_db_graph import _validate_children_graph

    children = [
        {"title": "add shield:0 to the enemy data", "assignee": "dev",
         "adds_keys": ["enemies.shield"]},
        {"title": "make shield required in the loader", "assignee": "dev",
         "parents": [0], "needs_keys": ["enemies.shield"]},
    ]
    _validate_children_graph(children)  # must not raise


def test_data_key_order_rejects_needer_not_descended_from_adder():
    from hermes_cli.kanban_db_graph import _validate_children_graph

    children = [
        {"title": "add shield:0 to the enemy data", "assignee": "dev",
         "adds_keys": ["enemies.shield"]},
        {"title": "make shield required in the loader", "assignee": "dev",
         "needs_keys": ["enemies.shield"]},
    ]
    with pytest.raises(ValueError, match="not an ancestor"):
        _validate_children_graph(children)


def test_data_key_order_ignores_keys_no_sibling_adds():
    from hermes_cli.kanban_db_graph import _validate_children_graph

    children = [{"title": "uses an existing key", "assignee": "dev",
                 "needs_keys": ["enemies.hp"]}]
    _validate_children_graph(children)  # assumed already in the repo


def test_data_key_fields_must_be_string_lists():
    from hermes_cli.kanban_db_graph import _validate_children_graph

    with pytest.raises(ValueError, match="list of non-empty strings"):
        _validate_children_graph([{"title": "x", "adds_keys": ["ok", ""]}])
