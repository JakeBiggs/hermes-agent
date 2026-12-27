"""Tests for kanban.workspace_mode (hermes_cli/kanban_worker_preflight.workspace_mode_for,
create_task's shared-checkout default and the decomposer's shared-checkout prompt rules).

Run with:  venv/bin/python -m unittest tests.hermes_cli.test_kanban_workspace_mode -v
(unittest, not pytest: runs in the hermes venv with no test deps installed.)
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import tempfile
import time
import unittest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_worker_preflight as pf


def _cfg_text(**kanban) -> str:
    base = {
        "local_mode": False,
        "orchestrator_profile": "orch",
        "default_assignee": "web-dev",
    }
    for k, v in kanban.items():
        if v is not None:
            base[k] = v
    lines = ["kanban:"]
    for k, v in base.items():
        if isinstance(v, bool):
            sv = "true" if v else "false"
        else:
            sv = "'" + str(v).replace("'", "''") + "'"
        lines.append(f"  {k}: {sv}")
    return "\n".join(lines) + "\n"


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp(dir="/tmp", prefix="wm-test-"))
        self._env = {k: os.environ.get(k) for k in ("HERMES_HOME", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD")}
        os.environ["HERMES_HOME"] = str(self.tmp)
        os.environ["HERMES_KANBAN_DB"] = str(self.tmp / "kanban.db")
        os.environ["HERMES_KANBAN_BOARD"] = "default"
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self._seq = 0
        self.write_cfg()
        self.write_board("default", default_workdir=str(self.repo))
        kb.init_db()
        self.conn = kbc.connect()

    def tearDown(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_cfg(self, **kanban) -> None:
        self._seq += 1
        extra = f"# seq {self._seq} {time.time_ns()}\n"
        (self.tmp / "config.yaml").write_text(_cfg_text(**kanban) + extra, encoding="utf-8")

    def write_board(self, slug: str, **meta) -> None:
        path = kbb.board_metadata_path(slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"slug": slug}
        data.update(meta)
        path.write_text(json.dumps(data), encoding="utf-8")


class TestWorkspaceModeSetting(_Base):
    def test_absent_everywhere_means_worktree(self) -> None:
        self.assertEqual(pf.workspace_mode_for("default"), "worktree")

    def test_config_shared(self) -> None:
        self.write_cfg(workspace_mode="shared")
        self.assertEqual(pf.workspace_mode_for("default"), "shared")

    def test_board_json_wins_over_config(self) -> None:
        self.write_cfg(workspace_mode="shared")
        self.write_board("other", default_workdir=str(self.repo), workspace_mode="worktree")
        self.assertEqual(pf.workspace_mode_for("default"), "shared")
        self.assertEqual(pf.workspace_mode_for("other"), "worktree")

    def test_invalid_value_falls_back_to_worktree(self) -> None:
        self.write_cfg(workspace_mode="nonsense")
        self.assertEqual(pf.workspace_mode_for("default"), "worktree")
        self.write_cfg(workspace_mode="shared")
        self.write_board("bad", default_workdir=str(self.repo), workspace_mode="nope")
        # an invalid board value is ignored, the config value applies
        self.assertEqual(pf.workspace_mode_for("bad"), "shared")


class TestSharedCheckoutDefault(_Base):
    def test_worktree_mode_keeps_scratch(self) -> None:
        tid = kb.create_task(self.conn, title="wm scratch", board="default")
        t = kb.get_task(self.conn, tid)
        self.assertEqual(t.workspace_kind, "scratch")

    def test_shared_mode_uses_board_checkout(self) -> None:
        self.write_cfg(workspace_mode="shared")
        tid = kb.create_task(self.conn, title="wm shared", board="default")
        t = kb.get_task(self.conn, tid)
        self.assertEqual(t.workspace_kind, "dir")
        self.assertEqual(os.path.realpath(t.workspace_path), os.path.realpath(str(self.repo)))

    def test_explicit_scratch_survives_shared_mode(self) -> None:
        self.write_cfg(workspace_mode="shared")
        tid = kb.create_task(self.conn, title="wm explicit scratch", workspace_kind="scratch", board="default")
        t = kb.get_task(self.conn, tid)
        self.assertEqual(t.workspace_kind, "scratch")

    def test_explicit_dir_wins_in_worktree_mode(self) -> None:
        tid = kb.create_task(self.conn, title="wm explicit dir", workspace_kind="dir",
                             workspace_path=str(self.repo), board="default")
        t = kb.get_task(self.conn, tid)
        self.assertEqual(t.workspace_kind, "dir")
        self.assertEqual(t.workspace_path, str(self.repo))

    def test_shared_mode_without_repo_stays_scratch(self) -> None:
        self.write_cfg(workspace_mode="shared")
        self.write_board("norepo")
        tid = kb.create_task(self.conn, title="wm no repo", board="norepo")
        t = kb.get_task(self.conn, tid)
        self.assertEqual(t.workspace_kind, "scratch")


class TestDecomposePrompt(_Base):
    def _prompt(self) -> str:
        from hermes_cli import kanban_decompose as kd
        return kd._system_prompt()

    def test_shared_mode_appends_chain_rules(self) -> None:
        self.write_cfg(workspace_mode="shared")
        p = self._prompt()
        self.assertIn("SHARED CHECKOUT", p)
        self.assertIn("parents=[i-1]", p)

    def test_worktree_mode_has_no_shared_rules(self) -> None:
        self.assertNotIn("SHARED CHECKOUT", self._prompt())
