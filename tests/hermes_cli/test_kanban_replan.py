"""Tests for the local_mode replan loop (hermes_cli/kanban_replan.py) and the shared
local-route predicate (kanban_worker_preflight.local_mode_task_route).

Run with:  venv/bin/python -m unittest tests.hermes_cli.test_kanban_replan -v
(unittest, not pytest: runs in the hermes venv with no test deps installed.)
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import sqlite3
import tempfile
import time
import unittest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_replan as kr
from hermes_cli import kanban_worker_preflight as pf

TARGET = {"model": "qwen4-test", "provider": "custom:LLAMACPP STRATA", "base_url": "http://127.0.0.1:9/v1"}


def _cfg_text(extra: str = "", **kanban) -> str:
    base = {
        "local_mode": True, "local_mode_model": "qwen4-test",
        "local_mode_provider": "custom:LLAMACPP STRATA",
        "local_mode_base_url": "http://127.0.0.1:9/v1",
        "orchestrator_profile": "orch", "default_assignee": "web-dev",
    }
    for k, v in kanban.items():
        if v is not None:
            base[k] = v
    lines = ["kanban:"]
    for k, v in base.items():
        if isinstance(v, bool):
            sv = "true" if v else "false"
        elif isinstance(v, (int, float)):
            sv = str(v)
        else:
            sv = "'" + str(v).replace("'", "''") + "'"
        lines.append(f"  {k}: {sv}")
    return "\n".join(lines) + "\n" + extra + "\n"


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp(dir="/tmp", prefix="replan-test-"))
        self._env = {k: os.environ.get(k) for k in ("HERMES_HOME", "HERMES_KANBAN_DB")}
        os.environ["HERMES_HOME"] = str(self.tmp)
        os.environ["HERMES_KANBAN_DB"] = str(self.tmp / "kanban.db")
        self._seq = 0
        self.write_cfg()
        kb.init_db()
        self.conn = kbc.connect()
        self._patch = []

    def tearDown(self) -> None:
        for (mod, name, old) in reversed(self._patch):
            setattr(mod, name, old)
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
        extra = f"# seq {self._seq} {time.time_ns()}"
        (self.tmp / "config.yaml").write_text(_cfg_text(extra, **kanban), encoding="utf-8")

    def patch(self, mod, name, value):
        self._patch.append((mod, name, getattr(mod, name)))
        setattr(mod, name, value)

    # --- fixtures ------------------------------------------------------------

    def plan_card(self, model="qwen4-test", provider="custom:LLAMACPP STRATA"):
        return kb.create_task(self.conn, title="PLAN ticket", body="plan", assignee="orch",
                              model_override=model, provider_override=provider)

    def failed_card(self, *, title="TPLAN step 7: too big", assignee="web-dev",
                    model_override=None, provider_override=None, parents=(), body=None,
                    with_gave_up=True, workspace=None, first_timeout=False, outcome="timed_out"):
        tid = kb.create_task(self.conn, title=title, assignee=assignee, parents=parents,
                             body=body or "rewrite the big check\nctx /work/plan/00-context.md\n",
                             workspace_kind="dir" if workspace else None,
                             workspace_path=workspace, model_override=model_override,
                             provider_override=provider_override, max_runtime_seconds=1800)
        now = int(time.time())
        err = "elapsed 1801s > limit 1800s"
        with kb.write_txn(self.conn):
            if first_timeout:
                # one timed-out attempt, breaker NOT tripped: the card is back in ready
                self.conn.execute(
                    "UPDATE tasks SET status='ready', consecutive_failures=1, "
                    "last_failure_error=?, started_at=? WHERE id=?", (err, now - 1801, tid))
                kb._append_event(self.conn, tid, "timed_out", {
                    "pid": 1234, "elapsed_seconds": 1801, "limit_seconds": 1800,
                    "sigkill": False, "retry_status": "ready"})
            else:
                self.conn.execute(
                    "UPDATE tasks SET status='blocked', consecutive_failures=2, "
                    "last_failure_error=?, started_at=? WHERE id=?", (err, now - 1801, tid))
            self.conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at, "
                "error, metadata, max_runtime_seconds) VALUES (?,?,?,?,?,?,?,?,?)",
                (tid, assignee, outcome, outcome, now - 1801, now, err,
                 json.dumps({"elapsed_seconds": 1801, "limit_seconds": 1800}), 1800))
            if not first_timeout and with_gave_up:
                kb._append_event(self.conn, tid, "gave_up", {
                    "failures": 2, "effective_limit": 2, "error": err,
                    "trigger_outcome": outcome, "retry_status": "ready"})
        return tid

    def rows(self, sql, args=()):
        return self.conn.execute(sql, args).fetchall()

    def events(self, tid, kind):
        return self.rows("SELECT payload FROM task_events WHERE task_id=? AND kind=? ORDER BY id", (tid, kind))


class TestPredicate(_Base):
    def test_local_mode_task_route(self):
        # no override, local worker profile -> local
        self.assertTrue(pf.local_mode_task_route({"assignee": "web-dev", "model_override": None}, TARGET))
        self.assertTrue(pf.local_mode_task_route({"assignee": "reviewer", "model_override": None}, TARGET))
        # a card with its own cloud override is NOT local, whatever the assignee
        self.assertFalse(pf.local_mode_task_route(
            {"assignee": "web-dev", "model_override": "deepseek-v4-flash",
             "provider_override": "deepseek"}, TARGET))
        # pinned to the local model/provider -> local, even on a non-worker profile
        self.assertTrue(pf.local_mode_task_route(
            {"assignee": "orch", "model_override": "qwen4-test",
             "provider_override": "custom:LLAMACPP STRATA"}, TARGET))
        # planner profile with no override -> NOT local (cloud route)
        self.assertFalse(pf.local_mode_task_route({"assignee": "orch", "model_override": None}, TARGET))

    def test_route_for_task_gated_by_local_mode(self):
        self.assertTrue(pf.local_mode_route_for_task({"assignee": "web-dev", "model_override": None}))
        self.write_cfg(local_mode=False)
        self.assertFalse(pf.local_mode_route_for_task({"assignee": "web-dev", "model_override": None}))
        self.assertIsNone(kr.replan_settings())


class TestSettings(_Base):
    def test_settings_on(self):
        s = kr.replan_settings()
        self.assertIsNotNone(s)
        self.assertEqual((s["max_replans"], s["max_depth"], s["runtime"]), (6, 3, 2400))
        self.assertEqual(s["target"]["model"], "qwen4-test")

    def test_settings_off_when_replan_false(self):
        self.write_cfg(replan=False)
        self.assertIsNone(kr.replan_settings())

    def test_tick_noop_when_local_mode_off(self):
        self.write_cfg(local_mode=False)
        self.failed_card()
        stats = kr.replan_tick(self.conn, board=None)
        self.assertEqual(stats, {"filed": 0, "applied": 0})
        self.assertEqual(kr._replan_count(self.conn), 0)


class TestFiling(_Base):
    def test_files_replan_card(self):
        self.plan_card()
        repo = self.tmp / "repo"
        repo.mkdir()
        tid = self.failed_card(workspace=str(repo))
        stats = kr.replan_tick(self.conn, board=None)
        self.assertEqual(stats["filed"], 1)
        replans = self.rows("SELECT * FROM tasks WHERE title LIKE 'REPLAN d%'")
        self.assertEqual(len(replans), 1)
        r = replans[0]
        self.assertTrue(r["title"].startswith(f"REPLAN d1 {tid}:"))
        self.assertEqual(r["assignee"], "orch")
        self.assertEqual(r["model_override"], "qwen4-test")
        self.assertEqual(r["provider_override"], "custom:LLAMACPP STRATA")
        self.assertEqual(r["max_runtime_seconds"], 2400)
        self.assertEqual(r["idempotency_key"], f"replan:{tid}:1")
        self.assertEqual(r["workspace_kind"], "dir")
        self.assertEqual(r["workspace_path"], str(repo))
        self.assertIn(r["status"], ("ready",))
        body = r["body"]
        for needle in ("PLANNER for this board, NOT a worker",
                       "SPLIT IS REQUIRED", "REALIGN is NOT allowed",
                       "created_cards", "new_cards",
                       "REPLAN generation 1 of at most 3",
                       "timed_out", "after 1801 (limit 1800s)",
                       "TPLAN step 7: too big",
                       f"Do NOT make {tid} a parent"):
            self.assertIn(needle, body)
        self.assertNotIn("(B) REALIGN", body, "a timeout replan must not offer REALIGN")
        req = self.events(r["id"], "replan_request")
        self.assertEqual(len(req), 1)
        self.assertTrue(json.loads(req[0]["payload"])["split_only"])
        ev = self.events(tid, "replan_filed")
        self.assertEqual(len(ev), 1)
        self.assertEqual(json.loads(ev[0]["payload"])["replan"], r["id"])
        # idempotent: a second tick files nothing more
        stats2 = kr.replan_tick(self.conn, board=None)
        self.assertEqual(stats2["filed"], 0)
        self.assertEqual(kr._replan_count(self.conn), 1)

    def test_skips_cloud_routed_failed_card(self):
        self.plan_card()
        self.failed_card(title="xc1 SOLO (deepseek)", model_override="deepseek-v4-flash",
                         provider_override="deepseek")
        kr.replan_tick(self.conn, board=None)
        self.assertEqual(kr._replan_count(self.conn), 0)

    def test_replan_is_always_pinned_to_local_target(self):
        # whatever the board's original PLAN card used (a legacy cloud-planned board included),
        # in local mode the replan planner is the local one - never cloud
        self.plan_card(model="deepseek-v4-flash", provider="deepseek")
        self.failed_card()
        kr.replan_tick(self.conn, board=None)
        rows = self.rows("SELECT assignee, model_override, provider_override FROM tasks WHERE title LIKE 'REPLAN d%'")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["assignee"], rows[0]["model_override"], rows[0]["provider_override"]),
                         ("orch", "qwen4-test", "custom:LLAMACPP STRATA"))

    def test_skips_failed_plan_card(self):
        self.plan_card()
        tid = self.failed_card(title="PLAN ticket 2", assignee="orch",
                               model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        kr.replan_tick(self.conn, board=None)
        self.assertEqual(kr._replan_count(self.conn), 0)
        self.assertEqual(self.events(tid, "replan_capped"), [])

    def test_skips_archived_failed_card(self):
        self.plan_card()
        tid = self.failed_card()
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET status='archived' WHERE id=?", (tid,))
        kr.replan_tick(self.conn, board=None)
        self.assertEqual(kr._replan_count(self.conn), 0)

    def test_lineage_depth_cap(self):
        self.write_cfg(replan_max=50, replan_max_depth=2)
        self.plan_card()
        orig = self.failed_card()
        r1 = kb.create_task(self.conn, title=f"REPLAN d1 {orig}: x", assignee="orch",
                            model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        r2 = kb.create_task(self.conn, title=f"REPLAN d2 {r1}: x", assignee="orch",
                            model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (r2,))
            kb._append_event(self.conn, r2, "gave_up", {"failures": 2, "error": "timed out",
                                                        "trigger_outcome": "timed_out"})
        kr.replan_tick(self.conn, board=None)
        capped = self.events(r2, "replan_capped")
        self.assertEqual(len(capped), 1)
        self.assertEqual(json.loads(capped[0]["payload"])["reason"], "lineage_depth")
        # orig has its r1 already (idempotent), r1 not gave_up -> nothing new; r2 is capped
        self.assertEqual(kr._replan_count(self.conn), 2)

    def test_board_cap_is_a_rolling_window(self):
        # an old REPLAN card (older than the 24 h window) does not consume today's budget
        self.write_cfg(replan_max=1)
        self.plan_card()
        old = kb.create_task(self.conn, title="REPLAN d1 t_deadbeef: old", assignee="orch",
                             model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET created_at = created_at - ? WHERE id = ?",
                              (kr.DEFAULT_WINDOW + 60, old))
        self.failed_card(title="fresh step")
        kr.replan_tick(self.conn, board=None)
        self.assertEqual(kr._replan_count(self.conn, kr.DEFAULT_WINDOW), 1)
        self.assertEqual(len(self.rows("SELECT 1 FROM tasks WHERE title LIKE 'REPLAN d1%'")), 2)

    def test_first_timeout_files_replan_and_parks_card(self):
        self.plan_card()
        tid = self.failed_card(first_timeout=True)
        stats = kr.replan_tick(self.conn, board=None)
        self.assertEqual(stats["filed"], 1)
        self.assertEqual(kr._replan_count(self.conn), 1)
        row = self.rows("SELECT status FROM tasks WHERE id=?", (tid,))[0]
        self.assertEqual(row["status"], "blocked", "the retry must be parked once a replan is filed")
        blocked = self.events(tid, "blocked")
        self.assertEqual(len(blocked), 1)
        payload = json.loads(blocked[0]["payload"])
        self.assertTrue(payload["auto"])
        self.assertIn("awaiting replan", payload["reason"])
        # parked with a sticky block: recompute_ready leaves it alone
        kb.recompute_ready(self.conn)
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (tid,))[0]["status"], "blocked")
        # and a second tick files nothing more
        self.assertEqual(kr.replan_tick(self.conn, board=None)["filed"], 0)

    def test_lineage_depth_carries_across_splits(self):
        # finisher stamps replan_lineage on the split cards; a split card that then fails
        # counts at depth 1, so its replan is generation 2 (and capped under max_depth 1)
        self.plan_card()
        orig = self.failed_card()
        n1 = kb.create_task(self.conn, title="split 1", assignee="web-dev", created_by="orch")
        n2 = kb.create_task(self.conn, title="split 2", assignee="web-dev", created_by="orch",
                            parents=(n1,))
        rid = kb.create_task(self.conn, title=f"REPLAN d1 {orig}: x", assignee="orch",
                             model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        self.assertTrue(kb.complete_task(self.conn, rid, result="split",
                                         metadata={"new_cards": [n1, n2]}, created_cards=[n1, n2]))
        kr.replan_tick(self.conn, board=None)
        lin = self.events(n2, "replan_lineage")
        self.assertEqual(len(lin), 1)
        p = json.loads(lin[0]["payload"])
        self.assertEqual(p["depth"], 1)

        # n2 now fails: generation 2 under a 3-deep cap
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET status='blocked', consecutive_failures=2 WHERE id=?", (n2,))
            kb._append_event(self.conn, n2, "gave_up", {"failures": 2, "error": "timed out",
                                                        "trigger_outcome": "timed_out"})
        # n1 is ready and untouched; n1 must not be treated as failed
        kr.replan_tick(self.conn, board=None)
        titles = [r["title"] for r in self.rows(
            "SELECT title FROM tasks WHERE title LIKE 'REPLAN d2 " + n2 + "%'")]
        self.assertEqual(len(titles), 1)
        self.assertTrue(titles[0].startswith("REPLAN d2 " + n2 + ":"))

        # under max_depth 1 the split card's lineage is already at the cap
        self.write_cfg(replan_max=50, replan_max_depth=1)
        self.conn.execute("DELETE FROM tasks WHERE title LIKE 'REPLAN d2 " + n2 + "%'")
        self.conn.commit()
        kr.replan_tick(self.conn, board=None)
        capped = self.events(n2, "replan_capped")
        self.assertEqual(len(capped), 1)
        self.assertEqual(json.loads(capped[0]["payload"])["reason"], "lineage_depth")

    def test_snapshot_saves_patch_without_touching_checkout(self):
        import subprocess
        repo = self.tmp / "repo"
        repo.mkdir()
        plan_dir = self.tmp / "plan"
        plan_dir.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        (repo / "f.txt").write_text("one\n")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t",
                        "commit", "-qm", "init"], check=True)
        (repo / "f.txt").write_text("one\ntwo\n")
        (repo / "new.txt").write_text("x\n")
        ctx = str(plan_dir / "00-context.md")
        self.plan_card()
        tid = self.failed_card(workspace=str(repo),
                               body=f"make f.txt say two\nctx {ctx}\n")
        kr.replan_tick(self.conn, board=None)
        patch = plan_dir / f"failed-{tid}.patch"
        self.assertTrue(patch.exists(), "patch file must be written beside 00-context.md")
        text = patch.read_text()
        self.assertIn("+two", text)
        self.assertIn("new.txt", text)
        # the checkout is untouched: still dirty, nothing stashed
        st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                            capture_output=True, text=True, check=False).stdout
        self.assertIn("M f.txt", st)
        self.assertIn("?? new.txt", st)
        r = self.rows("SELECT body FROM tasks WHERE title LIKE 'REPLAN d%'")[0]
        self.assertIn("PARTIAL WORK SAVED", r["body"])
        self.assertNotIn("stash push", r["body"])

    def test_carry_over_reads_worker_log_tail(self):
        self.plan_card()
        tid = self.failed_card()
        log = kb.worker_log_path(tid, board=None)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("Session: abcdef\n[kanban-worker-exit] rc=1\nError: boom in blockInfo\n")
        kr.replan_tick(self.conn, board=None)
        body = self.rows("SELECT body FROM tasks WHERE title LIKE 'REPLAN d%'")[0]["body"]
        self.assertIn("Error: boom in blockInfo", body)
        self.assertNotIn("Session: abcdef", body)

    def test_non_timeout_failure_offers_both_options(self):
        self.plan_card()
        self.failed_card(outcome="error")
        kr.replan_tick(self.conn, board=None)
        body = self.rows("SELECT body FROM tasks WHERE title LIKE 'REPLAN d%'")[0]["body"]
        self.assertIn("SPLIT (the DEFAULT", body)
        self.assertIn("(B) REALIGN", body)
        self.assertNotIn("SPLIT IS REQUIRED", body)
        req = self.rows("SELECT e.payload FROM task_events e JOIN tasks t ON t.id = e.task_id "
                        "WHERE e.kind = 'replan_request' AND t.title LIKE 'REPLAN d%'")[0]["payload"]
        self.assertFalse(json.loads(req)["split_only"])

    def test_timeout_replan_with_one_card_is_rejected_and_refiled(self):
        self.plan_card()
        orig = self.failed_card()                       # timed_out -> split-only replan
        kr.replan_tick(self.conn, board=None)
        replans = self.rows("SELECT id, title FROM tasks WHERE title LIKE 'REPLAN d%'")
        self.assertEqual(len(replans), 1)
        r1 = replans[0]["id"]
        # planner ignores the split-only rule and REALIGNs with one new card
        n1 = kb.create_task(self.conn, title="realigned step", assignee="web-dev", created_by="orch")
        self.assertTrue(kb.complete_task(self.conn, r1, result="realigned",
                                         metadata={"new_cards": [n1]}, created_cards=[n1]))
        kr.replan_tick(self.conn, board=None)
        # the single card is rejected: stray card archived, orig not archived, replan re-filed
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (n1,))[0]["status"], "archived")
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (orig,))[0]["status"], "blocked")
        rejected = self.events(r1, "replan_under_split")
        self.assertEqual(len(rejected), 1)
        self.assertEqual(json.loads(rejected[0]["payload"])["original"], orig)
        r2 = self.rows("SELECT id, title, body FROM tasks WHERE title LIKE 'REPLAN d%' AND id != ?", (r1,))
        self.assertEqual(len(r2), 1)
        self.assertIn("SPLIT IS REQUIRED", r2[0]["body"])
        self.assertEqual(len(self.events(orig, "replan_filed")), 2)
        # the fresh split-only replan lands with 2 cards and is applied normally
        a = kb.create_task(self.conn, title="split 1", assignee="web-dev", created_by="orch")
        b = kb.create_task(self.conn, title="split 2", assignee="web-dev", created_by="orch",
                           parents=(a,))
        self.assertTrue(kb.complete_task(self.conn, r2[0]["id"], result="split into 2",
                                         metadata={"new_cards": [a, b]}, created_cards=[a, b]))
        kr.replan_tick(self.conn, board=None)
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (orig,))[0]["status"], "archived")
        self.assertEqual(len(self.events(r2[0]["id"], "replan_applied")), 1)

    def test_failed_replan_card_is_replannable(self):
        self.write_cfg(replan_max=50, replan_max_depth=3)
        self.plan_card()
        orig = self.failed_card()
        r1 = kb.create_task(self.conn, title=f"REPLAN d1 {orig}: x", assignee="orch",
                            model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (r1,))
            kb._append_event(self.conn, r1, "gave_up", {"failures": 2, "error": "timed out",
                                                        "trigger_outcome": "timed_out"})
        kr.replan_tick(self.conn, board=None)
        titles = [r["title"] for r in self.rows("SELECT title FROM tasks WHERE title LIKE 'REPLAN d2%'")]
        self.assertEqual(titles, [f"REPLAN d2 {r1}: REPLAN d1 {orig}: x"])

    def test_board_cap(self):
        self.write_cfg(replan_max=1)
        self.plan_card()
        a = self.failed_card(title="step a")
        b = self.failed_card(title="step b")
        kr.replan_tick(self.conn, board=None)
        self.assertEqual(kr._replan_count(self.conn), 1)
        capped = []
        for tid in (a, b):
            capped.extend(self.events(tid, "replan_capped"))
        self.assertEqual(len(capped), 1)
        self.assertEqual(json.loads(capped[0]["payload"])["reason"], "board_cap")
        # capped event is recorded once, not every tick
        kr.replan_tick(self.conn, board=None)
        total = sum(len(self.events(tid, "replan_capped")) for tid in (a, b))
        self.assertEqual(total, 1)


class TestFinishing(_Base):
    def _replan_done(self, orig, cards):
        rid = kb.create_task(self.conn, title=f"REPLAN d1 {orig}: x", assignee="orch",
                             model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        for c in cards:
            kb.create_task(self.conn, title="new " + c, assignee="web-dev", created_by="orch",
                           workspace_kind="dir", workspace_path="/tmp/x")
        ok = kb.complete_task(self.conn, rid, result=f"split into {len(cards)} cards",
                              metadata={"new_cards": cards}, created_cards=cards)
        self.assertTrue(ok, "complete_task returned False")
        return rid

    def test_split_relinks_dependents_and_archives_original(self):
        self.plan_card()
        orig = self.failed_card()
        dep = kb.create_task(self.conn, title="next planned step", assignee="web-dev")
        kb.link_tasks(self.conn, orig, dep)
        # planner created n1, n2 chained; n1 takes the failed card's parents (none)
        n1 = kb.create_task(self.conn, title="split 1", assignee="web-dev", created_by="orch")
        n2 = kb.create_task(self.conn, title="split 2", assignee="web-dev", created_by="orch",
                            parents=(n1,))
        rid = kb.create_task(self.conn, title=f"REPLAN d1 {orig}: x", assignee="orch",
                             model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        self.assertTrue(kb.complete_task(self.conn, rid, result="split",
                                         metadata={"new_cards": [n1, n2]}, created_cards=[n1, n2]))
        stats = kr.replan_tick(self.conn, board=None)
        self.assertGreaterEqual(stats["applied"], 1)
        self.assertEqual(kb.parent_ids(self.conn, dep), [n2])
        self.assertNotIn(orig, kb.parent_ids(self.conn, dep))
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (orig,))[0]["status"], "archived")
        applied = self.events(rid, "replan_applied")
        self.assertEqual(len(applied), 1)
        payload = json.loads(applied[0]["payload"])
        self.assertEqual(payload["original"], orig)
        self.assertEqual(payload["new_cards"], [n1, n2])
        self.assertTrue(payload["archived"])
        self.assertEqual(payload["relinked"], [dep])
        # applying again is a no-op
        stats2 = kr.replan_tick(self.conn, board=None)
        self.assertEqual(stats2["applied"], 0)

    def test_new_card_parented_to_failed_card_is_reparented(self):
        self.plan_card()
        orig = self.failed_card()
        n1 = kb.create_task(self.conn, title="split 1", assignee="web-dev", created_by="orch",
                            parents=(orig,))
        n2 = kb.create_task(self.conn, title="split 2", assignee="web-dev", created_by="orch",
                            parents=(n1,))
        rid = kb.create_task(self.conn, title=f"REPLAN d1 {orig}: x", assignee="orch",
                             model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        self.assertTrue(kb.complete_task(self.conn, rid, result="split",
                                         metadata={"new_cards": [n1, n2]}, created_cards=[n1, n2]))
        kr.replan_tick(self.conn, board=None)
        # orig had no parents: n1 loses the edge to orig and is promoted back to ready
        self.assertEqual(kb.parent_ids(self.conn, n1), [])
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (n1,))[0]["status"], "ready")
        self.assertEqual(kb.parent_ids(self.conn, n2), [n1])
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (orig,))[0]["status"], "archived")

    def test_no_new_cards_leaves_failed_card_for_operator(self):
        self.plan_card()
        orig = self.failed_card()
        rid = kb.create_task(self.conn, title=f"REPLAN d1 {orig}: x", assignee="orch",
                             model_override="qwen4-test", provider_override="custom:LLAMACPP STRATA")
        self.assertTrue(kb.complete_task(self.conn, rid, result="I am not sure how to split this"))
        stats = kr.replan_tick(self.conn, board=None)
        self.assertEqual(stats["applied"], 0)
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (orig,))[0]["status"], "blocked")
        self.assertEqual(len(self.events(rid, "replan_no_cards")), 1)
        kr.replan_tick(self.conn, board=None)
        self.assertEqual(len(self.events(rid, "replan_no_cards")), 1)


class TestDispatchCap(_Base):
    """The single-local-worker cap must not count a cloud-override card on web-dev."""

    def _dispatch(self, spawn_log):
        def fake_spawn(task, workspace, board=None):
            spawn_log.append(task.id)
            return 4242
        self.patch(kbd, "_profile_exists_fn", lambda: (lambda name: True))
        self.patch(kbd, "_run_reclaim_phase", lambda *a, **k: None)
        return kbd._dispatch_once_locked(self.conn, spawn_fn=fake_spawn, max_in_progress=5,
                                         board=None, reconcile_orphans=False)

    def test_count_running_local_tasks_uses_route_not_assignee(self):
        solo = kb.create_task(self.conn, title="solo", assignee="web-dev",
                              model_override="deepseek-v4-flash", provider_override="deepseek")
        local = kb.create_task(self.conn, title="local", assignee="web-dev")
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET status='running' WHERE id IN (?,?)", (solo, local))
        self.assertEqual(kbd.count_running_local_tasks(self.conn, pf.LOCAL_MODE_PROFILES), 1)

    def test_running_cloud_override_card_does_not_hold_local_slot(self):
        solo = kb.create_task(self.conn, title="solo", assignee="web-dev",
                              model_override="deepseek-v4-flash", provider_override="deepseek")
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET status='running', claim_lock='x:1' WHERE id=?", (solo,))
        local = kb.create_task(self.conn, title="local step", assignee="web-dev")
        log: list = []
        self._dispatch(log)
        self.assertIn(local, log, "ready local card must spawn while a cloud-override card runs")

    def test_running_local_card_holds_the_slot(self):
        running_local = kb.create_task(self.conn, title="running local", assignee="web-dev")
        with kb.write_txn(self.conn):
            self.conn.execute("UPDATE tasks SET status='running', claim_lock='x:1' WHERE id=?",
                              (running_local,))
        local2 = kb.create_task(self.conn, title="local step 2", assignee="web-dev")
        log: list = []
        self._dispatch(log)
        self.assertNotIn(local2, log, "a second local card must wait for the single local slot")


class TestDispatchIntegration(_Base):
    """The timeout -> replan path through a REAL dispatch_once tick (real reclaim phase)."""

    def test_first_timeout_replan_in_the_same_dispatch_tick(self):
        self.plan_card()
        repo = self.tmp / "repo"
        repo.mkdir()
        tid = kb.create_task(self.conn, title="step too big", assignee="web-dev",
                             workspace_kind="dir", workspace_path=str(repo), max_runtime_seconds=1)
        kb.claim_task(self.conn, tid, claimer="web-dev")
        kbd._set_worker_pid(self.conn, tid, 99999999)   # a dead pid: never signalled
        started = int(time.time()) - 30
        with kb.write_txn(self.conn):
            # the dispatcher's own claim stamp is host-prefixed; claim_task() in a test is not
            self.conn.execute("UPDATE tasks SET started_at=?, claim_lock=? WHERE id=?",
                              (started, kb._host_prefix() + "test", tid))
            self.conn.execute("UPDATE task_runs SET started_at=? WHERE task_id=? AND ended_at IS NULL",
                              (started, tid))
        # the crash sweep would reclaim a dead-pid row as crashed before the timeout sweep sees
        # it; stub ONLY that so the real stale/orphan/timeout/replan path runs.
        self.patch(kbd, "detect_crashed_workers", lambda conn, board=None: [])
        spawned = []

        def fake_spawn(task, workspace, board=None):
            spawned.append(getattr(task, "id", task))
            return 4242

        kbd.dispatch_once(self.conn, spawn_fn=fake_spawn, max_in_progress=5, reconcile_orphans=False)
        self.assertEqual(len(self.events(tid, "timed_out")), 1, "reclaim must have timed the card out")
        self.assertEqual(len(self.events(tid, "replan_filed")), 1, "the same tick files the replan")
        self.assertEqual(self.rows("SELECT status FROM tasks WHERE id=?", (tid,))[0]["status"], "blocked")
        rp = self.rows("SELECT id, title, assignee, model_override FROM tasks WHERE title LIKE 'REPLAN d1%'")
        self.assertEqual(len(rp), 1)
        self.assertEqual((rp[0]["assignee"], rp[0]["model_override"]), ("orch", "qwen4-test"))
        req = self.events(rp[0]["id"], "replan_request")
        self.assertEqual(len(req), 1)
        self.assertTrue(json.loads(req[0]["payload"])["split_only"])


class TestDecomposePrompt(_Base):
    def test_sizing_rules_are_local_mode_only(self):
        from hermes_cli import kanban_decompose as decomp
        self.assertIn("LOCAL WORKER SIZING", decomp._system_prompt())
        self.write_cfg(local_mode=False)
        self.assertNotIn("LOCAL WORKER SIZING", decomp._system_prompt())


if __name__ == "__main__":
    unittest.main(verbosity=2)
