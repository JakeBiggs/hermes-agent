"""Kanban replan loop (local_mode only; local patch, 23 Dec 2026).

kanban.local_mode routes web-dev/coder/game-dev/reviewer cards to the local Qwen
server. A step card that is simply too big for one local worker run hits its
max_runtime, retries, and gives up (blocked + gave_up). This module turns that
failure back into planned work without an operator, in two passes run inside the
dispatcher tick (kanban_db_dispatch._dispatch_once_locked):

FILING (_file_missing_replans)
  For every failed card with no REPLAN card yet, file one REPLAN card on the
  same board, assigned to kanban.orchestrator_profile pinned to the local-mode
  target (local mode is the gate, so the replan planner is always the local
  planner). "Failed" = gave_up, OR the FIRST timed_out run on a local-routed
  card: the breaker's retry would re-spawn the same too-big card, so that card
  is parked blocked (sticky) the moment its REPLAN card is filed.
  The body carries what the planner needs: outcome, elapsed, limit, error,
  consecutive failures; the carry-over note (tail of the task's worker log -
  Hermes' own per-task log, no state.db schema coupling); the checkout state
  (HEAD, status, diffstat, and the uncommitted diff SAVED AS A PATCH FILE beside
  the plan context - the checkout is NOT stashed or reset); the dependents
  waiting on the failed card; the original body verbatim; the 00-context.md path
  and the planner-brief pointer. The planner PLANs only: it creates the new step
  cards and completes with metadata {"new_cards": [...]}. A timeout failure gets
  the SPLIT-ONLY body (option REALIGN is not offered); any other failure gets
  SPLIT default + REALIGN (one new card with a refined body) as an option.

FINISHING (_finish_done_replans)
  When a REPLAN card is done with new_cards, the loop owns the mechanical part:
  every other dependent of the failed card is re-linked to the LAST new card (and
  a new card parented to the failed card is re-parented to the failed card's own
  parents), then the failed card is archived. A single-card result for a REPLAN
  card whose replan_request was split_only (the step timed out) is REJECTED:
  its card is archived, replan_under_split is recorded and the filing pass
  re-files the original with a fresh SPLIT-only replan. replan_applied is
  recorded on the REPLAN card so it is never applied twice. Every new card is stamped with a
  replan_lineage event {root, depth=parent+1} so the depth cap follows the whole
  ticket through splits, not just through replan-of-replan chains. A planner that
  produced no cards leaves the failed card as it was, for an operator.

CAPS
  Per-lineage replan depth (kanban.replan_max_depth, default 3) - a card from the
  original plan is depth 0, its first split depth 1, and so on - and a board
  budget of kanban.replan_max (default 6) REPLAN cards per rolling 24 h. Past
  either, replan_capped is recorded on the failed card once and nothing is filed.
  A failed REPLAN card is itself replannable up to the depth cap; a failed PLAN
  card is not (operator call).

GATING
  Every entry point is a no-op unless kanban.local_mode is True and
  kanban.replan is not False. A card whose worker was cloud-routed (its own
  model override, e.g. a DeepSeek baseline card) is never replanned, and the
  REPLAN card itself is always pinned to the local target (never cloud).
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from typing import Any, Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_worker_preflight as pf

logger = logging.getLogger(__name__)

REPLAN_TITLE = re.compile(r"^REPLAN d(\d+) (t_[0-9a-f]+):")
NEVER_REPLAN = frozenset({"reviewer", "merger", "qwen-vision"})
PLANNER_PROFILES = frozenset({"orch", "planner"})
_CTX_RE = re.compile(r"/[A-Za-z0-9_./-]+00-context\.md")

DEFAULT_MAX_REPLANS = 6
DEFAULT_MAX_DEPTH = 3
DEFAULT_RUNTIME = 2400
DEFAULT_WINDOW = 24 * 3600  # the board cap is a rolling 24 h budget, not a lifetime cap


# --- config / gating ---------------------------------------------------------

def _kanban_cfg() -> dict:
    try:
        cfg = pf.kanban_config()
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _cfg_int(cfg: dict, key: str, default: int, *, minimum: int = 1) -> int:
    try:
        value = int(cfg.get(key, default))
        return value if value >= minimum else default
    except (TypeError, ValueError):
        return default


def replan_settings() -> Optional[dict]:
    """The loop's settings, or None when it is off (not local mode, or kanban.replan is False)."""
    try:
        if not pf.local_mode_enabled():
            return None
        cfg = _kanban_cfg()
        if cfg.get("replan") is False:
            return None
        return {
            "max_replans": _cfg_int(cfg, "replan_max", DEFAULT_MAX_REPLANS),
            "max_depth": _cfg_int(cfg, "replan_max_depth", DEFAULT_MAX_DEPTH, minimum=0),
            "runtime": _cfg_int(cfg, "replan_runtime", DEFAULT_RUNTIME),
            "window": DEFAULT_WINDOW,
            "target": pf.local_mode_target(),
        }
    except Exception:
        logger.debug("kanban replan: settings unreadable", exc_info=True)
        return None


# --- small helpers -----------------------------------------------------------

def _append_event(conn, task_id: str, kind: str, payload: dict) -> None:
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, kind, payload)


def _has_event(conn, task_id: str, kind: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = ? LIMIT 1", (task_id, kind)
    ).fetchone() is not None


def _link_exists(conn, parent_id: str, child_id: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM task_links WHERE parent_id = ? AND child_id = ?", (parent_id, child_id)
    ).fetchone() is not None


def _is_replan_card(task: Any) -> bool:
    return bool(REPLAN_TITLE.match((pf.task_field(task, "title") or "").strip()))


def lineage_depth(conn, task: Any) -> int:
    """Replan generation this card belongs to: 0 for a card from the original plan, 1 for the
    first split of such a card, 2 for the next, ... A REPLAN card reads its generation from
    its own title (REPLAN dN); a card the finisher produced reads the replan_lineage event
    stamped on it (so the cap follows the ticket through splits); the REPLAN title chain
    walk is the fallback for cards from before lineage events."""
    tid = pf.task_field(task, "id")
    m = REPLAN_TITLE.match((pf.task_field(task, "title") or "").strip())
    if m:
        return int(m.group(1))
    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'replan_lineage' "
        "ORDER BY id DESC LIMIT 1", (tid,)
    ).fetchone()
    if ev is not None:
        try:
            payload = json.loads(pf.task_field(ev, "payload") or "{}") or {}
            return int(payload.get("depth") or 0)
        except (TypeError, ValueError):
            pass
    depth, seen, cur = 0, set(), task
    while cur is not None and pf.task_field(cur, "id") not in seen:
        seen.add(pf.task_field(cur, "id"))
        m = REPLAN_TITLE.match((pf.task_field(cur, "title") or "").strip())
        if not m:
            break
        depth += 1
        cur = conn.execute("SELECT * FROM tasks WHERE id = ?", (m.group(2),)).fetchone()
    return depth


def _lineage_root(conn, task: Any, _seen: Optional[set] = None) -> str:
    """The original planned card a lineage terminates at (for the replan_lineage root)."""
    tid = pf.task_field(task, "id")
    seen = _seen if _seen is not None else set()
    if tid in seen:
        return tid
    seen.add(tid)
    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'replan_lineage' "
        "ORDER BY id DESC LIMIT 1", (tid,)
    ).fetchone()
    if ev is not None:
        try:
            root = (json.loads(pf.task_field(ev, "payload") or "{}") or {}).get("root")
            if root:
                return str(root)
        except (TypeError, ValueError):
            pass
    m = REPLAN_TITLE.match((pf.task_field(task, "title") or "").strip())
    if m:
        parent = conn.execute("SELECT * FROM tasks WHERE id = ?", (m.group(2),)).fetchone()
        if parent is not None:
            return _lineage_root(conn, parent, seen)
    return tid


def _has_replan(conn, task_id: str) -> bool:
    """Belt-and-braces idempotency: any live REPLAN card for this task (by title). A REPLAN
    card rejected for under-splitting a timeout (replan_under_split) does not count - the
    card is replanned again."""
    for r in conn.execute("SELECT id, title FROM tasks WHERE title LIKE 'REPLAN d%'"):
        m = REPLAN_TITLE.match((pf.task_field(r, "title") or "").strip())
        if not m or m.group(2) != task_id:
            continue
        if _has_event(conn, pf.task_field(r, "id"), "replan_under_split"):
            continue
        return True
    return False


def _replan_attempt(conn, task_id: str) -> int:
    """1 + how many earlier REPLAN cards for this task were rejected (unique idempotency key
    for the next filing)."""
    n = 0
    for r in conn.execute("SELECT id, title FROM tasks WHERE title LIKE 'REPLAN d%'"):
        m = REPLAN_TITLE.match((pf.task_field(r, "title") or "").strip())
        if m and m.group(2) == task_id and _has_event(conn, pf.task_field(r, "id"), "replan_under_split"):
            n += 1
    return n + 1


def _replan_count(conn, window_seconds: Optional[int] = None) -> int:
    """REPLAN cards filed on this board, optionally only those created in the last window_seconds."""
    if window_seconds is None:
        return int(conn.execute("SELECT COUNT(*) FROM tasks WHERE title LIKE 'REPLAN d%'").fetchone()[0])
    since = int(time.time()) - int(window_seconds)
    return int(conn.execute(
        "SELECT COUNT(*) FROM tasks WHERE title LIKE 'REPLAN d%' AND created_at >= ?", (since,)
    ).fetchone()[0])


def _planner_route(target: dict) -> dict:
    """Where a REPLAN card runs: kanban.orchestrator_profile pinned to the local-mode target.
    This loop only runs inside local mode, so the replan planner is always the local planner -
    whatever the board's original PLAN card used (sniffing that card made a legacy cloud-planned
    board disable the loop, or a changed planner route shift it, based on the OLDEST row)."""
    assignee = str(_kanban_cfg().get("orchestrator_profile") or "orch").strip() or "orch"
    return {"assignee": assignee, "model": target["model"], "provider": target["provider"]}


def _worker_assignee(task: Any) -> str:
    assignee = (pf.task_field(task, "assignee") or "").strip()
    if assignee and assignee not in PLANNER_PROFILES and assignee not in NEVER_REPLAN:
        return assignee
    cfg = _kanban_cfg()
    return str(cfg.get("default_assignee") or "web-dev").strip() or "web-dev"


# --- checkout state ----------------------------------------------------------

def _git(repo: str, *args: str, timeout: int = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                           timeout=timeout, check=False)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as exc:  # git missing, repo vanished, timeout
        return 1, str(exc)


def _snapshot_checkout(repo: str, task_id: str, ctx_md: Optional[str] = None) -> str:
    """Describe the checkout a failed worker left (HEAD, status, diffstat) and, when it is
    dirty, SAVE the uncommitted diff (plus untracked names) to a patch file beside the plan
    context (or <repo>/.replan/) - the checkout itself is NOT stashed, reset or touched, so
    whatever the next worker finds is exactly what the failed one left. Returns the text for
    the replan body."""
    if not repo or not os.path.isdir(repo):
        return "(no repo path)"
    rc, head = _git(repo, "log", "--oneline", "-1")
    if rc != 0:
        return f"(not a git checkout: {head.strip()[:120]})"
    status = _git(repo, "status", "--short")[1]
    diffstat = _git(repo, "diff", "--stat")[1]
    lines = [f"HEAD: {head.strip()[:120]}"]
    if not status.strip():
        lines.append("status: clean")
        return "\n".join(lines)
    lines.append(f"status:\n{status.strip()[:500]}")
    if diffstat.strip():
        lines.append(f"diff stat:\n{diffstat.strip()[-500:]}")
    diff = _git(repo, "diff", "--no-color")[1]
    untracked = [ln[3:].strip() for ln in status.splitlines() if ln.startswith("?? ")]
    patch_dir = os.path.dirname(ctx_md) if ctx_md else os.path.join(repo, ".replan")
    patch_path = os.path.join(patch_dir, f"failed-{task_id}.patch")
    try:
        os.makedirs(patch_dir, exist_ok=True)
        with open(patch_path, "w", encoding="utf-8") as f:
            f.write(diff or "")
            if untracked:
                f.write("\n# untracked files left in the checkout:\n")
                f.write("".join(f"#   {name}\n" for name in untracked))
        lines.append(
            f"PARTIAL WORK SAVED (checkout left as-is, nothing stashed or reset): {patch_path}"
            f" ({len(diff or '')} diff bytes, {len(untracked)} untracked listed)")
    except OSError as exc:
        lines.append(f"PARTIAL WORK LEFT IN THE CHECKOUT and could not be saved to a patch: {exc}")
    return "\n".join(lines)


# --- carry-over note from the failing worker sessions -------------------------

def _carry_over(task_id: str, board: Optional[str]) -> str:
    """Tail of the task's worker log (hermes_cli.kanban_worker_log): the last thing the
    failing worker printed - its exit trailer, error lines, last output. Hermes' own
    per-task log, so no coupling to a profile's state.db schema."""
    try:
        text = kb.read_worker_log(task_id, tail_bytes=4000, board=board)
    except Exception:
        text = None
    if not text or not text.strip():
        return "(no worker log for the failing attempt)"
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith("Session: ")]
    tail = "\n".join(lines[-30:])[-1800:]
    return tail or "(worker log has no text in the tail)"


# --- replan card body --------------------------------------------------------

def _build_body(conn, task: Any, *, err: dict, note: str, checkout: str, kids: list, ctx_md: Optional[str],
                worker: str, round_n: int, max_depth: int, runtime: int, repo: str) -> str:
    """The REPLAN card body. A timeout failure gets the SPLIT-ONLY wording (option B is not
    offered at all); any other failure gets SPLIT default + REALIGN option."""
    oid = pf.task_field(task, "id")
    title = (pf.task_field(task, "title") or "")[:80]
    brief = ""
    if ctx_md:
        plan_dir = os.path.dirname(ctx_md)
        for cand in (os.path.join(os.path.dirname(plan_dir), "planner-body.txt"),
                     os.path.join(plan_dir, "planner-body.txt")):
            if os.path.exists(cand):
                brief = f"PLANNER BRIEF (the rules the original plan was written with): {cand}\n"
                break
    ctx = ctx_md or "(no 00-context.md path in the failed card's body - use the board plan dir)"
    kid_txt = "\n".join(f"- {k[0]} {(k[1] or '')[:70]}" for k in kids) or "(none)"
    parents = kb.parent_ids(conn, oid)
    parents_txt = ", ".join(parents) or "(none - the failed card had no parents)"
    split_only = (err.get("outcome") or "") == "timed_out"
    header = (
        "REPLAN generation %(rn)d of at most %(maxd)d for %(oid)s (\"%(otitle)s\").\n"
        "Its worker failed and the card is blocked - it is not done.\n\n"
        "WHAT HAPPENED: %(outcome)s after %(el)s (limit %(lim)ss). Error: %(err)s. consecutive_failures=%(fails)s.\n\n"
        "YOUR JOB: you are the PLANNER for this board, NOT a worker. You do NOT edit files and do NOT\n"
        "commit: your only output is new step cards for the worker profile %(worker)s, which executes\n"
        "them. Same repo, same lean card budget: card body <= 1200 chars.\n"
        "%(brief)s"
        "READ %(ctx)s FIRST (if it exists) and the original body below. This replan MUST CHANGE what\n"
        "was planned - do NOT file the same card with the same body again.\n"
    )
    if split_only:
        choice = (
            " (A) SPLIT IS REQUIRED: the last run TIMED OUT at its limit, so the step did not fit ONE\n"
            "     worker run. Create 2-3 smaller step cards with kanban_create: assignee %(worker)s,\n"
            "     workspace dir:%(repo)s, max_runtime %(rt)ss, chained among themselves with parents\n"
            "     (step 2's parent = step 1's id, ...). Each new card must do LESS than the original:\n"
            "     one region / one file / one contract, explicit verify command, assertion seeds kept.\n"
            "     REALIGN is NOT allowed here: completing this card with fewer than 2 new cards is\n"
            "     REJECTED and a fresh SPLIT-only replan is filed instead.\n"
            "     Step 1 takes the failed card's OWN parents: %(parents)s. Do NOT make %(oid)s a parent of\n"
            "     any new card (it is blocked and the system archives it).\n\n"
        )
    else:
        choice = (
            "Choose ONE:\n"
            " (A) SPLIT (the DEFAULT - most failed steps are simply too big for ONE worker run): create 2-3\n"
            "     smaller step cards with kanban_create: assignee %(worker)s, workspace dir:%(repo)s,\n"
            "     max_runtime %(rt)ss, chained among themselves with parents (step 2's parent = step 1's id,\n"
            "     ...). Each new card must do LESS than the original: one region / one file / one contract,\n"
            "     explicit verify command, assertion seeds kept.\n"
            "     Step 1 takes the failed card's OWN parents: %(parents)s. Do NOT make %(oid)s a parent of\n"
            "     any new card (it is blocked and the system archives it).\n"
            " (B) REALIGN (one new card only, when the failed card was the right size): the failure was ONE\n"
            "     small missing fact or interface detail (see the carry-over) - create ONE new card with\n"
            "     the body supplying that exact detail and the original verify command.\n\n"
        )
    footer = (
        "DO NOT link anything to the old card and DO NOT archive it: after you complete, the system\n"
        "re-links the dependents listed below to your LAST new card and archives %(oid)s. You only\n"
        "create the new cards and complete. Complete this card with\n"
        "  kanban_complete(summary=..., created_cards=[<new card ids in order>],\n"
        "                  metadata={\"new_cards\": [<new card ids in order>]})\n"
        "(the LAST id is the final step). If you see no way to make progress, do not create hopeless\n"
        "cards: kanban_block(kind='needs_input').\n\n"
        "The worker continues in the SAME checkout on the SAME branch: the earlier cards' commits are\n"
        "already in it; do NOT ask for a reset or a new branch.\n\n"
        "CARRY-OVER FROM THE LAST ATTEMPT (keep what worked; do not make the next worker re-derive this):\n%(note)s\n\n"
        "CHECKOUT AT FAILURE TIME:\n%(checkout)s\n\n"
        "DEPENDENTS WAITING ON %(oid)s (the system re-links these to your LAST new card):\n%(kids)s\n\n"
        "ORIGINAL CARD BODY (verbatim):\n%(obody)s\n"
    )
    template = header + choice + footer
    return template % dict(rn=round_n, maxd=max_depth, oid=oid, otitle=title,
                           outcome=err.get("outcome") or "failed", el=err.get("elapsed") or "?",
                           lim=err.get("limit") or pf.task_field(task, "max_runtime_seconds") or "?",
                           err=err.get("error") or "unknown", fails=err.get("failures") or "?",
                           worker=worker, brief=brief, ctx=ctx, repo=repo or "(same as original)",
                           rt=runtime, parents=parents_txt, note=note, checkout=checkout, kids=kid_txt,
                           obody=pf.task_field(task, "body") or "")


def _failure_detail(conn, task: Any) -> dict:
    """The failure numbers for the replan body, from the latest attempt with the gave_up
    event as fallback."""
    tid = pf.task_field(task, "id")
    run = conn.execute(
        "SELECT outcome, error, metadata FROM task_runs "
        "WHERE task_id = ? ORDER BY id DESC LIMIT 1", (tid,)
    ).fetchone()
    meta: dict = {}
    if run is not None:
        try:
            meta = json.loads(pf.task_field(run, "metadata") or "{}") or {}
        except (TypeError, ValueError):
            meta = {}
    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'gave_up' "
        "ORDER BY id DESC LIMIT 1", (tid,)
    ).fetchone()
    evp: dict = {}
    if ev is not None:
        try:
            evp = json.loads(pf.task_field(ev, "payload") or "{}") or {}
        except (TypeError, ValueError):
            evp = {}
    return {
        "outcome": pf.task_field(run, "outcome") or evp.get("trigger_outcome"),
        "error": pf.task_field(run, "error") or evp.get("error"),
        "elapsed": meta.get("elapsed_seconds"),
        "limit": meta.get("limit_seconds") or pf.task_field(task, "max_runtime_seconds"),
        "failures": pf.task_field(task, "consecutive_failures") or evp.get("failures"),
    }


def _ctx_path(task: Any) -> Optional[str]:
    m = _CTX_RE.search(pf.task_field(task, "body") or "")
    return m.group(0) if m else None


def _repo_dir(task: Any) -> str:
    return (pf.task_field(task, "workspace_path") or "").strip().removeprefix("dir:")


# --- filing pass -------------------------------------------------------------

def _mark_capped(conn, task_id: str, reason: str, **extra: Any) -> None:
    if _has_event(conn, task_id, "replan_capped"):
        return
    _append_event(conn, task_id, "replan_capped", {"reason": reason, **extra})


def _park_awaiting_replan(conn, task_id: str, replan_id: str) -> None:
    """Stop the retry loop on a card that has a REPLAN in flight. After a FIRST timeout the
    card is back in 'ready' (the breaker has not tripped) and the dispatcher would re-spawn
    the same too-big card; parking it 'blocked' with a ``blocked`` event makes the block
    sticky, so recompute_ready leaves it alone until the finisher archives it. A card the
    breaker already blocked is left exactly as it is."""
    with kb.write_txn(conn):
        cur = conn.execute(
            "UPDATE tasks SET status = 'blocked', claim_lock = NULL, claim_expires = NULL, "
            "worker_pid = NULL, worker_started_at = NULL, last_heartbeat_at = NULL "
            "WHERE id = ? AND status IN ('ready', 'review')", (task_id,))
        if cur.rowcount == 1:
            kb._append_event(conn, task_id, "blocked",
                             {"reason": "awaiting replan " + replan_id,
                              "replan": replan_id, "auto": True})


def _file_missing_replans(conn, settings: dict, *, board: Optional[str] = None) -> int:
    target = settings["target"]
    rows = conn.execute(
        "SELECT t.* FROM tasks t WHERE EXISTS ("
        " SELECT 1 FROM task_events e WHERE e.task_id = t.id AND e.kind IN ('gave_up', 'timed_out')"
        ") ORDER BY t.created_at ASC, t.id ASC"
    ).fetchall()
    route = _planner_route(target)
    filed = 0
    for t in rows:
        tid = pf.task_field(t, "id")
        title = (pf.task_field(t, "title") or "").strip()
        assignee = (pf.task_field(t, "assignee") or "").strip()
        status = pf.task_field(t, "status") or ""
        if status not in ("blocked", "ready"):
            continue  # archived/done: settled; running: someone is on it
        if assignee in NEVER_REPLAN:
            continue
        if assignee in PLANNER_PROFILES and not _is_replan_card(t):
            continue  # a failed PLAN card is an operator call
        if _has_replan(conn, tid):
            continue
        last_run = conn.execute(
            "SELECT outcome FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1", (tid,)
        ).fetchone()
        last_outcome = (pf.task_field(last_run, "outcome") or "") if last_run is not None else ""
        if last_outcome != "timed_out" and not _has_event(conn, tid, "gave_up"):
            continue  # a timeout that was later followed by a clean finish, etc.
        if not pf.local_mode_route_for_task(t):
            continue  # cloud-routed card (e.g. a DeepSeek solo card): not this loop's business
        depth = lineage_depth(conn, t)
        if depth >= settings["max_depth"]:
            _mark_capped(conn, tid, "lineage_depth", depth=depth, max_depth=settings["max_depth"])
            continue
        recent = _replan_count(conn, settings["window"])
        if recent >= settings["max_replans"]:
            _mark_capped(conn, tid, "board_cap", count=recent, max_replans=settings["max_replans"],
                         window_hours=settings["window"] // 3600)
            continue
        err = _failure_detail(conn, t)
        repo = _repo_dir(t)
        worker = _worker_assignee(t)
        ctx_md = _ctx_path(t)
        kids = [(r["child_id"], r["title"] or "") for r in conn.execute(
            "SELECT l.child_id, t2.title FROM task_links l LEFT JOIN tasks t2 ON t2.id = l.child_id "
            "WHERE l.parent_id = ? ORDER BY l.child_id", (tid,))]
        round_n = depth + 1
        new_title = f"REPLAN d{round_n} {tid}: {title[:70]}"
        checkout = _snapshot_checkout(repo, tid, ctx_md)
        note = _carry_over(tid, board)
        body = _build_body(conn, t, err=err, note=note, checkout=checkout, kids=kids, ctx_md=ctx_md,
                           worker=worker, round_n=round_n, max_depth=settings["max_depth"],
                           runtime=settings["runtime"], repo=repo)
        kind = pf.task_field(t, "workspace_kind") or None
        new_id = kb.create_task(
            conn, title=new_title, body=body, assignee=route["assignee"], created_by="replan",
            workspace_kind=kind, workspace_path=pf.task_field(t, "workspace_path"),
            branch_name=pf.task_field(t, "branch_name") if kind == "worktree" else None,
            tenant=pf.task_field(t, "tenant"), parents=kb.parent_ids(conn, tid),
            max_runtime_seconds=settings["runtime"],
            model_override=route["model"], provider_override=route["provider"],
            idempotency_key=f"replan:{tid}:{_replan_attempt(conn, tid)}", board=board,
        )
        _append_event(conn, new_id, "replan_request", {
            "original": tid, "round": round_n, "outcome": err.get("outcome"),
            "split_only": (err.get("outcome") or "") == "timed_out",
        })
        _append_event(conn, tid, "replan_filed", {
            "replan": new_id, "round": round_n, "worker": worker,
            "planner": route["assignee"], "model": route["model"],
        })
        _park_awaiting_replan(conn, tid, new_id)
        logger.info("kanban replan%s: filed %s for %s (%r)", f" [{board}]" if board else "",
                    new_id, tid, new_title)
        filed += 1
    return filed


# --- finishing pass ----------------------------------------------------------

def _new_cards(conn, replan_id: str) -> list[str]:
    """New step card ids the planner reported on its completing run: metadata.new_cards,
    falling back to the completed event's verified_cards."""
    raw = None
    run = conn.execute(
        "SELECT metadata FROM task_runs WHERE task_id = ? AND outcome = 'completed' "
        "ORDER BY id DESC LIMIT 1", (replan_id,)
    ).fetchone()
    if run is not None:
        try:
            raw = (json.loads(pf.task_field(run, "metadata") or "{}") or {}).get("new_cards")
        except (TypeError, ValueError):
            raw = None
    if not raw:
        ev = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'completed' "
            "ORDER BY id DESC LIMIT 1", (replan_id,)
        ).fetchone()
        if ev is not None:
            try:
                raw = (json.loads(pf.task_field(ev, "payload") or "{}") or {}).get("verified_cards")
            except (TypeError, ValueError):
                raw = None
    if isinstance(raw, (str, bytes)):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        cid = str(item).strip()
        if not cid or cid in out:
            continue
        row = conn.execute("SELECT status FROM tasks WHERE id = ?", (cid,)).fetchone()
        if row is not None and pf.task_field(row, "status") != "archived":
            out.append(cid)
    return out


def _finish_done_replans(conn, settings: dict, *, board: Optional[str] = None) -> int:
    rows = conn.execute(
        "SELECT * FROM tasks WHERE title LIKE 'REPLAN d%' AND status = 'done' AND NOT EXISTS ("
        " SELECT 1 FROM task_events e WHERE e.task_id = tasks.id"
        " AND e.kind IN ('replan_applied', 'replan_under_split')"
        ") ORDER BY completed_at ASC, id ASC"
    ).fetchall()
    applied = 0
    for r in rows:
        rid = pf.task_field(r, "id")
        m = REPLAN_TITLE.match((pf.task_field(r, "title") or "").strip())
        if not m:
            continue
        orig = m.group(2)
        cards = _new_cards(conn, rid)
        if not cards:
            if not _has_event(conn, rid, "replan_no_cards"):
                _append_event(conn, rid, "replan_no_cards", {
                    "reason": "completed without metadata.new_cards - failed card left for an operator"})
            continue
        split_only = False
        req = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'replan_request' "
            "ORDER BY id DESC LIMIT 1", (rid,)
        ).fetchone()
        if req is not None:
            try:
                split_only = bool((json.loads(pf.task_field(req, "payload") or "{}") or {}).get("split_only"))
            except (TypeError, ValueError):
                split_only = False
        if split_only and len(cards) < 2:
            # the planner REALIGNed a step that TIMED OUT: not applied. Archive the stray
            # new card(s), mark the REPLAN card rejected; the filing pass re-files the
            # original with a fresh SPLIT-only replan in the same tick.
            for nc in cards:
                try:
                    kb.archive_task(conn, nc)
                except Exception:
                    logger.debug("kanban replan: could not archive stray card %s", nc, exc_info=True)
            _append_event(conn, rid, "replan_under_split", {
                "original": orig, "new_cards": cards,
                "reason": "single-card result for a timed-out step - split-only replan required",
            })
            logger.warning("kanban replan%s: REPLAN %s under-split a timeout (1 card %s) - re-filing",
                           f" [{board}]" if board else "", rid, cards)
            continue
        last = cards[-1]
        orig_row = conn.execute("SELECT * FROM tasks WHERE id = ?", (orig,)).fetchone()
        orig_parents = kb.parent_ids(conn, orig) if orig_row is not None else []
        orig_depth = lineage_depth(conn, orig_row) if orig_row is not None else 0
        root = _lineage_root(conn, orig_row) if orig_row is not None else orig
        notes: list[str] = []
        # New cards parented to the failed card (it is about to be archived): move the edge
        # up to the failed card's own parents so the chain does not lose its gate. Link the
        # replacement parent BEFORE unlinking the old one; a failed link leaves the edge alone.
        blocked = False
        for nc in cards:
            if orig_row is None or not _link_exists(conn, orig, nc):
                continue
            for p in orig_parents:
                if p != nc and p != orig and not _link_exists(conn, p, nc):
                    try:
                        kb.link_tasks(conn, p, nc)
                    except ValueError as exc:
                        notes.append(f"reparent {p} -> {nc}: {exc}")
                        blocked = True
            if not blocked:
                kb.unlink_tasks(conn, orig, nc)
        # Every other dependent of the failed card now waits on the LAST new card.
        relinked: list[str] = []
        for r2 in conn.execute("SELECT child_id FROM task_links WHERE parent_id = ?", (orig,)).fetchall():
            dep = pf.task_field(r2, "child_id")
            if dep in cards or dep == orig:
                continue
            if not _link_exists(conn, last, dep):
                try:
                    kb.link_tasks(conn, parent_id=last, child_id=dep)
                except ValueError as exc:
                    notes.append(f"relink {last} -> {dep}: {exc}")
                    blocked = True
                    continue
            kb.unlink_tasks(conn, orig, dep)
            relinked.append(dep)
        archived = False
        if orig_row is not None and pf.task_field(orig_row, "status") != "archived" and not blocked:
            archived = bool(kb.archive_task(conn, orig))
        elif blocked:
            notes.append("failed card left NOT archived because a link move failed")
        _append_event(conn, rid, "replan_applied", {
            "original": orig, "new_cards": cards, "relinked": relinked,
            "archived": archived, "notes": notes,
        })
        for nc in cards:
            _append_event(conn, nc, "replan_lineage", {
                "root": root, "depth": orig_depth + 1, "from": rid,
            })
        try:
            kb.recompute_ready(conn)
        except Exception:
            logger.debug("kanban replan: recompute_ready failed", exc_info=True)
        logger.info("kanban replan%s: applied %s -> new_cards=%s last=%s archived=%s relinked=%d",
                    f" [{board}]" if board else "", rid, cards, last, archived, len(relinked))
        applied += 1
    return applied


# --- entry point -------------------------------------------------------------

def replan_tick(conn, *, board: Optional[str] = None) -> dict:
    """One replan pass (finish done REPLAN cards, then file missing ones). No-op unless
    kanban.local_mode is on. Never raises: a replan failure must not break the dispatcher tick."""
    stats = {"filed": 0, "applied": 0}
    settings = replan_settings()
    if not settings:
        return stats
    try:
        stats["applied"] = _finish_done_replans(conn, settings, board=board)
    except Exception:
        logger.exception("kanban replan: finishing pass failed (board=%s)", board)
    try:
        stats["filed"] = _file_missing_replans(conn, settings, board=board)
    except Exception:
        logger.exception("kanban replan: filing pass failed (board=%s)", board)
    return stats
