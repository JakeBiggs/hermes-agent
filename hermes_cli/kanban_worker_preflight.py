"""A claimed card's model, resolved once for the dispatcher's pre-spawn refusal and the owner's launch
policy, and the refusal itself. Imports no gateway runner: the dispatcher reads config only."""
import logging

logger = logging.getLogger(__name__)

# --- kanban.local_mode (local patch, 21 Dec 2026) ---------------------------
# While ``kanban.local_mode`` (DEFAULT profile config only; never a profile's own config.yaml) is
# true, cards assigned to the worker profiles below run on the local llama-server behind the CT 102
# ssh tunnel instead of the profile's DeepSeek route. The flag is read by fresh processes: the
# per-spawn worker client (which stamps the card's route on the task row, the live channel the
# running owner re-reads at admission), the dispatcher's cap resolver and the compression pin
# (both in code the long-lived gateway process picks up on its next restart). The dashboard plugin
# keeps the same model/base_url strings for its GET/PATCH /config route.
LOCAL_MODE_MODEL = "qwen4-35b-a3b-custom-qwen4-iq3xxs"
LOCAL_MODE_PROVIDER = "custom:LLAMACPP STRATA"
LOCAL_MODE_BASE_URL = "http://127.0.0.1:8082/v1"
LOCAL_MODE_REASONING_EFFORT = "high"
# reviewer added 22 Dec 2026: the reviewer profile runs on the local lane too when local mode is on
# (the reviewer grid matched the paid reviewer on every mutant at $0); review dispatch is stamped
# like any local worker and counts against the single-local-worker cap below.
# merger added 26 Dec 2026: the merger card was the last paid (deepseek) card in a local-mode run;
# on the local lane it is stamped like any worker and waits for the same single-local-worker slot.
LOCAL_MODE_PROFILES = frozenset({"web-dev", "coder", "game-dev", "reviewer", "merger"})
LOCAL_MODE_EVENT = "local_mode_route"


def local_mode_config_path():
    """The DEFAULT profile's config.yaml; local mode is deliberately not a per-profile setting."""
    from hermes_constants import get_default_hermes_root
    return get_default_hermes_root() / "config.yaml"


def kanban_config() -> dict:
    """The default profile's ``kanban`` section, or {} when it cannot be read."""
    try:
        from hermes_cli.config_backend import ConfigBackendUnavailable
        try:
            from hermes_cli.config_effective import load_user_config_effective
            cfg = load_user_config_effective(local_mode_config_path())
        except ConfigBackendUnavailable:
            return {}
    except Exception:
        return {}
    kanban = cfg.get("kanban") if isinstance(cfg, dict) else None
    return kanban if isinstance(kanban, dict) else {}


# Back-compat alias: the section reader was private until kanban_replan shared it.
_local_mode_kanban_cfg = kanban_config


def local_mode_enabled() -> bool:
    """True only when the default profile's ``kanban.local_mode`` is the boolean True; any read
    failure (including an unavailable config backend) answers False so dispatch keeps its old caps."""
    try:
        return kanban_config().get("local_mode") is True
    except Exception:
        return False


def local_mode_target() -> dict:
    """The route cards are stamped with: ``kanban.local_mode_model`` / ``_provider`` / ``_base_url``
    in the DEFAULT profile's config.yaml when set, else the LOCAL_MODE_* constants (Strata's Qwen4
    IQ3_XXS build on the 8082 tunnel). Switching lanes is a config edit, no code change."""
    kanban = kanban_config()

    def pick(key, default):
        value = kanban.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else default

    return {"model": pick("local_mode_model", LOCAL_MODE_MODEL),
            "provider": pick("local_mode_provider", LOCAL_MODE_PROVIDER),
            "base_url": pick("local_mode_base_url", LOCAL_MODE_BASE_URL)}


def is_local_mode_route(model, base_url) -> bool:
    """Whether a turn's main runtime is the local-mode endpoint (the compression pin keys on it)."""
    target = local_mode_target()
    base = str(base_url or "").strip().rstrip("/")
    return (str(model or "").strip() == target["model"]
            or base == target["base_url"].rstrip("/"))


def local_mode_overrides(assignee, model_override, reasoning_effort) -> dict | None:
    """The override bundle local mode pins on a card, or None when it does not apply.

    A card carrying its own model override keeps it. Only the worker profiles qualify. The local
    chat template rejects reasoning effort ``medium``, so the effort is ``high`` unless the card
    already pins another explicit level.
    """
    if (model_override or "").strip():
        return None
    if str(assignee or "").strip().lower() not in LOCAL_MODE_PROFILES:
        return None
    effort = str(reasoning_effort or "").strip().lower()
    if not effort or effort == "medium":
        effort = LOCAL_MODE_REASONING_EFFORT
    target = local_mode_target()
    return {"model": target["model"], "provider": target["provider"], "reasoning_effort": effort}


def task_field(task, name, default=None):
    """One column of a sqlite3.Row, dict, or Task dataclass."""
    try:
        return task[name]
    except (KeyError, IndexError, TypeError):
        return getattr(task, name, default)


def local_mode_task_route(task, target) -> bool:
    """Whether this card's worker runs on the local-mode target, given an already-read target.

    One predicate for the spawn routing, the single-local-worker cap and the replan hook,
    so they can never disagree: a card that pins the local model or provider is local; a card
    with any other override (a paid model, e.g. a DeepSeek baseline card) is not; a card with
    no override is local exactly when its assignee is a local worker profile.
    """
    model = str(task_field(task, "model_override") or "").strip()
    provider = str(task_field(task, "provider_override") or "").strip()
    if model or provider:
        return ((bool(model) and model == target["model"])
                or (bool(provider) and provider == target["provider"]))
    return str(task_field(task, "assignee") or "").strip().lower() in LOCAL_MODE_PROFILES


def local_mode_route_for_task(task) -> bool:
    """``local_mode_task_route`` behind the local_mode_enabled() gate (False outside local mode)."""
    if not local_mode_enabled():
        return False
    return local_mode_task_route(task, local_mode_target())


# --- kanban.workspace_mode (local patch, 27 Dec 2026) ------------------------
# How a repo board places its cards:
#   "shared"   - the proven local pipeline (the xc eval boards): every card of the board runs in
#                the board's OWN checkout (workspace_kind=dir on the board repo) and the plan is
#                one ordered chain of cards. No branches, no merge step, so orch files NO merger
#                card - the reviewer + replan loop are the whole gate. Cards see each other's
#                commits (one worker at a time under local_mode's single-local-worker cap).
#   "worktree" - the legacy isolated flow: every card gets its own worktree + branch and orch
#                files ONE merger card to merge the branches into the target branch.
# Read from the DEFAULT profile's kanban.workspace_mode; a board.json "workspace_mode" wins for
# that board. Absent everywhere means "worktree" (the behaviour before this switch existed).
WORKSPACE_MODES = ("shared", "worktree")


def workspace_mode_for(board=None) -> str:
    """``"shared"`` or ``"worktree"``: board.json workspace_mode, else kanban.workspace_mode."""
    mode = ""
    try:
        from hermes_cli import kanban_db_boards as _boards
        meta = _boards.read_board_metadata(board) or {}
        value = meta.get("workspace_mode")
        if isinstance(value, str):
            mode = value.strip().lower()
    except Exception:
        mode = ""
    if mode in WORKSPACE_MODES:
        return mode
    mode = ""
    try:
        value = kanban_config().get("workspace_mode")
        if isinstance(value, str):
            mode = value.strip().lower()
    except Exception:
        mode = ""
    return mode if mode in WORKSPACE_MODES else "worktree"


def task_model(task, config) -> tuple[str, bool]:
    """``(model, unresolved)`` the card runs: its ``--model`` (a card's ``--provider`` never comes
    without one); else the profile's own (``model.default``, the claimed welcome trial), the named
    endpoint's model, then the provider's catalog default. ``auto`` and a self-hosted (loopback, LAN)
    server stay ``''`` for the turn to resolve, as the gateway does, before any catalog default, and a
    fallback chain answers an empty primary: nothing here probes a credential or a server."""
    from gateway.session_route_identity import profile_route_identity
    from hermes_cli.anon_auth import trial_model
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.models import get_default_model_for_provider
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    if task.model_override:
        return task.model_override, False
    block = config.get('model')
    if isinstance(block, str) and block.strip():
        return block.strip(), False
    held = dict(block) if isinstance(block, dict) else {}
    model = held.get('default') or held.get('model')
    model = (model.strip() if isinstance(model, str) else '') or trial_model()
    if model:
        return model, False
    identity = profile_route_identity(dict(config, model=held))
    entry = (_get_named_custom_provider(str(held.get('provider') or ''), config=config, resolve_credentials=False)
             if identity.startswith('custom:') else None) or {}
    if not entry and identity not in ('auto', 'custom', 'openrouter'):
        identity = _turn_provider(held, identity)
    if str(entry.get('model') or '').strip():
        return str(entry['model']).strip(), False
    if identity == 'auto':
        return '', False
    base_url = _route_base_url(identity, held, entry)
    if base_url and _self_hosted(base_url):
        return '', False
    model = '' if entry else get_default_model_for_provider(identity)
    return model, not model and not get_fallback_chain(config)


def _turn_provider(held, identity) -> str:
    """The built-in provider the turn's own resolver (``auth.resolve_provider``) runs the held name as, where the
    catalog's aliases may differ: ``qwen`` is Alibaba there but Qwen OAuth for the turn, whose catalog is empty."""
    from hermes_cli.auth import AuthError, resolve_provider
    try:
        return resolve_provider(str(held.get('provider') or ''))
    except AuthError:
        return identity


# Overrides the runtime reads in a provider's own resolver rather than through its registry ``base_url_env_var``.
_RUNTIME_BASE_URL_ENV = {'openai-codex': 'HERMES_CODEX_BASE_URL', 'nous': 'NOUS_INFERENCE_BASE_URL',
                         'qwen-oauth': 'HERMES_QWEN_BASE_URL'}


def _route_base_url(identity, held, entry) -> str:
    from agent.secret_scope import get_secret_str
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

    # A named entry owns its own URL; the bare custom and OpenRouter runtime also honor scoped .env.
    base_url = str(entry.get('base_url') or held.get('base_url') or '').strip()
    if entry:
        return base_url
    if identity not in ('custom', 'openrouter'):
        return _builtin_base_url(identity, base_url, get_secret_str)
    if str(held.get('provider') or '').strip().lower() in LLAMACPP_ALIASES:
        return 'http://127.0.0.1'  # the managed llama.cpp server, whatever model.base_url says (_resolve_llamacpp_runtime)
    return (get_secret_str('CUSTOM_BASE_URL').strip() or base_url
            or get_secret_str('OPENROUTER_BASE_URL').strip())


def _builtin_base_url(identity, base_url, get_secret_str) -> str:
    """Where a built-in provider's turn may go. Its scoped ``*_BASE_URL``, ``model.base_url`` and registry default win
    in a different order on each runtime branch (pool row, alias, Anthropic, Foundry), so a self-hosted one of them
    decides; otherwise the first one set, which is public like the rest."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.runtime_provider_custom import _DIRECT_API_BASE_URLS
    pconfig = PROVIDER_REGISTRY.get(identity)
    env_var = (getattr(pconfig, 'base_url_env_var', '') or _RUNTIME_BASE_URL_ENV.get(identity)
               or ('OPENAI_BASE_URL' if identity in _DIRECT_API_BASE_URLS else ''))
    urls = [url for url in ((get_secret_str(env_var).strip() if env_var else ''), base_url,
                            str(getattr(pconfig, 'inference_base_url', '') or '')) if url]
    return next((url for url in urls if _self_hosted(url)), urls[0] if urls else '')


def _self_hosted(base_url) -> bool:
    """A loopback, private-network or tailnet (``*.ts.net``) server, or a private-use name: ``*.home.arpa`` plus every
    name model validation already treats as a user's own endpoint (``*.localhost``, ``*.local``, ``*.lan``,
    ``*.internal``, ``*.home``, ``*.localdomain``, single-label). Such a server may pick its own model."""
    import ipaddress

    from agent.model_metadata import is_local_endpoint  # loads the provider registry: only a model-less URL pays
    from hermes_cli.models_validate import _non_public_host
    from utils import base_url_hostname
    host = base_url_hostname(base_url)
    try:
        ipaddress.ip_address(host)
    except ValueError:  # a name: model validation's private-use rules, plus the tailnet and home.arpa suffixes
        return _non_public_host(host) or host.endswith(('.ts.net', '.home.arpa')) or is_local_endpoint(base_url)
    return is_local_endpoint(base_url)  # an IP literal by its scope: a global IPv6 has no dot but is public


class ProfileConfigUnavailable(RuntimeError):
    """The assignee's config backend could not serve it: an infrastructure spawn failure, never "no model"."""


def refuse_unresolved_model(task, workspace: str, board: str | None) -> None:
    """Raise (the caller records ``spawn_failed``) when the owner would refuse the card for a missing
    model, with the reason in the task's worker log. Reads the assignee's effective config only (no
    launch policy, credential or provider probe). A config backend outage (``ConfigBackendUnavailable``,
    a ``SystemExit`` the dispatcher would not catch) raises ``ProfileConfigUnavailable`` instead."""
    from pathlib import Path
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.kanban_worker_log import open_task_worker_log
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

    profile = normalize_profile_name(task.assignee)
    try:
        home = resolve_profile_env(profile)
    except FileNotFoundError:
        return  # no profile dir: the worker client resolves it (and refuses) itself
    try:
        with dispatch._worker_profile_scope(home):  # the spawn binds it too: an outage defers even a pinned card
            if task.model_override:  # a pinned card runs its own model: no config read
                return
            _, unresolved = task_model(task, load_user_config_effective(Path(home) / 'config.yaml', fail_closed=True))
    except ConfigBackendUnavailable as exc:
        raise ProfileConfigUnavailable(f"config backend unavailable for profile {profile}: {exc}") from exc
    except Exception:  # health: allow BLE001 -- unreadable config included: the owner decides; logged
        logger.debug("kanban model preflight for %s skipped", task.id, exc_info=True)
        return
    if not unresolved:
        return
    # A refusal spends the retry budget; once it blocks the card, set-model alone does not re-run it.
    unblock = f"hermes kanban{f' --board {board}' if board else ''} unblock {task.id}"  # from any current board
    message = f"{missing_model_detail(profile, home)}; then `{unblock}` if it was blocked"
    with open_task_worker_log(task, board) as log:
        log.write(f"Kanban worker refused: {message}\n".encode())
    raise RuntimeError(message)


def missing_model_detail(profile, home):
    """The refusal text: the card's own remedy first (the owner clips ``detail`` at 160 characters),
    then the profile's, with the assignee's root spelled out rather than in one shell's syntax."""
    from hermes_cli.profiles import profile_root_for_env_home
    from pathlib import Path
    root = profile_root_for_env_home(str(home), Path(home))
    return (f"No model configured for profile {profile}; pin one on this card with `hermes kanban set-model`, "
            f"or run `hermes -p {profile} model` with HERMES_HOME={root}")
