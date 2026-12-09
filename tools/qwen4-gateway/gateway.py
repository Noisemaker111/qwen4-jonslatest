"""Local Qwen4 gateway: one endpoint for every checkpoint of the Qwen4-on-this-PC work.

OpenCode finds the checkpoints through the Ollama discovery API (/api/tags, /api/show) and chats through the
OpenAI API (/v1/chat/completions). A request names a checkpoint; the gateway starts that checkpoint's engine (latest:
PolyStrata's serve/server.py around strata-poly; binary, model, config and env from checkpoints.json), stops the one
before it (one fits in VRAM), and streams the answer through. Checkpoints whose binary or model file is missing are not
listed, so a new build shows up as soon as it is installed. Latest stays loaded (IDLE_S=0) until an explicit unload.
The gateway is the RTX 3070's `resident` tenant: when another program takes the card it yields (unloads, keeps who and
since when), answers chats at once with that, shows it in /admin/status, and loads the model again when the holder
leaves. Who holds the card comes from the compute pool's broker (POST /internal/compute/yield and /resume, registered
at start on COMPUTE_BROKER) or, while the broker is not live, from engine_guard's local fallback and the holder's exit.

usage: python gateway.py   (dashboard at http://127.0.0.1:11435/dashboard)"""
import hashlib
import http.client
import http.server
import json
import os
import queue
import re
import select
import socket
import socketserver
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid

ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
# a bench that compares engine builds runs its own gateway on its own checkpoints file and ports
CONFIG  = os.environ.get('QWEN4_GATEWAY_CHECKPOINTS') or os.path.join(os.path.dirname(__file__), 'checkpoints.json')
CTX     = 262144  # default combined prompt and output capacity
PORT    = int(os.environ.get('QWEN4_GATEWAY_PORT', '11435'))
CHILD   = int(os.environ.get('QWEN4_GATEWAY_CHILD_PORT', '8099'))
IDLE_S  = int(os.environ.get('QWEN4_GATEWAY_IDLE_S', '0'))  # 0 = keep latest loaded until an explicit unload
CHAT_UNLOAD_GRACE_S = float(os.environ.get('QWEN4_CHAT_UNLOAD_GRACE_S', '60'))
LOGDIR  = os.path.join(ROOT, 'bench', 'logs')
LEGACY_DASHBOARD_PORT = int(os.environ.get('QWEN4_DASHBOARD_REDIRECT_PORT', '11436'))
MAX_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap for HTTP POST bodies
# the compute pool's RTX 3070 broker (tenant contract: Compute Lead 2026-12-09); '' = no broker, local fallback only
COMPUTE_BROKER = os.environ.get('QWEN4_COMPUTE_BROKER', 'http://127.0.0.1:3778').rstrip('/')
RESIDENT_VRAM_GB = 6.5  # strata-poly's dedicated VRAM once loaded (6,520 MiB, Track I zero-spill proof)
YIELD_GRACE_MS = 15000
# a card another program held must read free this long before the model reloads: an agent's ARK test relaunched
# ArkAscended.exe with 3 s gaps (2026-12-09 1:59 AM) and an instant reload took the card back between launches
QUIET_S = 15.0
# readers putting the chunks of the model file that left Windows' file cache back during a load (file_warm.py)
WARM_THREADS = 12
COMEBACK_LOOK_S = 2.0  # how often a parked gateway looks at the card (GPU load, heat and RAM have no event)  # a non-urgent yield lets in-flight answers finish this long before unloading

CHECKPOINT_ALLOWED_KEYS = frozenset({
    'id', 'name', 'binary', 'model', 'quant', 'args', 'env', 'context', 'backend', 'config', 'latest', 'engine_commit', 'tests_settings', 'aliases',
})
CHECKPOINT_REQUIRED_KEYS = frozenset({'id', 'name', 'binary', 'model'})
CHECKPOINT_BACKENDS = frozenset({None, 'llama.cpp', 'polystrata'})

POLYSTRATA_ALLOWED_KEYS = frozenset({
    'exe', 'cwd', 'model_name', 'arch', 'backend', 'drafting',
    'basinkv', 'basinkv_resident', 'basinkv_cap', 'basinkv_index', 'basinkv_kv_quant',
    'warm_start', 'answer_room', 'preserve_thinking', 'reasoning_effort',
    'reasoning_budget_tokens', 'reasoning_loop_recovery', 'sampling',
    'tokenizer', 'log', 'args',
})
POLYSTRATA_REQUIRED_KEYS = frozenset({'exe', 'args'})
POLYSTRATA_BOOL_KEYS = frozenset({'basinkv', 'warm_start', 'answer_room', 'preserve_thinking'})
POLYSTRATA_INT_KEYS = frozenset({'basinkv_resident', 'basinkv_cap', 'reasoning_budget_tokens'})
POLYSTRATA_STR_KEYS = frozenset({
    'exe', 'cwd', 'model_name', 'arch', 'backend', 'drafting',
    'basinkv_index', 'basinkv_kv_quant', 'reasoning_effort', 'tokenizer', 'log',
})

_KEY_HINTS = {
    'engine_args': "did you mean 'args'?",
    'flags': "did you mean 'args'?",
    'arguments': "did you mean 'args'?",
    'ctx': "did you mean 'context'?",
    'config_path': "did you mean 'config'?",
}


class ConfigError(ValueError):
    """Raised when checkpoints.json or a PolyStrata JSON config fails schema validation."""


def _format_unknown_keys(unknown):
    parts = []
    for key in sorted(unknown):
        hint = _KEY_HINTS.get(key)
        parts.append(f'{key!r} ({hint})' if hint else repr(key))
    return ', '.join(parts)


def validate_polystrata_config(cfg, source='<polystrata config>'):
    if not isinstance(cfg, dict):
        raise ConfigError(f'{source}: expected a JSON object, got {type(cfg).__name__}')
    unknown = set(cfg) - POLYSTRATA_ALLOWED_KEYS
    if unknown:
        raise ConfigError(f'{source}: unknown key(s): {_format_unknown_keys(unknown)}')
    missing = POLYSTRATA_REQUIRED_KEYS - set(cfg)
    if missing:
        raise ConfigError(f'{source}: missing required key(s): {", ".join(sorted(missing))}')
    if not isinstance(cfg['exe'], str) or not cfg['exe'].strip():
        raise ConfigError(f"{source}: 'exe' must be a non-empty string")
    if not isinstance(cfg['args'], list) or not all(isinstance(a, str) for a in cfg['args']):
        raise ConfigError(f"{source}: 'args' must be a list of strings")
    for key in POLYSTRATA_BOOL_KEYS:
        if key in cfg and not isinstance(cfg[key], bool):
            raise ConfigError(f'{source}: {key!r} must be a boolean')
    for key in POLYSTRATA_INT_KEYS:
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < 0):
            raise ConfigError(f'{source}: {key!r} must be a non-negative integer')
    for key in POLYSTRATA_STR_KEYS:
        if key in cfg and not isinstance(cfg[key], str):
            raise ConfigError(f'{source}: {key!r} must be a string')
    if 'reasoning_loop_recovery' in cfg:
        rlr = cfg['reasoning_loop_recovery']
        if not (isinstance(rlr, bool) or rlr in ('stop', 'recover')):
            raise ConfigError(f"{source}: 'reasoning_loop_recovery' must be a boolean, 'stop', or 'recover'")
    if 'sampling' in cfg and not isinstance(cfg['sampling'], dict):
        raise ConfigError(f"{source}: 'sampling' must be a JSON object")
    return cfg


def validate_checkpoint_config(cfg, root=ROOT, check_polystrata_configs=True):
    if not isinstance(cfg, dict):
        raise ConfigError(f'checkpoints config must be a JSON object, got {type(cfg).__name__}')
    items = cfg.get('checkpoints')
    if not isinstance(items, list):
        raise ConfigError("checkpoints config must contain a 'checkpoints' list")
    seen_ids = set()
    seen_aliases = set()
    for idx, entry in enumerate(items):
        label = f'checkpoints[{idx}]'
        if not isinstance(entry, dict):
            raise ConfigError(f'{label}: expected a JSON object, got {type(entry).__name__}')
        unknown = set(entry) - CHECKPOINT_ALLOWED_KEYS
        if unknown:
            cid = entry.get('id', label)
            raise ConfigError(f'{cid}: unknown key(s): {_format_unknown_keys(unknown)}')
        missing = CHECKPOINT_REQUIRED_KEYS - set(entry)
        if missing:
            cid = entry.get('id', label)
            raise ConfigError(f'{cid}: missing required key(s): {", ".join(sorted(missing))}')
        cid = entry['id']
        if not isinstance(cid, str) or not cid.strip():
            raise ConfigError(f"{label}: 'id' must be a non-empty string")
        if cid in seen_ids:
            raise ConfigError(f'duplicate checkpoint id {cid!r}')
        seen_ids.add(cid)
        for key in ('name', 'binary', 'model'):
            if not isinstance(entry[key], str) or not entry[key].strip():
                raise ConfigError(f'{cid}: {key!r} must be a non-empty string')
        if 'quant' in entry and not isinstance(entry['quant'], str):
            raise ConfigError(f"{cid}: 'quant' must be a string")
        if 'args' in entry and (not isinstance(entry['args'], list) or not all(isinstance(a, str) for a in entry['args'])):
            raise ConfigError(f"{cid}: 'args' must be a list of strings")
        if 'env' in entry:
            env = entry['env']
            if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
                raise ConfigError(f"{cid}: 'env' must be an object mapping strings to strings")
        if 'context' in entry and (type(entry['context']) is not int or entry['context'] <= 0):
            raise ConfigError(f"{cid}: 'context' must be a positive integer")
        if 'latest' in entry and not isinstance(entry['latest'], bool):
            raise ConfigError(f"{cid}: 'latest' must be a boolean")
        if 'aliases' in entry:
            aliases = entry['aliases']
            if not isinstance(aliases, list) or not all(isinstance(a, str) and a.strip() for a in aliases):
                raise ConfigError(f"{cid}: 'aliases' must be a list of non-empty strings")
            for alias in aliases:
                if alias == 'qwen4-jonslatest' or alias in seen_aliases:
                    raise ConfigError(f"{cid}: duplicate or reserved alias {alias!r}")
                seen_aliases.add(alias)
        if 'engine_commit' in entry and not (isinstance(entry['engine_commit'], str) and re.fullmatch(r'[0-9a-f]{7,40}', entry['engine_commit'])):
            raise ConfigError(f"{cid}: 'engine_commit' must be a PolyStrata commit hash")
        backend = entry.get('backend')
        if backend not in CHECKPOINT_BACKENDS:
            raise ConfigError(f"{cid}: unsupported backend {backend!r} (expected 'llama.cpp' or 'polystrata')")
        if backend == 'polystrata':
            cfg_rel = entry.get('config')
            if not isinstance(cfg_rel, str) or not cfg_rel.strip():
                raise ConfigError(f"{cid}: polystrata backend requires a non-empty 'config' path")
            if check_polystrata_configs and root:
                cfg_abs = os.path.join(root, cfg_rel)
                if os.path.isfile(cfg_abs):
                    try:
                        with open(cfg_abs, encoding='utf-8') as f:
                            poly_cfg = json.load(f)
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ConfigError(f'{cid}: failed to read {cfg_rel}: {exc}') from exc
                    validate_polystrata_config(poly_cfg, source=cfg_rel)
    collisions = seen_aliases & seen_ids
    if collisions:
        raise ConfigError(f"alias(es) collide with checkpoint id(s): {', '.join(sorted(collisions))}")
    return cfg


def load_and_validate_config(config_path=CONFIG, root=ROOT, check_polystrata_configs=True):
    try:
        with open(config_path, encoding='utf-8') as f:
            cfg = json.load(f)
    except FileNotFoundError as exc:
        raise ConfigError(f'checkpoint config not found: {config_path}') from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f'failed to parse {config_path}: {exc}') from exc
    return validate_checkpoint_config(cfg, root=root, check_polystrata_configs=check_polystrata_configs)

sys.path.insert(0, ROOT)
from bench.ctx256k import context_probe
import psutil
from engine_guard import CardTaken, GuardError, Watchdog, check, gpu_stats, own_tree, stop_server
import file_warm
import slow_read
from control import ChatTiming, Workbench
from tools import telemetry as telemetry_client
from tools.dashboard import dashboard as dash_mod
from tools.dashboard.dashboard import DashboardHandler, start_collectors

def kill_on_close_job():
    """a Windows job that ends the engine process when the gateway process ends, however it ends"""
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)

    class LIMITS(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64), ('LimitFlags', wintypes.DWORD),
                    ('MinimumWorkingSetSize', ctypes.c_size_t), ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ('r', 'w', 'o', 'rb', 'wb', 'ob')]

    class EXT(ctypes.Structure):
        _fields_ = [('Basic', LIMITS), ('Io', IO), ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

    info = EXT()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
    return k32, job

JOB = kill_on_close_job()

def add_to_job(proc):
    if JOB:
        k32, job = JOB
        k32.AssignProcessToJobObject(ctypes_handle(job), ctypes_handle(proc._handle))

def ctypes_handle(h):
    from ctypes import wintypes
    return wintypes.HANDLE(int(h))

_LOG_LOCK = threading.Lock()


def log(msg):
    try:
        os.makedirs(LOGDIR, exist_ok=True)
        with _LOG_LOCK:
            with open(os.path.join(LOGDIR, 'gateway.log'), 'a', encoding='utf-8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')
    except OSError:
        pass


def checkpoints():
    """the checkpoints whose files exist, in config order; aliases ('jonmodel-fast', 'jonmodel-smart', 'qwen4-jonslatest') come first"""
    cfg = load_and_validate_config(CONFIG, root=ROOT)
    res = {}
    alias_entries = {}
    for c in cfg['checkpoints']:
        if all(os.path.exists(os.path.join(ROOT, p)) for p in (c['binary'], c['model'])):
            res[c['id']] = c
            for alias in c.get('aliases', ()):
                alias_entries[alias] = dict(c, id=alias, alias_of=c['id'], name=f"{alias} ({c['name']})")
    latest = next((c for c in cfg['checkpoints'] if c.get('latest') and c['id'] in res), None)
    if latest:
        alias_entries['qwen4-jonslatest'] = dict(
            latest, id='qwen4-jonslatest', alias_of=latest['id'], name="Qwen4 Jon's Latest (" + latest['name'] + ')'
        )
    return {**alias_entries, **res}

class Child:
    def __init__(self):
        self.proc = None
        self.watchdog = None
        self.id = None
        self.backend = None
        self.loaded_id = None
        self.loading_id = None
        self.active = 0
        self.exclusive = False
        self.last = time.time()
        self.last_chat_finished_mono = None
        self.cv = threading.Condition()
        self._stop_event = threading.Event()
        self._guard_blocker = None  # dict(cid, fingerprint, reason, avail_gib)
        self._last_fingerprint = None
        # the RTX 3070 as a shared card: parked = another tenant holds it (holder, reason, source, since, pid, resume_cid)
        self._park_lock = threading.Lock()
        self.parked = None
        self._stopping = False
        self.off = None           # why the model is not loaded when no tenant holds the card: dict(reason, since)
        self.last_yield = None
        self.last_resume = None
        self.last_stop_at = None   # our engine left the card (slow_read: seconds since a tenant left)
        self.broker = {'url': COMPUTE_BROKER or None, 'live': False, 'detail': 'not contacted yet'}
        self._waiting_pids = set()
        self._exited = set()              # holder pids whose exit _wake_on_exit saw
        self._card_event = threading.Event()
        self._comeback_running = False
        self._own_seen = set()

    @staticmethod
    def _avail_ram_gib():
        return psutil.virtual_memory().available / 2**30

    # ---- tenancy: who holds the card, yield, resume ----
    def tenancy_local(self):
        """engine_guard decides who holds the card only while the compute broker is not live"""
        return not self.broker.get('live')

    def new_watchdog(self):
        return Watchdog(self.proc, on_trip=self._on_watchdog_trip, tenancy=self.tenancy_local)

    def own_pids(self):
        """our engine's processes, including ones whose parent we already ended (a strata-poly still freeing its VRAM
        read as another tenant at 1:59 AM)"""
        live = own_tree(self.proc)
        self._own_seen = {p for p in (self._own_seen | live) if p in live or psutil.pid_exists(p)}
        return self._own_seen

    def _mark_load(self, c=None):
        """start of a load: what the disk has read so far and how much RAM is free (Windows' file cache included); with
        the checkpoint `c`, its model file starts going back into the file cache beside the engine's own load (shard 1, the
        experts; not shard 2, the 21.8 GB PLE table: the engine fetches the ~370 MB of it a 15K prompt needs in ~1.8 s at
        Normal disk priority, and reading all of it after ready took a cold first chat from 14.6 to 16.6 s, 2026-12-09)"""
        try:
            read = psutil.disk_io_counters().read_bytes
        except Exception:
            read = None
        self._load_mark = (time.time(), read, self._avail_ram_gib())
        model = os.path.join(ROOT, c['model']) if c and c.get('model') else None
        self._warm = None
        if model and os.path.isfile(model):
            box = {'stop': threading.Event()}
            box['thread'] = threading.Thread(
                target=lambda: box.update(result=file_warm.warm([model], threads=WARM_THREADS, stop=box['stop'])),
                daemon=True, name='file-warm')
            box['thread'].start()
            self._warm = box

    def _weights_in_ram(self):
        """waits for the load's file-cache read (file_warm.py): a chat after "ready" then reads its prompt at full speed
        instead of faulting the experts back in from the drive (2026-12-09 3:06 AM: 23.8 s vs 7.3 s to first reasoning)"""
        box, self._warm = getattr(self, '_warm', None), None
        if not box:
            return ''
        box['thread'].join()
        r = box.get('result') or {}
        if not r or r.get('stopped'):
            return ''
        if not r.get('bytes'):
            return f'; weights already in RAM (checked in {r["probe_s"]:.2f} s)'
        return (f'; weights: {r["bytes"] / 1e9:.1f} of {r["total_bytes"] / 1e9:.1f} GB were out of RAM, read back in '
                f'{r["seconds"]:.1f} s ({r["gb_s"]:.1f} GB/s)')

    def _load_note(self):
        """what the load read from disk: ~0 GB = the model was in Windows' file cache (2-3 s loads); ~18 GB = read from
        the SN350 NVMe, whose rate under other jobs' reads decides 10-45 s loads (LOG 2026-12-09 01:40)"""
        t0, read, avail = getattr(self, '_load_mark', (None, None, None))
        if t0 is None or read is None:
            return ''
        try:
            gb = (psutil.disk_io_counters().read_bytes - read) / 2**30
        except Exception:
            return ''
        secs = max(time.time() - t0, 1e-3)
        return (f'; disk read {gb:.1f} GB during it ({gb * 1024 / secs:.0f} MB/s), {avail:.1f} GiB RAM available at start'
                + low_disk_note(disk_priorities(self.own_pids())))

    def _note_off(self, reason):
        self.off = {'reason': reason, 'since': time.time()}

    def park(self, reason, holder, source, pid=None, cid=None):
        """The model is off until something clears: another tenant holds the card (source 'local' or 'broker') or a
        safety limit tripped ('safety'). From now on chats are refused at once with who or why and since when; 'local'
        and 'safety' parks come back by themselves (_come_back), a 'broker' park on the broker's resume."""
        with self._park_lock:
            prev = self.parked
            if prev and prev['holder'] == holder and prev['source'] == source:
                return prev
            self.parked = {
                'reason': reason, 'holder': holder, 'source': source, 'pid': pid,
                'since': prev['since'] if prev else time.time(),
                'resume_cid': cid or self.loaded_id or self.loading_id or self.id or (prev or {}).get('resume_cid'),
            }
            rec = self.parked
            start = source != 'broker' and not self._comeback_running
            if start:
                self._comeback_running = True
        log(f'card taken by {holder} ({source}): {reason}' if source != 'safety' else f'model off for safety: {reason}')
        if pid:
            self._wake_on_exit(pid)
        if start:
            threading.Thread(target=self._come_back, daemon=True, name='card-comeback').start()
        return rec

    def _wake_on_exit(self, pid):
        """The holder's exit is an event (WaitForSingleObject): it wakes _come_back at once instead of at its next look."""
        with self._park_lock:
            if pid in self._waiting_pids:
                return
            self._waiting_pids.add(pid)

        def run():
            try:
                psutil.Process(pid).wait()
            except psutil.NoSuchProcess:
                pass
            except Exception as exc:
                log(f'cannot wait on holder pid {pid}: {exc}')
            finally:
                with self._park_lock:
                    self._waiting_pids.discard(pid)
            self._exited.add(pid)
            self._card_event.set()

        threading.Thread(target=run, daemon=True, name=f'card-holder-{pid}').start()

    def _come_back(self):
        """While parked on a local holder or a safety limit: look again every 2 s (GPU load, temperature and free RAM have
        no event; the holder's exit wakes it at once) and load the model once it is clear: a safety limit after two
        clean looks, a card another program held after QUIET_S of reading free (it may start again right away)."""
        clean, clean_since = 0, None
        try:
            while True:
                self._card_event.wait(COMEBACK_LOOK_S)
                self._card_event.clear()
                rec = self.parked
                if rec is None or rec['source'] == 'broker' or self._stop_event.is_set():
                    return
                try:
                    check(before_launch=True, tenancy=self.tenancy_local(), own_pids=self.own_pids(), spill=False,
                          resume=True)
                except CardTaken as taken:
                    clean, clean_since = 0, None
                    self.park(str(taken), taken.holder, 'local', pid=taken.pid)
                    continue
                except GuardError:
                    clean, clean_since = 0, None
                    continue
                clean += 1
                clean_since = clean_since or time.time()
                quiet = time.time() - clean_since
                if (rec['source'] == 'safety' and clean >= 2) or (rec['source'] == 'local' and quiet >= QUIET_S):
                    left = rec.get('pid') in self._exited
                    why = (f'{rec["holder"]} exited' if left else f'cleared: {rec["holder"]}') + \
                          (f'; the card read free for {quiet:.0f} s' if rec['source'] == 'local' else '')
                    err = self.resume(why, source=rec['source'])
                    if err is None or self.parked is None:
                        return
                    clean, clean_since = 0, None
        finally:
            with self._park_lock:
                self._comeback_running = False
            if self.parked and self.parked['source'] != 'broker' and not self._stop_event.is_set():
                with self._park_lock:
                    self._comeback_running = True
                threading.Thread(target=self._come_back, daemon=True, name='card-comeback').start()

    def parked_refusal(self, cid, rec=None):
        rec = rec or self.parked
        if not rec:
            return None
        since = time.strftime('%I:%M:%S %p', time.localtime(rec['since'])).lstrip('0')
        held = f'since {since} ({time.time() - rec["since"]:.0f} s)'
        if rec['source'] == 'safety':
            return f'{cid} is off for safety: {rec["holder"]} {held}. It loads again by itself when that clears.'
        return (f'{cid} is paused: the RTX 3070 is in use by {rec["holder"]} {held}. '
                f'It loads again by itself when the card is free.')

    def _refuse_launch(self, cid, error, timing, **fail_kw):
        """a pre-launch check failed: park on the holder or the safety reason; the refusal names it"""
        taken = isinstance(error, CardTaken)
        # the record itself, not self.parked: the holder may already have left and a resume cleared it
        rec = (self.park(str(error), error.holder, 'local', pid=error.pid, cid=cid) if taken
               else self.park(str(error), str(error), 'safety', cid=cid))
        msg = self.parked_refusal(cid, rec)
        if timing:
            timing.fail('card_parked' if taken else 'guard_refused', msg, **fail_kw)
        return msg

    def holder_now(self):
        """Explicit unload: the program the card is being freed for, or None. A bench that unloads inside its own
        compute lease gets the model parked on that lease (back when it leaves); with nobody on the card the unload is
        someone wanting the model off (a process-cold proof), so it stays off until the next chat, whatever comes and
        goes on the card meanwhile (Lead 2026-12-09 2:22 AM: an ARK lease 3 s later had turned that into a park)."""
        if not self.tenancy_local() or self.parked:
            return None
        try:
            check(before_launch=False, tenancy=True, own_pids=self.own_pids(), spill=False)
        except CardTaken as taken:
            return taken
        except GuardError:
            pass
        return None

    def _on_watchdog_trip(self, wd, error):
        """Watchdog thread: a holder appeared (yield) or a safety limit tripped (stop now); both come back by themselves."""
        if isinstance(error, CardTaken):
            self.park(str(error), error.holder, 'local', pid=error.pid)
            self.yield_card(urgent=True)
            return
        self.park(str(error), str(error), 'safety')
        log(f'GPU guard stopping {self.id}: {error}')
        try:
            stop_server(wd.proc)
        except OSError:
            pass

    def _free_card_locked(self):
        """with cv held and no chat left on the gateway: give the VRAM back. PolyStrata unloads to hot standby when the
        engine is idle; its warm-start pass after a load runs until the first request and answers 409 busy, so then the
        process is stopped (measured 2026-12-09: 0.86-2.04 s to free the card; waiting on the engine instead took 17.9 s)."""
        proc = self.proc
        if not proc or proc.poll() is not None:
            if proc or self.id:
                self.stop()
            return 'nothing loaded'
        if self.watchdog:
            self.watchdog.stop()
            self.watchdog = None
        if self.backend == 'polystrata' and self.loaded_id and not self.active:
            try:
                status, _ = self._poly_post('/v1/unload', timeout=60)
                if status == 200:
                    log(f'{self.loaded_id} unloaded to hot standby for another tenant')
                    self.loaded_id, self.loading_id = None, None
                    return 'unloaded to hot standby'
                log(f'/v1/unload answered {status}; stopping the engine')
            except Exception as exc:
                log(f'/v1/unload failed ({exc}); stopping the engine')
        else:
            log(f'stopping the engine to free the card (backend {self.backend}, loaded {self.loaded_id}, '
                f'{self.active} chats on it)')
        self.stop()
        return 'engine stopped'

    def yield_card(self, urgent, grace_s=0.0):
        """Free the card for the tenant recorded in self.parked. urgent: now; else in-flight chats get up to grace_s."""
        t0 = time.time()
        if not self.cv.acquire(timeout=1.0):
            # a load holds the lock while it waits for the engine: ending the engine ends that load at once
            proc = self.proc
            if proc is not None:
                stop_server(proc)
            with self.cv:
                how = self._free_card_locked() if self.proc else 'stopped a load in progress'
        else:
            try:
                if not urgent and self.active:
                    self.cv.wait_for(lambda: self.active == 0, timeout=max(0.0, grace_s))
                how = self._free_card_locked()
            finally:
                self.cv.release()
        secs = time.time() - t0
        try:
            mem = gpu_stats()[2]
        except Exception:
            mem = None
        self.last_yield = {'to': (self.parked or {}).get('holder'), 'at': time.time(), 'freed_s': round(secs, 2),
                           'how': how, 'urgent': bool(urgent), 'gpu_used_mib_after': mem}
        log(f'yielded the RTX 3070 in {secs:.2f} s ({how}; GPU now {mem} MiB used)')
        return how, secs

    def resume(self, why, source, previous_holder=None):
        """The card is free again: load the model that was loaded (else latest) with no chat needed."""
        with self._park_lock:
            rec = self.parked
            if rec is None:
                return 'not parked'
            if source != 'broker' and rec['source'] == 'broker':
                return 'the compute broker parked it; waiting for its resume'
            self.parked = None
        cid = rec.get('resume_cid')
        if not cid:
            try:
                cid = checkpoints().get('qwen4-jonslatest', {}).get('alias_of', 'qwen4-jonslatest')
            except ConfigError as exc:
                return f'cannot resume: {exc}'
        t0 = time.time()
        log(f'card free ({why}); loading {cid}')
        err = self.acquire(cid)
        ready_s = time.time() - t0
        self.last_resume = {'at': t0, 'why': why, 'previous_holder': previous_holder or rec['holder'],
                            'held_s': round(t0 - rec['since'], 1), 'cid': cid, 'ready_s': round(ready_s, 2), 'error': err}
        if err is None:
            self.release()
            log(f'card free -> {cid} ready in {ready_s:.2f} s (the card was held by {rec["holder"]} for {t0 - rec["since"]:.0f} s)')
        else:
            log(f'card free but {cid} did not load: {err}')
        return err

    def register_with_broker(self):
        """Tell the compute pool's 3070 broker we are its resident tenant; unreachable = engine_guard's local fallback."""
        if not COMPUTE_BROKER:
            self.broker.update(live=False, detail='no broker configured: local fallback (engine_guard.py)')
            return
        body = json.dumps({
            'id': 'qwen4', 'resource': 'pc:gpu', 'tier': 'resident', 'vramGb': RESIDENT_VRAM_GB,
            'yieldUrl': f'http://127.0.0.1:{PORT}/internal/compute/yield',
            'resumeUrl': f'http://127.0.0.1:{PORT}/internal/compute/resume',
            'statusUrl': f'http://127.0.0.1:{PORT}/admin/status',
        }).encode()
        req = urllib.request.Request(f'{COMPUTE_BROKER}/tenants/register', data=body,
                                     headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                ok = 200 <= r.status < 300
                detail = r.read(300).decode('utf-8', errors='replace')
        except Exception as exc:
            ok, detail = False, f'{type(exc).__name__}: {exc}'
        self.broker.update(live=ok, detail=(f'registered at {time.strftime("%I:%M:%S %p")}: {detail}' if ok
                                            else f'not reachable ({detail[:160]}): local fallback (engine_guard.py)'))
        log(f'compute broker {COMPUTE_BROKER}: {self.broker["detail"]}')

    def broker_called(self):
        if not self.broker.get('live'):
            self.broker.update(live=True, detail=f'called us at {time.strftime("%I:%M:%S %p")}')
            log('compute broker is live (it called the gateway): tenancy now decided by the broker')

    def card_status(self):
        """/admin/status 'card': why the model is or is not on the card, and since when"""
        proc = self.proc
        alive = bool(proc and proc.poll() is None)
        rec = self.parked
        state = ('parked' if rec else 'loaded' if alive and self.loaded_id else 'loading' if alive and self.loading_id
                 else 'standby' if alive else 'off')
        iso = lambda t: time.strftime('%Y-%m-%d %I:%M:%S %p', time.localtime(t))  # noqa: E731
        out = {'state': state, 'tenancy': 'compute broker' if self.broker.get('live') else 'local fallback (engine_guard.py)',
               'broker': dict(self.broker)}
        if rec:
            out.update(holder=rec['holder'], reason=rec['reason'], source=rec['source'], since=iso(rec['since']),
                       for_s=round(time.time() - rec['since']), resumes={
                           'broker': 'when the compute broker calls /internal/compute/resume',
                           'safety': 'by itself when the limit has cleared (two looks 2 s apart)',
                       }.get(rec['source'], f'by itself once the card has read free for {QUIET_S:.0f} s'))
        elif state in ('off', 'standby'):
            if proc is not None and not alive and not self._stopping:
                out.update(reason=f'engine exited with code {proc.poll()} (see bench/logs/gateway-{self.id}.log)')
            elif self.off:
                out.update(reason=self.off['reason'], since=iso(self.off['since']),
                           for_s=round(time.time() - self.off['since']))
            else:
                out.update(reason='not loaded since the gateway started')
        out['last_yield'] = self.last_yield and {**self.last_yield, 'at': iso(self.last_yield['at'])}
        out['last_resume'] = self.last_resume and {**self.last_resume, 'at': iso(self.last_resume['at'])}
        return out

    def stop_reason(self):
        if self.watchdog and self.watchdog.reason:
            return self.watchdog.reason
        return (self.parked or {}).get('reason')

    @staticmethod
    def _config_fingerprint(c):
        cfg_sig = None
        if c.get('config'):
            p = os.path.join(ROOT, c['config'])
            try:
                st = os.stat(p)
                cfg_sig = (p, st.st_mtime_ns, st.st_size)
            except OSError:
                cfg_sig = (p, None, None)
        return json.dumps({
            'id': c.get('id'),
            'binary': c.get('binary'),
            'model': c.get('model'),
            'env': c.get('env'),
            'args': c.get('args'),
            'cfg': cfg_sig,
        }, sort_keys=True)

    def stop(self):
        if self.watchdog:
            self.watchdog.stop()
            if self.watchdog.reason:
                log(f'GPU guard stopped {self.id}: {self.watchdog.reason}')
                try:
                    avail_gib = self._avail_ram_gib()
                except Exception:
                    avail_gib = 0.0
                self._guard_blocker = {
                    'cid': self.id,
                    'fingerprint': self._last_fingerprint,
                    'reason': self.watchdog.reason,
                    'avail_gib': avail_gib,
                }
            self.watchdog = None
        box = getattr(self, '_warm', None)
        if box:
            box['stop'].set()
        if self.proc:
            self._stopping = True    # a stop in progress is not a crash (status said "exited with code 1")
            try:
                stop_server(self.proc)
            finally:
                self._stopping = False
        if self.id is not None or self.proc is not None:
            log(f'stopped {self.id}')
            self.last_stop_at = time.time()
        self.proc, self.id, self.backend = None, None, None
        self.loaded_id = None
        self.loading_id = None

    def shutdown(self):
        self._stop_event.set()
        with self.cv:
            self.stop()
            self.cv.notify_all()

    def _poly_post(self, path, timeout=180):
        req = urllib.request.Request(
            f'http://127.0.0.1:{CHILD}{path}',
            data=b'{}',
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode('utf-8', errors='replace')
                try:
                    payload = json.loads(raw) if raw.strip() else {}
                except json.JSONDecodeError:
                    payload = {'raw': raw[:200]}
                return r.status, payload
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')[:200]
            raise RuntimeError(f'{path} HTTP {exc.code}: {detail}') from exc

    def _spawn_polystrata(self, cid, c, lazy=False):
        cfg_path = os.path.join(ROOT, c['config'])
        if not os.path.isfile(cfg_path):
            raise RuntimeError(f'PolyStrata config not found: {cfg_path}')
        with open(cfg_path, encoding='utf-8') as f:
            validate_polystrata_config(json.load(f), source=c['config'])
        env = dict(os.environ, **c.get('env', {}))
        cu13_bin = os.path.join(ROOT, 'tools', 'polystrata-v0.2.20-poly.10', 'deps', 'nvidia', 'cu13', 'bin', 'x86_64')
        env['PATH'] = cu13_bin + os.pathsep + env.get('PATH', '')
        venv_site = os.path.join(ROOT, 'tools', 'venv', 'Lib', 'site-packages')
        poly_term = os.path.join(ROOT, 'research', 'external', 'PolyStrata', 'terminal')
        env['PYTHONPATH'] = os.pathsep.join(p for p in (poly_term, venv_site, env.get('PYTHONPATH', '')) if p)
        cmd = [sys.executable, os.path.join(poly_term, 'serve', 'server.py'), '--engine', 'strata',
               '--config', cfg_path, '--port', str(CHILD), '--offline', '--no-api-key']
        if lazy:
            cmd.append('--lazy')
        log(f'starting {cid} (lazy={lazy}): {" ".join(cmd)} env {c.get("env", {})}')
        self._mark_load(c)
        os.makedirs(LOGDIR, exist_ok=True)
        with open(os.path.join(LOGDIR, f'gateway-{c["id"]}.log'), 'w', encoding='utf-8') as logf:
            self.proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )
        add_to_job(self.proc)
        self.id = cid
        self.backend = 'polystrata'

    def prewarm_loaded(self):
        """Load latest eagerly through the single normal loading pipeline so the first chat hits a warm engine."""
        with self.cv:
            if self.proc or self.active:
                return
            try:
                cps = checkpoints()
            except ConfigError as exc:
                log(f'prewarm skipped due to config error: {exc}')
                return
            best = cps.get('qwen4-jonslatest')
            if not best or best.get('backend') != 'polystrata':
                return
            cid = best.get('alias_of', 'qwen4-jonslatest')
            c = cps[cid]
            try:
                check(before_launch=True, tenancy=self.tenancy_local(), own_pids=self.own_pids())
            except GuardError as error:
                log(f'{cid} startup prewarm deferred by GPU guard: {error}')
                self._refuse_launch(cid, error, None)
                return
            self.loading_id = cid
            try:
                self._spawn_polystrata(cid, c, lazy=False)
            except Exception as exc:
                log(f'{cid} startup prewarm spawn failed: {exc}')
                self.stop()
                return
            self.watchdog = self.new_watchdog()
            t0 = time.time()
            while not self.healthy():
                if self.proc.poll() is not None or time.time() - t0 > 600:
                    guard_reason = self.watchdog.reason if self.watchdog else None
                    log(f'{cid} startup prewarm failed within {time.time() - t0:.1f} s ({guard_reason or "unhealthy"})')
                    if not self.parked and not guard_reason:
                        self._note_off(f'{cid} failed to start, see bench/logs/gateway-{c["id"]}.log')
                    self.stop()
                    return
                time.sleep(0.1)
            self.loaded_id, self.off = cid, None
            self.loading_id = None
            self.last = time.time()
            warm = self._weights_in_ram()
            log(f'{cid} loaded and warm in {time.time() - t0:.2f} s{self._load_note()}{warm}')

    def healthy(self):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{CHILD}/health', timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def acquire(self, cid, exclusive=False, timing=None):
        """make cid the running checkpoint and count a request on it; returns an error string or None"""
        try:
            cps = checkpoints()
        except ConfigError as exc:
            msg = f'invalid checkpoint configuration: {exc}'
            if timing:
                timing.fail('config_error', msg, kind='acquire')
            return msg
        if cid not in cps:
            msg = f'unknown checkpoint {cid}; known: {", ".join(cps)}'
            if timing:
                timing.fail('unknown_checkpoint', msg, kind='acquire')
            return msg
        c = cps[cid]
        cid = c.get('alias_of', cid)
        c = cps[cid]
        fp = self._config_fingerprint(c)
        with self.cv:
            refusal = self.parked_refusal(cid)
            if refusal:
                if timing:
                    timing.fail('card_parked', refusal, kind='acquire')
                return refusal
            if self.exclusive or (exclusive and self.active):
                msg = 'another request is using the model'
                if timing:
                    timing.fail('busy', msg, kind='acquire')
                return msg
            while self.id != cid and self.active > 0:
                self.cv.wait()
                refusal = self.parked_refusal(cid)
                if refusal:
                    if timing:
                        timing.fail('card_parked', refusal, kind='acquire')
                    return refusal
                if self.exclusive:
                    msg = 'a model action is using the model'
                    if timing:
                        timing.fail('busy', msg, kind='acquire')
                    return msg
            if self.id == cid and self.proc and self.proc.poll() is None and self.loaded_id == cid:
                self.active += 1
                self.exclusive = exclusive
                if timing:
                    timing.record_attempt('acquire', 'ok', load_kind='warm')
                    timing.ready('warm', load_kind='warm')
                return None
            # Always evaluate current live conditions first: if a transient blocker (game/overlapping engine/GPU busy)
            # has cleared, the very first safe request proceeds with zero artificial wait. If the previous run was
            # killed mid-run for RAM on the exact same unchanged config, refuse until free RAM actually recovers.
            is_standby = (
                self.id == cid and self.proc and self.proc.poll() is None
                and self.backend == 'polystrata' and self.loaded_id is None
            )
            planned_load_kind = 'hot_standby' if is_standby else 'process_cold'
            # our own engine for another checkpoint is what holds the GPU: it is stopped below and the guard runs again
            # after, so checking now refused every switch away from latest (2026-12-07, Q8_0 yardstick never loaded)
            switching = self.proc is not None and self.proc.poll() is None and not is_standby
            try:
                if not switching:
                    check(before_launch=True, tenancy=self.tenancy_local(), own_pids=self.own_pids())
            except GuardError as error:
                return self._refuse_launch(cid, error, timing, kind='acquire', load_kind=planned_load_kind)
            if self._guard_blocker is not None:
                blk = self._guard_blocker
                if (
                    'RAM free' in blk['reason']
                    and blk['cid'] == cid
                    and blk['fingerprint'] == fp
                ):
                    try:
                        avail_now = self._avail_ram_gib()
                    except Exception:
                        avail_now = blk['avail_gib']
                    if avail_now < blk['avail_gib'] + 1.5:
                        msg = (
                            f'not reloading {cid}: previous run stopped by GPU guard ({blk["reason"]}) '
                            f'and free RAM has not recovered ({avail_now:.1f} vs {blk["avail_gib"]:.1f} GiB)'
                        )
                        if timing:
                            timing.fail('guard_refused', msg, kind='guard_unchanged', load_kind=planned_load_kind)
                        return msg
                self._guard_blocker = None
            self._last_fingerprint = fp
            # Hot-standby PolyStrata cold load: Python + tokenizer already warm, engine unloaded (0 MiB VRAM)
            if is_standby:
                self.loading_id = cid
                self._mark_load(c)
                self.watchdog = self.new_watchdog()
                t0 = time.time()
                try:
                    status, _ = self._poly_post('/v1/load', timeout=180)
                    if status != 200:
                        raise RuntimeError(f'/v1/load returned {status}')
                except Exception as exc:
                    guard_reason = self.watchdog.reason if self.watchdog else None
                    log(f'{cid} hot-standby /v1/load failed ({exc}), falling back to full restart')
                    if timing:
                        timing.record_attempt(
                            'hot_standby_load',
                            'guard_killed' if guard_reason else 'failed_fallback',
                            reason=guard_reason or str(exc),
                            load_kind='hot_standby',
                        )
                    self.stop()
                    if self.parked:
                        msg = self.parked_refusal(cid)
                        if timing:
                            timing.fail('card_parked', msg)
                        return msg
                    if guard_reason:
                        msg = f'not starting {cid}: {guard_reason}'
                        if timing:
                            timing.fail('guard_killed', msg)
                        return msg
                else:
                    warm = self._weights_in_ram()
                    log(f'{cid} ready from hot-standby in {time.time() - t0:.2f} s{self._load_note()}{warm}')
                    self.loaded_id, self.off = cid, None
                    self.loading_id = None
                    self.active += 1
                    self.exclusive = exclusive
                    if timing:
                        timing.record_attempt('acquire', 'ok', load_kind='hot_standby')
                        timing.ready('cold', load_kind='hot_standby')
                    return None
            if self.proc:
                self.stop()
            try:
                check(before_launch=True, tenancy=self.tenancy_local(), own_pids=self.own_pids())
            except GuardError as error:
                return self._refuse_launch(cid, error, timing, kind='process_cold_start', load_kind='process_cold')
            env = dict(os.environ, **c.get('env', {}))
            context = c.get('context', CTX)
            self.loading_id = cid
            try:
                if c.get('backend') == 'polystrata':
                    self._spawn_polystrata(cid, c, lazy=False)
                else:
                    cmd = [os.path.join(ROOT, c['binary']), '-m', os.path.join(ROOT, c['model']), '--host', '127.0.0.1',
                           '--port', str(CHILD), '-np', '1', '--no-webui', '-c', str(context)] + c.get('args', [])
                    log(f'starting {cid}: {" ".join(cmd)} env {c.get("env", {})}')
                    os.makedirs(LOGDIR, exist_ok=True)
                    with open(os.path.join(LOGDIR, f'gateway-{c["id"]}.log'), 'w', encoding='utf-8') as logf:
                        self.proc = subprocess.Popen(
                            cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                        )
                    add_to_job(self.proc)
                    self.id = cid
                    self.backend = c.get('backend')
            except Exception as exc:
                log(f'{cid} spawn failed: {exc}')
                self.stop()
                msg = f'{cid} failed to spawn: {exc}'
                if timing:
                    timing.fail('spawn_failed', msg, kind='process_cold_start', load_kind='process_cold')
                return msg
            self.watchdog = self.new_watchdog()
            t0 = time.time()
            while not self.healthy():
                if self.proc.poll() is not None or time.time() - t0 > 600:
                    guard_reason = self.watchdog.reason if self.watchdog else None
                    timed_out = self.proc.poll() is None
                    self.stop()
                    if self.parked:
                        msg = self.parked_refusal(cid)
                        if timing:
                            timing.fail('card_parked', msg, kind='process_cold_start', load_kind='process_cold')
                        return msg
                    if guard_reason:
                        msg = f'{cid} stopped by GPU guard during startup: {guard_reason}'
                        if timing:
                            timing.fail('guard_killed', msg, kind='process_cold_start', load_kind='process_cold')
                        return msg
                    if timed_out:
                        msg = f'{cid} timed out starting after 600 s, see bench/logs/gateway-{c["id"]}.log'
                        if timing:
                            timing.fail('startup_timeout', msg, kind='process_cold_start', load_kind='process_cold')
                        return msg
                    msg = f'{cid} failed to start, see bench/logs/gateway-{c["id"]}.log'
                    if timing:
                        timing.fail('startup_failed', msg, kind='process_cold_start', load_kind='process_cold')
                    return msg
                time.sleep(0.1)
            warm = self._weights_in_ram()
            log(f'{cid} ready in {time.time() - t0:.2f} s{self._load_note()}{warm}')
            self.loaded_id, self.off = cid, None
            self.loading_id = None
            self.active += 1
            self.exclusive = exclusive
            if timing:
                timing.record_attempt('acquire', 'ok', load_kind='process_cold')
                timing.ready('cold', load_kind='process_cold')
            return None

    def release(self, exclusive=False, is_chat=False):
        with self.cv:
            self.active = max(0, self.active - 1)
            if exclusive:
                self.exclusive = False
            self.last = time.time()
            if is_chat:
                self.last_chat_finished_mono = time.monotonic()
            self.cv.notify_all()

    def _unload_protection_reason_locked(self):
        if self.active > 0:
            return 'cannot unload: a live chat is currently active (pass force=true to override)'
        if self.last_chat_finished_mono is not None:
            ago = time.monotonic() - self.last_chat_finished_mono
            if ago < CHAT_UNLOAD_GRACE_S:
                return (
                    f'cannot unload: live chat finished {ago:.1f}s ago '
                    f'(< {int(CHAT_UNLOAD_GRACE_S)}s grace window; pass force=true to override)'
                )
        return None

    def check_unload_allowed(self, force=False):
        if force:
            return None
        with self.cv:
            return self._unload_protection_reason_locked()

    def unload_idle(self, force=False):
        with self.cv:
            if not force:
                reason = self._unload_protection_reason_locked()
                if reason:
                    return reason
            holder = self.holder_now()   # looked at before our engine stops: who the card is freed for
            self._note_off('unloaded on request (POST /admin/unload); loads again on the next chat' if holder is None else
                           f'unloaded on request for {holder.holder}')
            self.stop()
        if holder is not None:
            self.park(str(holder), holder.holder, 'local', pid=holder.pid)
        return None

    def cancel_exclusive(self):
        with self.cv:
            if not self.exclusive or not self.proc:
                return False
            self.stop()
            self.cv.notify_all()
            return True

    def reaper(self):
        while not self._stop_event.wait(30):
            if IDLE_S <= 0:
                continue
            try:
                with self.cv:
                    if self.proc and self.loaded_id and self.active == 0 and time.time() - self.last > IDLE_S:
                        self.stop()
            except Exception as exc:
                log(f'reaper error: {exc}')

child = Child()
slow_reads = slow_read.SlowReads(own_fn=lambda: child.own_pids())


def card_history():
    """for slow_read's snapshots: how long ago something else left the card, and our engine started"""
    now, out = time.time(), {}
    mark = getattr(child, '_load_mark', None)
    if mark and mark[0]:
        out['since_engine_start_s'] = round(now - mark[0], 1)
    if child.last_stop_at:
        out['since_our_last_engine_left_s'] = round(now - child.last_stop_at, 1)
    if child.last_resume:
        out['since_tenant_left_s'] = round(now - child.last_resume['at'], 1)
        out['tenant_that_left'] = child.last_resume.get('previous_holder')
    if child.parked:
        out['parked'] = {k: child.parked.get(k) for k in ('holder', 'reason', 'source')}
    return out


workbench = Workbench(
    child, checkpoints, CTX, f'http://127.0.0.1:{CHILD}',
    os.path.join(ROOT, 'bench', 'results.jsonl'), context_probe,
)


class TelemetryBridge:
    """Non-blocking background telemetry bridge from gateway -> Cloudflare Workers hub.

    - Inference events are queued with put_nowait (0 ms added to inference path).
    - Snapshots push every QWEN4_DASHBOARD_PUSH_INTERVAL (default 15 s) while a token exists,
      keeping https://<your-dashboard>.workers.dev permanently live & never stale.
    """

    def __init__(self, get_workbench_status, root=ROOT):
        self._get_workbench_status = get_workbench_status
        self._root = root
        self._event_q = queue.Queue(maxsize=256)
        self._push_wake = threading.Event()
        self._stop = threading.Event()
        self._started = False
        self._start_lock = threading.Lock()
        self._chat_cache = []
        self._chat_mtime = -1.0

    def enqueue_inference(self, event):
        if not isinstance(event, dict):
            return False
        try:
            self._event_q.put_nowait(dict(event))
            self._push_wake.set()
            return True
        except queue.Full:
            return False

    def notify_live_change(self):
        self._push_wake.set()

    def build_snapshot_payload(self):
        with dash_mod.lock:
            raw = {
                **dash_mod.state,
                'updated': dash_mod.state['updated'].copy(),
                'updated_ts': dash_mod.state['updated_ts'].copy(),
            }
        pc = dict(raw.get('pc') or {})
        results_path = os.path.join(self._root, 'bench', 'results.jsonl')
        try:
            mt = os.path.getmtime(results_path)
            if mt != self._chat_mtime:
                self._chat_cache = telemetry_client.read_chat_timings(results_path)
                self._chat_mtime = mt
        except OSError:
            pass
        if self._chat_cache:
            pc['chat_timings'] = self._chat_cache
        raw['pc'] = pc
        raw['workbench'] = self._get_workbench_status()
        state_path = os.path.join(self._root, 'STATE.md')
        try:
            with open(state_path, encoding='utf-8', errors='replace') as fh:
                state_md = fh.read()
        except OSError:
            state_md = ''
        return {
            'raw': raw,
            'stateMd': state_md,
            'pushedAtMs': int(time.time() * 1000),
            'source': 'gateway.py',
        }

    def push_snapshot_once(self, url=None, token=None):
        tok = telemetry_client.resolve_ingest_token(token or '')
        if not tok:
            return None
        payload = self.build_snapshot_payload()
        return telemetry_client.push_snapshot(payload, url=url, token=tok, timeout=15.0)

    def _inference_worker(self):
        while not self._stop.is_set():
            try:
                first = self._event_q.get(timeout=1.0)
            except queue.Empty:
                continue
            batch = [first]
            while len(batch) < 20:
                try:
                    batch.append(self._event_q.get_nowait())
                except queue.Empty:
                    break
            tok = telemetry_client.resolve_ingest_token()
            if not tok:
                continue
            try:
                telemetry_client.push_inference(batch, token=tok, timeout=10.0)
            except Exception as exc:
                log(f'telemetry inference push failed ({len(batch)} ev): {exc}')

    def _snapshot_worker(self):
        interval_s = max(5.0, float(os.environ.get('QWEN4_DASHBOARD_PUSH_INTERVAL', '15')))
        min_wake_gap_s = 3.0
        # Brief initial delay so collectors populate pc/vps/project before first push
        self._stop.wait(4.0)
        last_push = 0.0
        while not self._stop.is_set():
            now_mono = time.monotonic()
            should_push = (now_mono - last_push) >= interval_s or (
                self._push_wake.is_set() and (now_mono - last_push) >= min_wake_gap_s
            )
            if should_push:
                self._push_wake.clear()
                if telemetry_client.resolve_ingest_token():
                    try:
                        self.push_snapshot_once()
                    except Exception as exc:
                        log(f'telemetry snapshot push failed: {exc}')
                last_push = time.monotonic()
            remaining = max(0.5, interval_s - (time.monotonic() - last_push))
            woke = self._push_wake.wait(timeout=remaining)
            if woke and not self._stop.is_set():
                gap = min_wake_gap_s - (time.monotonic() - last_push)
                if gap > 0:
                    self._stop.wait(gap)

    def start(self):
        if os.environ.get('QWEN4_DASHBOARD_PUSH_DISABLED', '').strip().lower() in ('1', 'true', 'yes'):
            return
        with self._start_lock:
            if self._started:
                return
            self._started = True
            threading.Thread(target=self._inference_worker, name='telemetry-inference', daemon=True).start()
            threading.Thread(target=self._snapshot_worker, name='telemetry-snapshot', daemon=True).start()

    def stop(self):
        self._stop.set()
        self._push_wake.set()


telemetry_bridge = TelemetryBridge(workbench.status, root=ROOT)

def ollama_model(c):
    # the digest changes with the checkpoint's entry, so OpenCode reads /api/show again after an edit
    digest = hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()
    return {'name': c['id'], 'model': c['id'], 'modified_at': '2026-12-04T00:00:00Z', 'size': 0, 'digest': digest,
            'details': {'format': 'gguf', 'family': 'qwen4', 'parameter_size': '35B', 'quantization_level': c.get('quant', '')}}

def compute_call(action, req):
    """The compute broker's calls to its resident tenant (contract: Compute Lead 2026-12-09).
    yield {reason, summary, urgent, graceMs}: refuse new chats at once, free the VRAM, answer when it is free.
    resume {reason, previousHolder}: load the model again in the background (202), unless a program is measurably on
    the card: then 409 {ok: false, refused: true, holder, reason} and the model stays parked; the broker calls resume
    again when that holder has left (a broker mistake must not cost Jon's game or an ARK test, Lead 2026-12-09)."""
    child.broker_called()
    if action == 'yield':
        summary = str(req.get('summary') or req.get('reason') or 'another compute tenant')
        child.park(str(req.get('reason') or 'job'), summary, 'broker')
        grace_s = float(req.get('graceMs', YIELD_GRACE_MS)) / 1000.0
        how, secs = child.yield_card(bool(req.get('urgent')), grace_s)
        workbench.invalidate_concurrency_cache()
        return 200, {'ok': True, 'parked': True, 'vramFree': True, 'freedMs': round(secs * 1000), 'how': how,
                     'gpuUsedMiB': (child.last_yield or {}).get('gpu_used_mib_after')}
    rec = child.parked
    if not rec:
        return 200, {'ok': True, 'loading': None, 'detail': 'not parked'}
    prev = str(req.get('previousHolder') or '')
    try:
        check(before_launch=True, tenancy=False, own_pids=child.own_pids(), spill=False)
    except CardTaken as taken:
        log(f'compute broker resume refused: {taken.holder} is on the card ({taken})')
        return 409, {'ok': False, 'refused': True, 'loading': None, 'holder': taken.holder, 'reason': str(taken),
                     'detail': 'the card is in use; call resume again when it is free'}
    except GuardError:
        pass  # a safety limit: resume() parks on it and comes back by itself once it clears
    why = f"compute broker: {req.get('reason') or 'card-free'}" + (f', {prev} left' if prev else '')
    threading.Thread(target=child.resume, args=(why, 'broker', prev or None), daemon=True).start()
    return 202, {'ok': True, 'loading': rec.get('resume_cid') or 'qwen4-jonslatest'}


class Handler(DashboardHandler):
    protocol_version = 'HTTP/1.1'

    def telemetry(self):
        return {**super().telemetry(), 'workbench': workbench.status()}

    def log_message(self, fmt, *a):
        log('request ' + (fmt % a))

    def send_json(self, obj, status=200):
        b = json.dumps(obj).encode('utf-8')
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            self.close_connection = True

    def _read_body(self):
        raw_len = self.headers.get('Content-Length')
        if raw_len is None or raw_len == '':
            return b'{}', None
        try:
            n = int(raw_len)
        except ValueError:
            return None, (400, {'error': 'invalid Content-Length header'})
        if n < 0:
            return None, (400, {'error': 'negative Content-Length header'})
        if n > MAX_BODY_BYTES:
            return None, (413, {'error': f'request body exceeds {MAX_BODY_BYTES} bytes'})
        return (self.rfile.read(n) if n else b'{}'), None

    def do_GET(self):
        try:
            p = self.path.split('?')[0]
            if p == '/':
                b = b'Ollama is running'
                try:
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    self.close_connection = True
            elif p == '/api/version':
                self.send_json({'version': '0.13.0'})
            elif p == '/api/tags':
                self.send_json({'models': [ollama_model(c) for c in checkpoints().values()]})
            elif p == '/v1/models':
                self.send_json({'object': 'list', 'data': [{'id': c['id'], 'object': 'model', 'owned_by': 'local'} for c in checkpoints().values()]})
            elif p == '/health':
                proc = child.proc
                alive = bool(proc and proc.poll() is None)
                self.send_json({
                    'status': 'ok',
                    'running': child.loaded_id if alive else None,
                    'standby': child.id if alive and child.loaded_id is None else None,
                    'loading': child.loading_id if alive and child.loaded_id is None else None,
                    'card': child.card_status()['state'],
                })
            elif p in ('/dashboard', '/dashboard/', '/events', '/status.json', '/log', '/admin/status'):
                if not self.local_control_request():
                    self.send_json({'error': 'workbench access is local only'}, 403)
                elif p == '/admin/status':
                    self.send_json({**workbench.status(), 'card': child.card_status(),
                                    'disk_priority': disk_priorities(child.own_pids())})
                else:
                    super().do_GET()
            else:
                self.send_json({'error': 'not found'}, 404)
        except ConfigError as exc:
            log(f'config error on GET {self.path}: {exc}')
            self.send_json({'error': {'message': str(exc), 'type': 'config_error'}}, 500)
        except Exception as exc:
            log(f'unhandled error on GET {self.path}: {traceback.format_exc()}')
            self.send_json({'error': {'message': str(exc), 'type': 'internal_error'}}, 500)

    def local_control_request(self):
        hosts = {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}
        origin = self.headers.get('Origin')
        return self.headers.get('Host') in hosts and (origin is None or origin in {f'http://{host}' for host in hosts})

    def do_POST(self):
        try:
            body, body_err = self._read_body()
            if body_err is not None:
                return self.send_json(body_err[1], body_err[0])
            p = self.path.split('?')[0]
            try:
                req = json.loads(body or b'{}')
            except (json.JSONDecodeError, UnicodeError):
                return self.send_json({'error': 'invalid JSON'}, 400)
            if not isinstance(req, dict):
                return self.send_json({'error': 'expected a JSON object'}, 400)
            if p in ('/internal/compute/yield', '/internal/compute/resume'):
                if self.client_address[0] not in ('127.0.0.1', '::1') or not self.local_control_request():
                    return self.send_json({'error': 'compute broker calls are loopback only'}, 403)
                status, response = compute_call(p.rsplit('/', 1)[1], req)
                return self.send_json(response, status)
            if p in ('/admin/load', '/admin/unload', '/admin/context-test', '/admin/quality-test', '/admin/cancel', '/admin/stop'):
                if not self.local_control_request() or (p != '/admin/stop' and self.headers.get_content_type() != 'application/json'):
                    return self.send_json({'error': 'workbench actions require a local JSON request'}, 403)
                if p != '/admin/stop':
                    if p == '/admin/cancel':
                        status, response = workbench.cancel_test()
                    else:
                        status, response = workbench.start(p.removeprefix('/admin/'), req)
                    return self.send_json(response, status)
            if p == '/admin/stop':
                force = bool(req.get('force', False))
                with child.cv:
                    if not force:
                        reason = child._unload_protection_reason_locked()
                        if reason:
                            return self.send_json({'error': reason, 'stopped': False}, 409)
                    holder = child.holder_now()
                    if child.proc:
                        child._note_off('stopped by POST /admin/stop; loads again on the next chat' if holder is None
                                        else f'stopped by POST /admin/stop for {holder.holder}')
                        child.stop()
                if holder is not None:
                    child.park(str(holder), holder.holder, 'local', pid=holder.pid)
                workbench.invalidate_concurrency_cache()
                return self.send_json({'stopped': True})
            if p == '/api/show':
                cid = (req.get('model') or req.get('name') or '').split(':')[0]
                c = checkpoints().get(cid)
                if not c:
                    return self.send_json({'error': f'model {cid} not found'}, 404)
                ctx = c.get('context', CTX)
                return self.send_json({'capabilities': ['completion', 'tools', 'thinking'], 'details': ollama_model(c)['details'],
                                       'model_info': {'general.architecture': 'qwen4', 'qwen4.context_length': ctx},
                                       'parameters': f'num_ctx {ctx}', 'modelfile': '', 'template': ''})
            if not p.startswith('/v1/'):
                return self.send_json({'error': 'not found'}, 404)
            cid = (req.get('model') or 'qwen4-jonslatest').split(':')[0]
            track_inference = p in ('/v1/chat/completions', '/v1/completions')
            timing = ChatTiming(req.get('reasoning_effort')) if track_inference else None
            req_id = f'{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}' if track_inference else None
            if timing and req_id:
                workbench.register_in_flight(req_id, cid, p, timing)
                telemetry_bridge.notify_live_change()
            err = child.acquire(cid, timing=timing)
            if err:
                log(err)
                if timing:
                    if 'outcome' not in timing.stats:
                        timing.fail('acquire_failed', err, kind='acquire')
                    stats = timing.finish()
                    stats['active_chats'] = child.active
                    workbench.correlate_chat_attempt(cid, stats, http_status=503)
                    workbench.record_chat(cid, stats)
                    event = telemetry_client.chat_timing_to_inference_event(
                        cid, stats, event_id=f'live-{req_id}', source=f"gateway-{stats.get('load') or 'error'}"
                    )
                    workbench.finish_in_flight(req_id, last_event=event)
                    telemetry_bridge.enqueue_inference(event)
                    log(f'chat timings {cid} {json.dumps(stats)}')
                return self.send_json({'error': {'message': err, 'type': 'unavailable'}}, 503)
            active_during_req = child.active
            proxy_status = 200
            try:
                proxy_status = self.proxy(p, body, timing)
            finally:
                guard_reason = child.stop_reason()
                child.release(is_chat=track_inference)
                if timing:
                    if guard_reason and not timing.completed and 'outcome' not in timing.stats:
                        timing.fail('guard_killed', guard_reason, kind='proxy')
                    stats = timing.finish()
                    stats['active_chats'] = active_during_req
                    workbench.correlate_chat_attempt(cid, stats, http_status=proxy_status)
                    if p == '/v1/chat/completions' or stats.get('outcome') != 'completed':
                        workbench.record_chat(cid, stats)
                    event = telemetry_client.chat_timing_to_inference_event(
                        cid, stats, event_id=f'live-{req_id}', source=f"gateway-{stats.get('load') or 'chat'}"
                    )
                    workbench.finish_in_flight(req_id, last_event=event)
                    telemetry_bridge.enqueue_inference(event)
                    log(f'chat timings {cid} {json.dumps(stats)}')
                    try:
                        snap = slow_reads.check(stats, card_history)
                        if snap:
                            log(f'slow read: {stats.get("new_prompt_tokens")} tokens in {stats.get("prefill_s")} s; card snapshot {snap} (+60 s next)')
                    except Exception as exc:
                        log(f'slow read snapshot failed: {exc}')
        except ConfigError as exc:
            log(f'config error on POST {self.path}: {exc}')
            self.send_json({'error': {'message': str(exc), 'type': 'config_error'}}, 500)
        except Exception as exc:
            log(f'unhandled error on POST {self.path}: {traceback.format_exc()}')
            self.send_json({'error': {'message': str(exc), 'type': 'internal_error'}}, 500)

    def cancel_on_disconnect(self, upstream, finished, disconnected):
        while not finished.is_set():
            try:
                readable, _, _ = select.select([self.connection], [], [], 0.2)
                if not readable:
                    continue
                if self.connection.recv(1, socket.MSG_PEEK):
                    return
            except OSError:
                pass
            if not finished.is_set():
                disconnected.set()
                try:
                    upstream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            return

    def proxy(self, path, body, timing):
        conn = http.client.HTTPConnection('127.0.0.1', CHILD, timeout=3600)
        finished = threading.Event()
        disconnected = threading.Event()
        headers_sent = False
        upstream = None
        http_status = 200
        try:
            conn.request('POST', path, body=body, headers={'Content-Type': 'application/json'})
            if conn.sock is not None:
                upstream = conn.sock.dup()
                threading.Thread(target=self.cancel_on_disconnect, args=(upstream, finished, disconnected), daemon=True).start()
            with conn.getresponse() as response:
                http_status = int(response.status)
                self.send_response(response.status)
                for key, value in response.getheaders():
                    if key.lower() not in ('content-length', 'transfer-encoding', 'connection'):
                        self.send_header(key, value)
                self.send_header('Transfer-Encoding', 'chunked')
                headers_sent = True
                self.end_headers()
                is_event_stream = response.headers.get('Content-Type', '').startswith('text/event-stream')
                json_buf = bytearray() if (timing and not is_event_stream) else None
                while not disconnected.is_set():
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    if timing and is_event_stream:
                        timing.feed(chunk)
                    elif json_buf is not None and len(json_buf) + len(chunk) <= 2 * 1024 * 1024:
                        json_buf.extend(chunk)
                    self.wfile.write(b'%x\r\n%s\r\n' % (len(chunk), chunk))
                    self.wfile.flush()
                if json_buf is not None and not disconnected.is_set():
                    if http_status < 400:
                        timing.feed_json(bytes(json_buf))
                    elif timing and 'outcome' not in timing.stats:
                        snippet = bytes(json_buf).decode('utf-8', errors='replace')[:240]
                        timing.fail('proxy_error', f'upstream HTTP {http_status}: {snippet}', kind='proxy')
                if timing and http_status >= 400 and 'outcome' not in timing.stats:
                    timing.fail('proxy_error', f'upstream HTTP {http_status}', kind='proxy')
                if not disconnected.is_set():
                    self.wfile.write(b'0\r\n\r\n')
        except (OSError, http.client.HTTPException) as error:
            self.close_connection = True
            if timing and timing.completed:
                pass  # client closed socket after receiving [DONE]; keep the upstream 200 status
            else:
                http_status = 502
                if timing:
                    guard_reason = child.stop_reason()
                    if guard_reason:
                        timing.fail('guard_killed', guard_reason, kind='proxy')
                    else:
                        timing.fail('proxy_error', str(error), kind='proxy')
                if not disconnected.is_set() and not headers_sent:
                    self.send_json({'error': {'message': str(error), 'type': 'unavailable'}}, 502)
        finally:
            finished.set()
            if disconnected.is_set():
                self.close_connection = True
                if not timing or not timing.completed:
                    http_status = 499
                    if timing and 'outcome' not in timing.stats:
                        timing.fail('client_disconnected', f'client disconnected during {path}', kind='proxy')
                    log(f'client disconnected during {path}')
            if upstream is not None:
                upstream.close()
            conn.close()
        return http_status

class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != 'nt'

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class DashboardRedirect(DashboardHandler):
    def log_message(self, fmt, *args):
        log('dashboard redirect ' + (fmt % args))

    def do_GET(self):
        if self.path.split('?')[0] in ('/status.json', '/events', '/log'):
            return super().do_GET()
        self.send_response(307)
        self.send_header('Location', f'http://127.0.0.1:{PORT}/dashboard')
        self.send_header('Content-Length', '0')
        self.end_headers()


def disk_priorities(pids=()) -> dict:
    """{'gateway': n, 'engine': n}: the disk (I/O) priority of this process and of the lowest of `pids` that is an engine
    (0 very low, 1 low, 2 normal; None when unknown or no engine)"""
    out = {'gateway': None, 'engine': None}
    if os.name != 'nt':
        return out
    try:
        import ctypes
        from ctypes import wintypes
        nt, k32 = ctypes.WinDLL('ntdll'), ctypes.WinDLL('kernel32')
        k32.OpenProcess.restype = wintypes.HANDLE

        def of(handle):
            v, r = ctypes.c_ulong(0), ctypes.c_ulong(0)
            return v.value if nt.NtQueryInformationProcess(handle, 33, ctypes.byref(v), 4, ctypes.byref(r)) == 0 else None
        out['gateway'] = of(ctypes.c_void_p(-1))
        for pid in pids:
            try:
                if not psutil.Process(pid).name().lower().startswith('strata-poly'):
                    continue
            except psutil.Error:
                continue
            h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
            if h:
                v = of(wintypes.HANDLE(h))
                k32.CloseHandle(wintypes.HANDLE(h))
                if v is not None:
                    out['engine'] = v if out['engine'] is None else min(out['engine'], v)
    except Exception:
        pass
    return out


def low_disk_note(pr: dict) -> str:
    """a shout for the load line when the gateway or its engine reads below Normal disk priority (a re-created
    scheduled task, a launcher in background mode): a cold PLE table then took 20-34 s instead of ~1.8 s"""
    low = {k: v for k, v in pr.items() if v is not None and v < 2}
    if not low:
        return ''
    return ('; DISK PRIORITY BELOW NORMAL: ' + ', '.join(f'{k} {v}' for k, v in low.items())
            + ' (cold model reads 10-30x slower; LOG 2026-12-09 6:35 AM)')


def normal_disk_priority():
    """The gateway's disk (I/O) priority back to Normal, before it starts anything: Task Scheduler starts it at Low (task
    priority 7), and the engine inherits that, so every page it faults in goes to the drive as a low-priority read. A
    cold 15K first chat's PLE layer (94K random pages of the 21.8 GB table) waited 20.4-33.6 s at Low against ~1 s at
    Normal (bench/ple_cold_fetch.cpp: 12.9-29.5 s vs 0.45-1.0 s, 2026-12-09). CPU priority stays below normal."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        nt = ctypes.WinDLL('ntdll')
        now, ret, want = ctypes.c_ulong(2), ctypes.c_ulong(0), ctypes.c_ulong(2)
        nt.NtQueryInformationProcess(ctypes.c_void_p(-1), 33, ctypes.byref(now), 4, ctypes.byref(ret))
        if now.value >= 2:
            return
        st = nt.NtSetInformationProcess(ctypes.c_void_p(-1), 33, ctypes.byref(want), 4)
        log(f'disk priority {now.value} -> 2 (normal) for the gateway and the engines it starts'
            + ('' if st == 0 else f': refused ({st & 0xffffffff:#x})'))
    except Exception as e:
        log(f'disk priority: {e}')


def main():
    os.makedirs(LOGDIR, exist_ok=True)
    normal_disk_priority()
    # Fail fast on schema typos (e.g. engine_args vs args) before opening sockets
    load_and_validate_config(CONFIG, root=ROOT)
    redirect = None
    with Server(('127.0.0.1', PORT), Handler) as server:
        if LEGACY_DASHBOARD_PORT:
            try:
                redirect = Server(('127.0.0.1', LEGACY_DASHBOARD_PORT), DashboardRedirect)
            except OSError as error:
                log(f'dashboard redirect on {LEGACY_DASHBOARD_PORT} unavailable: {error}')
            else:
                threading.Thread(target=redirect.serve_forever, daemon=True).start()
        threading.Thread(target=child.reaper, daemon=True).start()
        def boot():
            child.register_with_broker()
            child.prewarm_loaded()
        threading.Thread(target=boot, daemon=True).start()
        start_collectors()
        telemetry_bridge.start()
        log(f'gateway on 127.0.0.1:{PORT}, checkpoints: {", ".join(checkpoints())}')
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            telemetry_bridge.stop()
            if redirect is not None:
                redirect.shutdown()
                redirect.server_close()
            child.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
