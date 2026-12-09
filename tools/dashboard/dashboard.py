"""Telemetry and HTML routes for the Qwen4 gateway workbench.
No LLM in the loop. Background collectors (idle priority) monitor the RTX 3070 PC,
live Colab sessions, VPS active jobs/processes/logs, STATE.md live state, PolyStrata
git branches/commits, checkpoints, GGUFs, and logs, pushing live deltas over
Server-Sent Events (/events) and serving /status.json + /log.
"""
import csv, datetime, json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from types import SimpleNamespace

import psutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
COLAB = os.path.join(ROOT, 'tools', 'venv', 'Scripts', 'colab.exe')
CACHE = os.path.join(ROOT, 'bench', 'dashboard')
LOGS_DIR = os.path.join(ROOT, 'bench', 'logs')
STATE_MD_PATH = os.path.join(ROOT, 'STATE.md')
POLYSTRATA_DIR = os.path.join(ROOT, 'research', 'external', 'PolyStrata')
COLAB_USAGE_CSV = os.path.join(ROOT, 'colab', 'usage.csv')
os.makedirs(CACHE, exist_ok=True)
NOWIN = 0x08000000 if os.name == 'nt' else 0
sys.path.insert(0, os.path.join(ROOT, 'tools', 'qwen4-gateway'))
import engine_guard as _engine_guard  # noqa: E402

_NUM_RE = re.compile(r'\d+(?:\.\d+)?')
_IDLE_OWNER_RE = re.compile(r'^(?:free(?:\b.*)?|idle(?:\b.*)?|done(?:\b.*)?|built|none|unclaimed|—|-+)$', re.I)

state = {
    'pc': {},
    'colab': {},
    'vps': {},
    'project': {},
    'live_state': {},
    'updated': {},
    'updated_ts': {},
    'seq': 0,
}
lock = threading.Lock()
cond = threading.Condition(lock)


def run(cmd, timeout=60, input_text=None):
    try:
        r = subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            creationflags=NOWIN,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
        )
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f'!! timed out after {timeout}s'
    except Exception as e:
        return f'!! {e}'


def _read_text(path, max_tail=None):
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            txt = f.read()
        return txt[-max_tail:] if max_tail is not None else txt
    except OSError:
        return ''


def _atomic_write_json(path, obj):
    tmp = f'{path}.tmp.{os.getpid()}.{threading.get_ident()}'
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def put(key, value):
    with cond:
        state[key] = value
        state['updated'][key] = time.strftime('%H:%M:%S')
        state['updated_ts'][key] = round(time.time(), 1)
        state['seq'] += 1
        cond.notify_all()


def tail(path, n=30):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - min(size, max(8192, n * 240))))
            return [l[:240] for l in f.read().decode('utf-8', 'replace').splitlines()[-n:]]
    except OSError:
        return []


def kld_lines(text, source):
    out = []
    if not isinstance(text, str):
        return out
    for line in text.splitlines():
        p = line.split()
        nums = [x for x in p[1:] if _NUM_RE.fullmatch(x)]
        if len(p) >= 2 and nums:
            try:
                kld_val = float(nums[0])
            except ValueError:
                continue
            top = None
            m = re.search(r'same-top\s+(\d+(?:\.\d+)?)', line)
            if m:
                top = float(m.group(1))
            elif len(nums) >= 2:
                try:
                    second = float(nums[1])
                    if 50 < second <= 100:
                        top = second
                except ValueError:
                    pass
            out.append({'label': p[0], 'kld': kld_val, 'top': top, 'source': source})
    return out


def parse_runs(results_path):
    runs = []
    if not os.path.exists(results_path):
        return runs
    try:
        fh = open(results_path, encoding='utf-8', errors='replace')
    except OSError:
        return runs
    with fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not isinstance(r, dict) or r.get('chat_timing'):
                continue
            cmd = r.get('cmd')
            if not isinstance(cmd, list):
                cmd = []
            def arg_last(flag):
                vals = [cmd[j + 1] for j, x in enumerate(cmd[:-1]) if x == flag]
                return vals[-1] if vals else None
            ctx_s = arg_last('-c')
            ctk = arg_last('-ctk')
            ctv = arg_last('-ctv')
            spec = arg_last('--spec-type')
            bin_name = os.path.basename(os.path.dirname(str(cmd[0]))) if cmd else None
            kv = f'{ctk}/{ctv}' if ctk and ctv and ctk != ctv else (ctk or ctv or None)
            timings = r.get('timings') if isinstance(r.get('timings'), dict) else {}
            runs.append({
                'n': i,
                'label': r.get('label'),
                'model': r.get('model'),
                'tps': r.get('micro_decode_tps'),
                'code': r.get('code_tps'),
                'prose': r.get('prose_tps'),
                'edit': r.get('edit_tps'),
                'prefill': r.get('micro_prefill_tps'),
                'accept': r.get('micro_draft_accept_pct'),
                'edit_accept': r.get('edit_draft_accept_pct'),
                'load_s': r.get('load_s'),
                'vram': r.get('vram_used_mib'),
                'ctx': int(ctx_s) if isinstance(ctx_s, str) and ctx_s.isdigit() else (ctx_s if isinstance(ctx_s, int) else None),
                'kv': kv,
                'spec': spec,
                'bin': bin_name,
                'ts': r.get('ts'),
                'context_probes': r.get('context_probes'),
                'eval': r.get('eval'),
                'prefill_diagnostic': {
                    'tokens': r['input_tokens'],
                    'prefill_ms': timings.get('prompt_ms', r.get('prefill_ms')),
                    'first_answer_s': r.get('first_answer_s'),
                    'correct': r.get('correct'),
                    'error': r.get('error'),
                } if 'input_tokens' in r else None,
            })
    return runs


# ---------- PC: every 4 s (runs parsed only when results.jsonl changes) ----------
def pc_loop():
    results_path = os.path.join(ROOT, 'bench', 'results.jsonl')
    last_mtime = -1.0
    runs_cache = []
    while True:
        try:
            gpu_out = run(['nvidia-smi',
                           '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.current.graphics,fan.speed',
                           '--format=csv,noheader,nounits'], 10).strip()
            gpu_raw = gpu_out.splitlines()[0].split(', ') if gpu_out and not gpu_out.startswith('!!') else []
            vm = psutil.virtual_memory()
            ram = {'used_gb': round(vm.used / 1e9, 1), 'total_gb': round(vm.total / 1e9, 1), 'pct': round(vm.percent, 1)}

            try:
                mt = os.path.getmtime(results_path)
                if mt != last_mtime:
                    runs_cache = parse_runs(results_path)
                    last_mtime = mt
            except OSError:
                pass

            procs = []
            for p in psutil.process_iter(['name', 'cmdline', 'create_time', 'memory_info']):
                try:
                    n = (p.info['name'] or '').lower()
                    cl = ' '.join(p.info['cmdline'] or [])
                    if 'colab' in cl or 'dashboard' in cl:
                        continue
                    if (
                        n.startswith(('llama-', 'strata-poly', 'nvcc', 'cl.exe', 'ninja', 'cmake', 'sccache'))
                        or (n.startswith('python') and re.search(r'bench[\\/]|gateway\.py|research[\\/]|build_poly\.py|poly_bench\.py', cl))
                    ):
                        ram_mb = round((p.info['memory_info'].rss if p.info.get('memory_info') else 0) / 1048576)
                        create_time = p.info.get('create_time') or time.time()
                        procs.append({'name': n, 'cmd': cl[-200:], 'age_s': max(0, int(time.time() - create_time)), 'ram_mb': ram_mb})
                except Exception:
                    pass
            # other programs on the 3070, measured (per-process GPU load and VRAM), not matched by name; this process and
            # the engine it runs (the gateway) are ours
            games = []
            for _, pid, _detail in _engine_guard.card_users(_engine_guard.own_tree(SimpleNamespace(pid=os.getpid()))):
                try:
                    games.append(psutil.Process(pid).name())
                except Exception:
                    pass

            kld_f = os.path.join(ROOT, 'bench', 'kld', 'results.txt')
            kld = kld_lines(_read_text(kld_f), 'pc') if os.path.exists(kld_f) else []

            recent_logs = []
            if os.path.isdir(LOGS_DIR):
                log_entries = []
                try:
                    names = os.listdir(LOGS_DIR)
                except OSError:
                    names = []
                now = time.time()
                for x in names:
                    if not x.endswith(('.log', '.txt')):
                        continue
                    lp = os.path.join(LOGS_DIR, x)
                    try:
                        st = os.stat(lp)
                        log_entries.append((st.st_mtime, x, st.st_size))
                    except OSError:
                        continue
                log_entries.sort(reverse=True)
                recent_logs = [
                    {'name': name, 'kb': round(size / 1024, 1), 'age_s': max(0, int(now - mtime))}
                    for mtime, name, size in log_entries[:14]
                ]
            active_logs = [x for x in recent_logs if not x['name'].startswith('gateway')]
            latest_log = None
            if active_logs:
                lp = os.path.join(LOGS_DIR, active_logs[0]['name'])
                latest_log = {'name': active_logs[0]['name'], 'age_s': active_logs[0]['age_s'], 'lines': tail(lp, 10)}

            put('pc', {
                'gpu': gpu_raw,
                'ram': ram,
                'runs': runs_cache,
                'procs': procs,
                'games': games,
                'kld': kld,
                'latest_log': latest_log,
                'recent_logs': recent_logs,
            })
        except Exception as exc:
            put('pc', {'error': str(exc)[:200], 'runs': runs_cache})
        time.sleep(4)


# ---------- STATE.md parser (single live source of truth) ----------
def _strip_md(text):
    if not isinstance(text, str):
        return ''
    s = re.sub(r'`([^`\n]+)`', r'\1', text)
    s = re.sub(r'\*\*([^*\n]+?)\*\*', r'\1', s)
    s = re.sub(r'(?<![.\w])\*([^*\s][^*\n]*?)\*(?!\w)', r'\1', s)
    return re.sub(r'\s+', ' ', s).strip()


def _split_title_detail(clean_text):
    if ':' in clean_text:
        head, rest = clean_text.split(':', 1)
        head = head.strip()
        rest = rest.strip()
        if head and rest:
            return head, rest
    return clean_text, ''


def _map_active_col(header_text):
    h = _strip_md(header_text).lower()
    if 'area' in h or 'resource' in h:
        return 'area'
    if 'owner' in h or 'thread' in h:
        return 'owner'
    if 'doing' in h or 'status' in h or 'task' in h:
        return 'doing'
    if 'file' in h or 'session' in h:
        return 'files'
    if 'updated' in h or 'time' in h:
        return 'updated'
    return re.sub(r'[^a-z0-9]+', '_', h).strip('_') or 'col'


def parse_state_md(text):
    """Parse STATE.md into structured latest, active_now, recent_landed, and open_queue."""
    res = {
        'updated': None,
        'latest': {'alias': None, 'items': []},
        'active_now': [],
        'recent_landed': [],
        'open_queue': [],
    }
    if not isinstance(text, str) or not text.strip():
        return res

    upd_m = re.search(r'^\*?Updated:\s*([^|\n*]+)', text, re.M)
    if upd_m:
        res['updated'] = upd_m.group(1).strip()

    sections = []
    cur_heading = None
    cur_lines = []
    for line in text.splitlines():
        hm = re.match(r'^##\s+(.+?)\s*$', line)
        if hm:
            if cur_heading is not None:
                sections.append((cur_heading, cur_lines))
            cur_heading = hm.group(1).strip()
            cur_lines = []
        elif cur_heading is not None:
            cur_lines.append(line)
    if cur_heading is not None:
        sections.append((cur_heading, cur_lines))

    for heading, lines in sections:
        low = heading.lower()
        if low.startswith('latest'):
            alias_m = re.search(r'\(([^)]+)\)', heading)
            if alias_m:
                res['latest']['alias'] = _strip_md(alias_m.group(1))
            for line in lines:
                bm = re.match(r'^\s*[-*]\s+(.+)$', line)
                if not bm:
                    continue
                clean = _strip_md(bm.group(1))
                label, val = _split_title_detail(clean)
                res['latest']['items'].append({'label': label, 'value': val or clean})
                key = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')
                if key:
                    res['latest'][key] = val or clean
                    if key.startswith('measured'):
                        res['latest']['measured'] = val or clean
        elif low.startswith('active now'):
            table_rows = []
            for line in lines:
                stripped = line.strip()
                if stripped.startswith('|') and stripped.endswith('|'):
                    cells = [c.strip() for c in stripped.strip('|').split('|')]
                    table_rows.append(cells)
            if len(table_rows) >= 2:
                headers = [_map_active_col(c) for c in table_rows[0]]
                for row in table_rows[1:]:
                    # Skip markdown separator row (|---|---|...)
                    if all(re.fullmatch(r':?-{2,}:?', c.replace(' ', '')) for c in row if c):
                        continue
                    item = {}
                    for idx, col in enumerate(headers):
                        item[col] = _strip_md(row[idx]) if idx < len(row) else ''
                    owner = item.get('owner', '')
                    item['is_idle'] = bool(_IDLE_OWNER_RE.match(owner))
                    res['active_now'].append(item)
        elif low.startswith(('recent landed', 'key verified milestones', 'milestones')):
            for line in lines:
                bm = re.match(r'^\s*[-*]\s+(.+)$', line)
                if not bm:
                    continue
                clean = _strip_md(bm.group(1))
                title, detail = _split_title_detail(clean)
                res['recent_landed'].append({'title': title, 'detail': detail, 'text': clean})
        elif low.startswith('open'):
            for line in lines:
                om = re.match(r'^\s*(\d+)\.\s+(.+)$', line)
                if om:
                    rank = int(om.group(1))
                    raw = om.group(2)
                else:
                    bm = re.match(r'^\s*[-*]\s+(.+)$', line)
                    if not bm:
                        continue
                    rank = len(res['open_queue']) + 1
                    raw = bm.group(1)
                clean = _strip_md(raw)
                title, detail = _split_title_detail(clean)
                res['open_queue'].append({'rank': rank, 'title': title, 'detail': detail, 'text': clean})
    return res


def load_state_md(path=None):
    target = path or STATE_MD_PATH
    if not os.path.isfile(target):
        return parse_state_md('')
    return parse_state_md(_read_text(target))


# ---------- Colab: every 60 s (dynamic sessions + active_job.json) ----------
def parse_colab_output(usage_text, sessions_text):
    bal = re.search(r'balance:\s*(\d+(?:\.\d+)?)', usage_text or '')
    rate = re.search(r'rate:\s*(\d+(?:\.\d+)?)', usage_text or '')
    sessions = re.findall(r'^\[(\S+)\].*Hardware:\s*(\S+)', sessions_text or '', re.M)
    return {
        'balance': float(bal.group(1)) if bal else None,
        'rate': float(rate.group(1)) if rate else None,
        'sessions': sessions,
    }


def load_colab_cu_history(csv_path=None, max_points=120):
    path = csv_path or COLAB_USAGE_CSV
    out = []
    if not os.path.isfile(path):
        return out
    try:
        with open(path, encoding='utf-8', errors='replace', newline='') as f:
            for row in csv.DictReader(f):
                utc = (row.get('utc') or '').strip()
                bal_s = (row.get('balance_cu') or '').strip()
                rate_s = (row.get('rate_cu_per_h') or '').strip()
                if not utc or not bal_s:
                    continue
                try:
                    dt = datetime.datetime.fromisoformat(utc.replace('Z', '+00:00'))
                    out.append({
                        't': round(dt.timestamp(), 1),
                        'balance': float(bal_s),
                        'rate': float(rate_s) if rate_s else None,
                    })
                except ValueError:
                    continue
    except OSError:
        return out
    return out[-max_points:]


def collect_colab_status(tail_lines=15, timeout=25):
    """Collect Colab CU balance/rate and inspect all live sessions dynamically."""
    parsed = {'balance': None, 'rate': None, 'sessions': []}
    errors = []

    try:
        from colab import cu as colab_cu, job as colab_job
    except Exception:
        colab_cu = None
        colab_job = None

    if os.path.isfile(COLAB):
        if colab_cu is not None:
            try:
                u = colab_cu.run('usage', timeout=min(20, timeout))
                s = colab_cu.run('sessions', timeout=min(20, timeout))
                parsed = parse_colab_output(u, s)
            except Exception as exc:
                errors.append(str(exc)[:160])
        else:
            u = run([COLAB, 'usage'], min(20, timeout))
            s = run([COLAB, 'sessions'], min(20, timeout))
            parsed = parse_colab_output(u, s)

    session_details = []
    active_job = None
    latest_log_name = None
    latest_log_tail = []
    gptq_layers = 0
    kld_found = []

    import concurrent.futures

    def _probe_colab_session(item):
        name, hw = item
        if colab_job is not None:
            try:
                st = colab_job.query_session_status(name, tail_lines=tail_lines, timeout=timeout)
            except Exception as exc:
                st = {'session': name, 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        else:
            st = {'session': name, 'ok': False, 'error': 'colab.job unavailable'}
        st['hardware'] = hw
        return name, hw, st

    probed = []
    if parsed['sessions']:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(parsed['sessions']))) as pool:
            probed = list(pool.map(_probe_colab_session, parsed['sessions']))

    for name, hw, st in probed:
        session_details.append(st)

        aj = st.get('active_job') if isinstance(st.get('active_job'), dict) else None
        if active_job is None and aj:
            active_job = {**aj, 'session': name, 'hardware': hw, 'alive': bool(st.get('alive'))}
        if not latest_log_tail and st.get('log_tail'):
            latest_log_name = f"{name}:{st.get('log_name') or 'log'}"
            latest_log_tail = list(st.get('log_tail') or [])

        tail_text = '\n'.join(st.get('log_tail') or [])
        m_layers = re.findall(r'layer\s+(\d+)\s+done', tail_text, re.I)
        if m_layers:
            gptq_layers = max(gptq_layers, max(int(x) for x in m_layers) + 1)
        kld_found.extend(kld_lines(tail_text, f'colab:{name}'))

    info = {
        **parsed,
        'hours_left': round(parsed['balance'] / parsed['rate'], 1)
        if parsed['balance'] is not None and parsed['rate'] and parsed['rate'] > 0 else None,
        'session_details': session_details,
        'active_job': active_job,
        'log_name': latest_log_name,
        'log_tail': latest_log_tail,
        'gptq_layers': gptq_layers,
        'gptq_pass': active_job.get('job_name') if active_job else None,
        'kld': kld_found,
        'sweep': [],
        'error': '; '.join(errors) if errors else None,
    }
    return info


def colab_loop():
    live_cu_samples = []
    last_keepalive_by_session = {}
    while True:
        try:
            info = collect_colab_status(tail_lines=15, timeout=25)
            # Keep active detached Colab VMs from being idle-reaped by Google Colab (~60-90 min kernel timeout)
            try:
                from colab import job as colab_job
                now_ka = time.time()
                for st in info.get('session_details') or []:
                    sname = st.get('session')
                    if sname and st.get('alive') and st.get('probe_transport') == 'file_api':
                        if (now_ka - last_keepalive_by_session.get(sname, 0.0)) >= 900.0:
                            last_keepalive_by_session[sname] = now_ka
                            colab_job._send_kernel_keepalive(sname, timeout=20)
            except Exception:
                pass
            hist = load_colab_cu_history()
            if info.get('balance') is not None:
                now_t = round(time.time(), 1)
                if not live_cu_samples or (now_t - live_cu_samples[-1]['t']) >= 55:
                    live_cu_samples.append({
                        't': now_t,
                        'balance': info['balance'],
                        'rate': info.get('rate'),
                    })
                    live_cu_samples = live_cu_samples[-120:]
            last_csv_t = hist[-1]['t'] if hist else 0
            combined = hist + [s for s in live_cu_samples if s['t'] > last_csv_t]
            info['cu_history'] = combined[-120:]
            put('colab', info)
        except Exception as exc:
            put('colab', {
                'balance': None,
                'rate': None,
                'sessions': [],
                'session_details': [],
                'cu_history': load_colab_cu_history(),
                'kld': [],
                'sweep': [],
                'error': str(exc)[:200],
            })
        time.sleep(30)


# ---------- VPS: one ssh call every 45 s (dynamic processes, logs, disk) ----------
VPS_REMOTE_PY = r"""
import json, os, shutil, subprocess, sys
from pathlib import Path

tail_n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
root = Path('/srv/qwen4')
res = {
    'root_exists': root.is_dir(),
    'active_job': None,
    'processes': [],
    'newest_log': None,
    'newest_log_tail': [],
    'logs': [],
    'disk_free_gb': None,
    'disk_total_gb': None,
    'models_gb': None,
    'loadavg': None,
    'ram_total_gb': None,
    'ram_avail_gb': None,
    'kld_text': '',
}

if root.is_dir():
    try:
        du = shutil.disk_usage(root)
        res['disk_free_gb'] = round(du.free / (1024**3), 2)
        res['disk_total_gb'] = round(du.total / (1024**3), 2)
    except OSError:
        pass

    aj = root / 'active_job.json'
    if aj.is_file():
        try:
            res['active_job'] = json.loads(aj.read_text(encoding='utf-8', errors='replace'))
        except Exception as exc:
            res['active_job'] = {'error': str(exc)}

    models_dir = root / 'models'
    if models_dir.is_dir():
        try:
            total_b = 0
            for dp, _, fns in os.walk(models_dir):
                for fn in fns:
                    try:
                        total_b += os.path.getsize(os.path.join(dp, fn))
                    except OSError:
                        pass
            res['models_gb'] = round(total_b / 1e9, 1)
        except OSError:
            pass

    logs_dir = root / 'logs'
    if logs_dir.is_dir():
        files = [p for p in logs_dir.iterdir() if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        res['logs'] = [
            {'name': p.name, 'bytes': p.stat().st_size, 'mtime': int(p.stat().st_mtime)}
            for p in files[:8]
        ]
        if files:
            newest = files[0]
            st = newest.stat()
            res['newest_log'] = {'name': newest.name, 'bytes': st.st_size, 'mtime': int(st.st_mtime)}
            try:
                lines = newest.read_text(encoding='utf-8', errors='replace').splitlines()
                res['newest_log_tail'] = [l[:240] for l in lines[-tail_n:]]
            except OSError:
                pass

    for rf in (root / 'results.txt', root / 'kld_results.txt'):
        if rf.is_file():
            try:
                res['kld_text'] += rf.read_text(encoding='utf-8', errors='replace')[-20000:] + '\n'
            except OSError:
                pass

try:
    la = Path('/proc/loadavg').read_text().split()[:3]
    res['loadavg'] = [float(x) for x in la]
except Exception:
    pass

try:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemTotal:'):
            res['ram_total_gb'] = round(int(line.split()[1]) / (1024**2), 1)
        elif line.startswith('MemAvailable:'):
            res['ram_avail_gb'] = round(int(line.split()[1]) / (1024**2), 1)
except Exception:
    pass

try:
    ps = subprocess.run(['ps', '-eo', 'pid,pcpu,pmem,etime,args'], capture_output=True, text=True, timeout=5)
    keywords = ('llama-', 'job_obl', 'strip_ple_shard', 'hf download', 'huggingface', 'curl')
    my_pid = str(os.getpid())
    for line in ps.stdout.splitlines()[1:]:
        low = line.lower()
        if any(k in low for k in keywords) and my_pid not in line.split()[:1]:
            parts = line.split(None, 4)
            if len(parts) == 5:
                res['processes'].append({
                    'pid': int(parts[0]) if parts[0].isdigit() else parts[0],
                    'cpu': parts[1],
                    'mem': parts[2],
                    'etime': parts[3],
                    'cmd': parts[4][:180],
                })
except Exception:
    pass

print('VPS_JSON:' + json.dumps(res))
"""


def parse_vps_output(out):
    raw = (out or '').strip()
    data = None
    if raw and not raw.startswith('!!'):
        for line in reversed(raw.splitlines()):
            if 'VPS_JSON:' in line:
                try:
                    data = json.loads(line.split('VPS_JSON:', 1)[1].strip())
                    break
                except Exception:
                    pass
        if data is None:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None

    if not isinstance(data, dict):
        return {
            'reachable': False,
            'active_job': None,
            'processes': [],
            'newest_log': None,
            'newest_log_tail': [],
            'logs': [],
            'disk_free_gb': None,
            'disk_total_gb': None,
            'models_gb': None,
            'loadavg': None,
            'ram_total_gb': None,
            'ram_avail_gb': None,
            'results': [],
            'log': [],
            'step': '',
            'load': [],
            'error': (raw or 'empty VPS response')[:200],
        }

    loadavg = data.get('loadavg') if isinstance(data.get('loadavg'), list) else None
    ram_tot = data.get('ram_total_gb')
    ram_avail = data.get('ram_avail_gb')
    load_lines = []
    if loadavg and len(loadavg) >= 3:
        load_lines.append(f'{loadavg[0]:.2f} {loadavg[1]:.2f} {loadavg[2]:.2f}')
    else:
        load_lines.append('')
    if ram_tot is not None or ram_avail is not None:
        load_lines.append(f'{ram_tot if ram_tot is not None else ""} {ram_avail if ram_avail is not None else ""}'.strip())

    newest_log = data.get('newest_log') if isinstance(data.get('newest_log'), dict) else None
    log_tail = list(data.get('newest_log_tail') or [])
    kld_res = kld_lines(data.get('kld_text') or '', 'vps')

    return {
        'reachable': True,
        'root_exists': bool(data.get('root_exists', True)),
        'active_job': data.get('active_job'),
        'processes': list(data.get('processes') or []),
        'newest_log': newest_log,
        'newest_log_tail': log_tail,
        'logs': list(data.get('logs') or []),
        'disk_free_gb': data.get('disk_free_gb'),
        'disk_total_gb': data.get('disk_total_gb'),
        'models_gb': data.get('models_gb'),
        'loadavg': loadavg,
        'ram_total_gb': ram_tot,
        'ram_avail_gb': ram_avail,
        'results': kld_res,
        'log': log_tail,
        'step': newest_log.get('name', '') if newest_log else '',
        'load': load_lines,
        'error': None,
    }


def vps_loop():
    while True:
        try:
            out = run([
                'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2',
                'qwen4', 'python3', '-', '12',
            ], 35, input_text=VPS_REMOTE_PY)
            put('vps', parse_vps_output(out))
        except Exception as exc:
            put('vps', parse_vps_output(f'!! {exc}'))
        time.sleep(45)


# ---------- Project metadata, STATE.md, checkpoints, PolyStrata git, GGUFs ----------
GGUF_PY = os.path.join(ROOT, 'src', 'llama.cpp-59b716523', 'gguf-py')
MODEL_CACHE_FILE = os.path.join(CACHE, 'models_cache.json')
try:
    if os.path.exists(MODEL_CACHE_FILE):
        with open(MODEL_CACHE_FILE, encoding='utf-8') as _mf:
            model_cache = json.load(_mf)
        if not isinstance(model_cache, dict):
            model_cache = {}
    else:
        model_cache = {}
except Exception:
    model_cache = {}


def collect_polystrata_git(repo_dir=None):
    target = repo_dir or POLYSTRATA_DIR
    rel_repo = os.path.relpath(target, ROOT).replace('\\', '/') if target.startswith(ROOT) else target
    if not os.path.isdir(target):
        return {'repo': rel_repo, 'branches': [], 'commits': [], 'dirty_files': [], 'dirty_count': 0}

    b_out = run([
        'git', '-C', target, 'for-each-ref', '--sort=-committerdate',
        '--format=%(refname:short)|%(committerdate:iso8601)|%(subject)|%(HEAD)', 'refs/heads',
    ], 15)
    branches = []
    if not b_out.startswith('!!'):
        branches = [
            dict(zip(('name', 'date', 'subject', 'head'), l.split('|', 3)))
            for l in b_out.splitlines() if l.count('|') >= 3
        ]

    c_out = run([
        'git', '-C', target, 'log', '-n', '10', '--format=%h|%ci|%an|%s',
    ], 15)
    commits = []
    if not c_out.startswith('!!'):
        commits = [
            dict(zip(('sha', 'date', 'author', 'subject'), l.split('|', 3)))
            for l in c_out.splitlines() if l.count('|') >= 3
        ]

    s_out = run(['git', '-C', target, 'status', '--porcelain'], 15)
    dirty_files = []
    if not s_out.startswith('!!'):
        dirty_files = [l.strip() for l in s_out.splitlines() if l.strip()]

    return {
        'repo': rel_repo,
        'branches': branches,
        'commits': commits,
        'dirty_files': dirty_files[:30],
        'dirty_count': len(dirty_files),
    }


def gguf_summary(path):
    key = [os.path.getsize(path), round(os.path.getmtime(path), 3)]
    cached = model_cache.get(path)
    if cached and cached.get('key') == key:
        return cached['res']
    if GGUF_PY not in sys.path:
        sys.path.insert(0, GGUF_PY)
    import gguf
    r = gguf.GGUFReader(path)
    by_type, groups, n_w, n_b, e_w, e_b = {}, {}, 0, 0, 0, 0
    for t in r.tensors:
        ty = t.tensor_type.name
        nb = int(t.n_bytes)
        ne = int(t.n_elements)
        by_type[ty] = by_type.get(ty, 0) + nb
        n_w += ne
        n_b += nb
        if '_exps.' in t.name:
            e_w += ne
            e_b += nb
        m = re.match(r'blk\.(\d+)\.(.+)$', t.name)
        if m:
            groups.setdefault(m.group(2), {}).setdefault(ty, []).append(int(m.group(1)))
    def ranges(ls):
        ls = sorted(ls)
        out, s = [], ls[0]
        for a, b in zip(ls, ls[1:] + [None]):
            if b != a + 1:
                out.append(f'{s}-{a}' if a != s else f'{s}')
                s = b
        return ','.join(out)
    res = {
        'gb': round(os.path.getsize(path) / 1e9, 2),
        'tensors': len(r.tensors),
        'by_type_gb': {k: round(v / 1e9, 3) for k, v in sorted(by_type.items(), key=lambda x: -x[1])},
        'bpw': round(8 * n_b / max(n_w, 1), 3),
        'expert_bpw': round(8 * e_b / max(e_w, 1), 3) if e_w else None,
        'groups': {g: {ty: ranges(ls) for ty, ls in d.items()} for g, d in sorted(groups.items())},
    }
    model_cache[path] = {'key': key, 'res': res}
    _atomic_write_json(MODEL_CACHE_FILE, model_cache)
    return res


def collect_project_snapshot(models_latest=None, scan_models=False):
    info = {}

    # Live state parsed directly from STATE.md (zero manual drift)
    live_state = load_state_md()
    info['live_state'] = live_state
    info['latest'] = live_state['latest']
    info['active_now'] = live_state['active_now']
    info['recent_landed'] = live_state['recent_landed']
    info['open_queue'] = live_state['open_queue']

    try:
        with open(os.path.join(ROOT, 'research', 'dashboard_facts.json'), encoding='utf-8') as f:
            info['facts'] = json.load(f)
    except Exception as e:
        info['facts'] = {'error': str(e)}

    # Checkpoints from gateway
    cps = []
    cp_path = os.path.join(ROOT, 'tools', 'qwen4-gateway', 'checkpoints.json')
    if os.path.exists(cp_path):
        try:
            with open(cp_path, encoding='utf-8') as f:
                raw_cps = json.load(f).get('checkpoints', [])
            if isinstance(raw_cps, list):
                for c in raw_cps:
                    if not isinstance(c, dict):
                        continue
                    bin_ok = os.path.exists(os.path.join(ROOT, c.get('binary', '')))
                    mod_ok = os.path.exists(os.path.join(ROOT, c.get('model', '')))
                    cps.append({**c, 'installed': bin_ok and mod_ok})
        except Exception:
            pass
    info['checkpoints'] = cps

    # Cached GPTQ per-layer rows (if present)
    rows = []
    for pass_name, fname in (('pass 1 (damp 0.01)', 'colab_gptq.log'), ('pass 2 (damp 1.0)', 'colab_gptq2.log')):
        g = os.path.join(CACHE, fname)
        if not os.path.exists(g):
            continue
        for l in _read_text(g).splitlines():
            m = re.match(r'blk\.(\d+)\.ffn_(\w+)_exps\.weight (\w+).*?unsloth (\d+(?:\.\d+)?) -> ours (\d+(?:\.\d+)?) \(x(\d+(?:\.\d+)?)\)', l)
            if m:
                rows.append({'pass': pass_name, 'layer': int(m.group(1)), 'kind': m.group(2), 'type': m.group(3),
                             'unsloth': float(m.group(4)), 'ours': float(m.group(5)), 'ratio': float(m.group(6))})
    info['gptq_layers'] = rows

    # Latest membreak VRAM log
    mems = []
    if os.path.isdir(LOGS_DIR):
        try:
            for x in os.listdir(LOGS_DIR):
                if x.startswith('mem_') and x.endswith('.log'):
                    p = os.path.join(LOGS_DIR, x)
                    try:
                        mems.append((os.path.getmtime(p), p))
                    except OSError:
                        pass
        except OSError:
            pass
        mems.sort()
    vram = None
    if mems:
        txt = _read_text(mems[-1][1])
        parts = {}
        for kind, mib in re.findall(r'CUDA0 (\w+(?: \w+)?) buffer size =\s+(\d+(?:\.\d+)?) MiB', txt):
            parts[kind] = round(parts.get(kind, 0) + float(mib))
        c = re.search(r'MoE cache sized to (\d+)', txt)
        n_ctx = re.search(r'n_ctx_slot = (\d+)', txt)
        vram = {'log': os.path.basename(mems[-1][1]), 'parts_mib': parts, 'moe_cache_mib': int(c.group(1)) if c else None,
                'n_ctx': int(n_ctx.group(1)) if n_ctx else None, 'total_mib': 8192}
    info['vram'] = vram

    # Quality evals
    evals = []
    if os.path.isdir(LOGS_DIR):
        try:
            log_names = os.listdir(LOGS_DIR)
        except OSError:
            log_names = []
        for f in log_names:
            if f.startswith('eval_') and f.endswith('.json'):
                try:
                    with open(os.path.join(LOGS_DIR, f), encoding='utf-8') as ef:
                        e = json.load(ef)
                    if isinstance(e, dict):
                        evals.append({'label': f[5:-5], 'summary': {k: v for k, v in e.items() if isinstance(v, (int, float, str))}})
                except Exception:
                    pass
    info['evals'] = evals

    # PolyStrata git branches, recent commits, and dirty files
    git_info = collect_polystrata_git()
    info['repo'] = git_info['repo']
    info['branches'] = git_info['branches']
    info['commits'] = git_info['commits']
    info['dirty_files'] = git_info['dirty_files']
    info['dirty_count'] = git_info['dirty_count']
    info['models'] = list(models_latest or [])

    if scan_models:
        info['models'] = _scan_gguf_models()

    return info


def _scan_gguf_models():
    models = []
    models_dir = os.path.join(ROOT, 'models')
    if os.path.isdir(models_dir):
        for d, _, files in os.walk(models_dir):
            for f in files:
                if f.endswith('.gguf') and ('-00001-of-' in f or '-of-' not in f):
                    p = os.path.join(d, f)
                    try:
                        s = gguf_summary(p)
                        models.append({'path': os.path.relpath(p, ROOT).replace('\\', '/'), **s})
                    except Exception as e:
                        models.append({'path': os.path.relpath(p, ROOT).replace('\\', '/'), 'error': str(e)[:120]})
    return models


def project_loop():
    models_latest = []
    while True:
        try:
            info = collect_project_snapshot(models_latest=models_latest, scan_models=False)
            put('live_state', info['live_state'])
            put('project', info)

            models = _scan_gguf_models()
            models_latest = models
            info = dict(info, models=models)
            put('project', info)
        except Exception as exc:
            put('project', {'error': str(exc)[:200], 'models': models_latest})
        time.sleep(30)


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def telemetry(self):
        with lock:
            return {**state, 'updated': state['updated'].copy(), 'updated_ts': state['updated_ts'].copy()}

    def _send(self, code, ctype, body):
        try:
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            self.close_connection = True

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/events':
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'keep-alive')
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    with cond:
                        if state['seq'] == last_seq:
                            cond.wait(timeout=15.0)
                        cur_seq = state['seq']
                        payload = json.dumps(state) if cur_seq != last_seq else None
                    if payload is not None:
                        last_seq = cur_seq
                        self.wfile.write(f'data: {payload}\n\n'.encode('utf-8'))
                        self.wfile.flush()
                    else:
                        self.wfile.write(b': keepalive\n\n')
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
        elif parsed.path == '/status.json':
            body = json.dumps(self.telemetry()).encode('utf-8')
            self._send(200, 'application/json; charset=utf-8', body)
        elif parsed.path == '/log':
            qs = parse_qs(parsed.query)
            name = os.path.basename((qs.get('name') or [''])[0])
            try:
                n = min(max(int((qs.get('lines') or ['100'])[0]), 10), 400)
            except ValueError:
                self.send_error(400, 'lines must be an integer')
                return
            p = os.path.join(LOGS_DIR, name) if name else ''
            if name.endswith(('.log', '.txt', '.md')) and os.path.isfile(p):
                body = json.dumps({'name': name, 'lines': tail(p, n)}).encode('utf-8')
            else:
                body = json.dumps({'name': name, 'lines': [], 'error': 'not found'}).encode('utf-8')
            self._send(200, 'application/json; charset=utf-8', body)
        elif parsed.path in ('/dashboard', '/dashboard/'):
            try:
                with open(os.path.join(HERE, 'index.html'), 'rb') as page:
                    body = page.read()
            except OSError as exc:
                self._send(500, 'application/json; charset=utf-8',
                           json.dumps({'error': f'dashboard page unavailable: {exc}'}).encode('utf-8'))
                return
            self._send(200, 'text/html; charset=utf-8', body)
        else:
            self.send_error(404)


def start_collectors():
    for fn in (pc_loop, colab_loop, vps_loop, project_loop):
        threading.Thread(target=fn, daemon=True).start()
