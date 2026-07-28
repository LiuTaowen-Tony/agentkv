from __future__ import annotations

import atexit
import fnmatch
import fcntl
import hashlib
import json
import os
import random
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import dataclasses
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "experiment" / "runs"
SNAPSHOT_DIR_NAME = "code_snapshot"
SNAPSHOT_STORAGE_DIR = Path(os.environ.get("AGENTKV_CODE_SNAPSHOT_DIR", "/tmp/agentkv_code_snapshots"))
FLASHINFER_WORKSPACE_BASE = Path(
    os.environ.get("AGENTKV_FLASHINFER_WORKSPACE_BASE", "/tmp/agentkv_flashinfer_minisgl_profile")
)
RESERVATION_DIR = Path(os.environ.get("MINISGLANG_PORT_RESERVATION_DIR", "/tmp/agentkv_minisglang_ports"))
PORT_RANGE_START = 29000
PORT_RANGE_END = 39999


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: str  # HF repo id (e.g. "Qwen/Qwen3-8B"); resolved to a local snapshot if available.
    bfcl_model: str
    tau2_agent_llm: str


# Registry keyed by short name -> HF repo id. The engine accepts an HF repo id directly
# (auto-download). To reuse an existing local HF cache instead of downloading, set
# AGENTKV_MODEL_DIR to a HuggingFace cache dir that contains
# `hub/models--<Org>--<Name>/snapshots/<rev>` (see resolve_model_path below).
MODELS = {
    "qwen3-8b": ModelSpec(
        name="qwen3-8b",
        path="Qwen/Qwen3-8B",
        bfcl_model="qwen3-8b-minisglang-prompt",
        tau2_agent_llm="openai/qwen3-8b-minisglang",
    ),
    "qwen3-32b": ModelSpec(
        name="qwen3-32b",
        path="Qwen/Qwen3-32B",
        bfcl_model="qwen3-32b-minisglang-prompt",
        tau2_agent_llm="openai/qwen3-32b-minisglang",
    ),
}


def resolve_model_path(hf_repo: str) -> str:
    """Return a local snapshot dir for `hf_repo` if AGENTKV_MODEL_DIR points at an HF cache
    that already has it; otherwise return the HF repo id unchanged (engine will download)."""
    base = os.environ.get("AGENTKV_MODEL_DIR")
    if base:
        snaps = Path(base) / "hub" / ("models--" + hf_repo.replace("/", "--")) / "snapshots"
        if snaps.is_dir():
            revs = sorted(p for p in snaps.iterdir() if p.is_dir())
            if revs:
                return str(revs[-1])
    return hf_repo


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def slugify_name(value: str) -> str:
    chars = []
    previous_sep = False
    for char in value.lower():
        if char.isalnum():
            chars.append(char)
            previous_sep = False
        elif not previous_sep:
            chars.append("_")
            previous_sep = True
    return "".join(chars).strip("_") or "unnamed"


def auto_job_name(*parts: str) -> str:
    return "_".join([timestamp(), *(slugify_name(part) for part in parts)])


def model_spec(name: str) -> ModelSpec:
    try:
        spec = MODELS[name]
    except KeyError:
        raise RuntimeError(f"unknown model name: {name}. expected one of {sorted(MODELS)}")
    return dataclasses.replace(spec, path=resolve_model_path(spec.path))


def write_manifest(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def create_code_snapshot(run_dir: Path) -> Path:
    snapshot = _snapshot_storage_path(run_dir)
    link_path = run_dir / SNAPSHOT_DIR_NAME
    repo_snapshot = snapshot / "repo"
    metadata_dir = snapshot / "metadata"
    snapshot.mkdir(parents=True, exist_ok=True)
    _ensure_snapshot_link(link_path, snapshot)
    lock_path = snapshot / ".snapshot.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if repo_snapshot.exists():
            return repo_snapshot

        print(f"[snapshot] creating code snapshot: {repo_snapshot}")
        metadata_dir.mkdir(parents=True, exist_ok=True)
        git_info = _git_metadata()
        if git_info["dirty"]:
            raise RuntimeError(
                "refusing to create code snapshot from dirty git worktree; "
                "commit or stash changes before starting a run:\n"
                + git_info["status"]
            )
        write_manifest(metadata_dir / "git.json", git_info)
        (metadata_dir / "git_status.txt").write_text(git_info["status"], encoding="utf-8")
        (metadata_dir / "git_diff.patch").write_text(_git_output(["git", "diff", "HEAD", "--binary"]), encoding="utf-8")
        (metadata_dir / "git_untracked.txt").write_text(
            _git_output(["git", "ls-files", "--others", "--exclude-standard"]),
            encoding="utf-8",
        )

        copy_items = (
            (Path("experiment"), Path("experiment")),
            (Path("engine"), Path("engine")),
            (Path("gorilla/berkeley-function-call-leaderboard"), Path("gorilla/berkeley-function-call-leaderboard")),
            (Path("tau2-bench"), Path("tau2-bench")),
        )
        for src_rel, dst_rel in copy_items:
            src = ROOT / src_rel
            if src.exists():
                dst = repo_snapshot / dst_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, ignore=_snapshot_ignore)
    return repo_snapshot


def _snapshot_storage_path(run_dir: Path) -> Path:
    rel = run_dir.resolve().relative_to(RUNS_DIR.resolve())
    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:12]
    name = f"{slugify_name(str(rel))}_{digest}"
    return SNAPSHOT_STORAGE_DIR / name / SNAPSHOT_DIR_NAME


def _ensure_snapshot_link(link_path: Path, target: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        raise RuntimeError(f"refusing to replace non-symlink code snapshot path: {link_path}")
    link_path.symlink_to(target, target_is_directory=True)


def cleanup_code_snapshot(code_root: Path) -> None:
    if code_root.name != "repo" or code_root.parent.name != SNAPSHOT_DIR_NAME:
        raise RuntimeError(f"refusing to remove unexpected code snapshot path: {code_root}")
    if not code_root.exists():
        return
    print(f"[snapshot] removing code snapshot repo: {code_root}")
    shutil.rmtree(code_root)
    write_manifest(
        code_root.parent / "metadata" / "cleanup.json",
        {"repo_removed_at": timestamp(), "removed_path": str(code_root)},
    )


def _git_metadata() -> dict:
    commit = _git_output(["git", "rev-parse", "HEAD"]).strip()
    branch = _git_output(["git", "rev-parse", "--abbrev-ref", "HEAD"]).strip()
    status = _git_output(["git", "status", "--short"])
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status.strip()),
        "status": status,
        "recorded_at": timestamp(),
    }


def _git_output(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        return exc.output


def _snapshot_ignore(src: str, names: list[str]) -> set[str]:
    rel = Path(src).resolve().relative_to(ROOT)
    skipped: set[str] = set()
    for name in names:
        child = rel / name
        if name in {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}:
            skipped.add(name)
        elif name == "htmlcov":
            skipped.add(name)
        elif name in {".env", ".env.local"}:
            skipped.add(name)
        elif child in {
            Path("experiment/runs"),
            Path("experiment/saved_runs"),
            Path("tau2-bench/data"),
            Path("tau2-bench/web"),
        }:
            skipped.add(name)
        elif any(fnmatch.fnmatch(name, pattern) for pattern in ("*.pyc", "*.pyo", "*.log")):
            skipped.add(name)
    return skipped


def ensure_env_file() -> Path:
    env_file = ROOT / ".env"
    if not env_file.exists():
        raise RuntimeError(f"missing required env file: {env_file}")
    return env_file


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


class PortReservation:
    def __init__(self, port: int, path: Path):
        self.port = port
        self.path = path

    def release(self) -> None:
        self.path.unlink(missing_ok=True)


def allocate_port_pair(label: str) -> PortReservation:
    RESERVATION_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = RESERVATION_DIR / "lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _cleanup_stale_reservations()
        candidates = list(range(PORT_RANGE_START, PORT_RANGE_END, 2))
        start = random.randrange(len(candidates))
        for port in candidates[start:] + candidates[:start]:
            reserve_file = RESERVATION_DIR / f"{port}.reserve"
            if reserve_file.exists() or port_in_use(port) or port_in_use(port + 1):
                continue
            reserve_file.write_text(
                f"owner_pid={os.getpid()}\nlabel={label}\nport={port}\nreserved_at={timestamp()}\n"
            )
            return PortReservation(port, reserve_file)
    raise RuntimeError(f"no free mini-sglang port pair found in [{PORT_RANGE_START}, {PORT_RANGE_END}]")


def _cleanup_stale_reservations() -> None:
    for reserve_file in RESERVATION_DIR.glob("*.reserve"):
        pid = _read_reservation_owner(reserve_file)
        if pid <= 0 or not _pid_alive(pid):
            reserve_file.unlink(missing_ok=True)


def _read_reservation_owner(path: Path) -> int:
    try:
        for line in path.read_text().splitlines():
            if line.startswith("owner_pid="):
                return int(line.split("=", 1)[1])
    except OSError:
        pass
    except ValueError:
        pass
    return 0


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _stop_process_group(proc: subprocess.Popen, name: str) -> None:
    if proc.poll() is not None:
        return
    print(f"[{name}] stopping pid={proc.pid}")
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        print(f"[{name}] force stopping pid={proc.pid}")
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def run_logged(
    cmd: list[str],
    log_path: Path,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stall_timeout_s: float | None = None,
) -> int:
    """Run `cmd`, streaming its output to stdout and `log_path`.

    If `stall_timeout_s` is set, a watchdog kills the process group when no output has been
    produced for that long. This bounds hangs (e.g. a benchmark task that deadlocks and stops
    making progress) without capping the wall-clock time of a healthy, still-progressing run.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        last_output = [time.time()]
        stop_watchdog = threading.Event()

        def _watchdog() -> None:
            while not stop_watchdog.wait(30):
                if stall_timeout_s and (time.time() - last_output[0]) > stall_timeout_s:
                    msg = f"\n[run_logged] no output for {stall_timeout_s:.0f}s; killing (stalled)\n"
                    sys.stdout.write(msg)
                    log.write(msg)
                    log.flush()
                    _stop_process_group(proc, "workload")
                    return

        watchdog = None
        if stall_timeout_s:
            watchdog = threading.Thread(target=_watchdog, daemon=True)
            watchdog.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                last_output[0] = time.time()
                sys.stdout.write(line)
                log.write(line)
            return proc.wait()
        except BaseException:
            _stop_process_group(proc, "workload")
            raise
        finally:
            stop_watchdog.set()
            if watchdog is not None:
                watchdog.join(timeout=5)


_ACTIVE_SERVERS: set["MiniSGLangServer"] = set()
_ACTIVE_LOCK = threading.RLock()
_STOPPING_ALL = False


class MiniSGLangServer:
    def __init__(
        self,
        *,
        model_name: str,
        log_path: Path,
        code_root: Path | None = None,
        cuda_visible_devices: str | None = None,
        memory_ratio: str = "0.75",
        max_running_requests: str = "16",
        cuda_graph_max_bs: str = "16",
        max_seq_len: str = "40960",
        max_extend_tokens: str | None = None,
        page_size: str | None = None,
        attention_backend: str = "fi",
        eviction_plan: str = "none",
        compact_interval: str = "128",
        compact_after_prefill: bool = False,
        compact_before_park: bool = False,
        profile_compact: bool = False,
        compact_debug_artifacts: bool = False,
        compact_debug_dir: Path | None = None,
        eviction_trace: bool = False,
        eviction_trace_dir: Path | None = None,
    ):
        self.spec = model_spec(model_name)
        self.log_path = log_path
        self.code_root = code_root or ROOT
        self.cuda_visible_devices = cuda_visible_devices
        self.memory_ratio = memory_ratio
        self.max_running_requests = max_running_requests
        self.cuda_graph_max_bs = cuda_graph_max_bs
        self.max_seq_len = max_seq_len
        self.max_extend_tokens = max_extend_tokens or max_seq_len
        self.page_size = page_size
        self.attention_backend = attention_backend
        self.eviction_plan = eviction_plan
        self.compact_interval = compact_interval
        self.compact_after_prefill = compact_after_prefill
        self.compact_before_park = compact_before_park
        self.profile_compact = profile_compact
        self.compact_debug_artifacts = compact_debug_artifacts
        self.compact_debug_dir = compact_debug_dir or (log_path.parent / "compact_debug")
        self.eviction_trace = eviction_trace
        self.eviction_trace_dir = eviction_trace_dir or (log_path.parent / "eviction_trace")
        self.port: int | None = None
        self.proc: subprocess.Popen[str] | None = None
        self._reservation: PortReservation | None = None
        self._log_file = None

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise RuntimeError("mini-sglang server has not started")
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, max_attempts: int = 4) -> None:
        if self.proc is not None:
            return
        # On a busy host the allocated port can be grabbed by another process between the
        # availability check and the server's bind (a TOCTOU race that surfaces as
        # "[Errno 98] address already in use"). Retry with a freshly allocated port.
        last_err: BaseException | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                self._start_once()
                return
            except RuntimeError as err:
                last_err = err
                self.stop()  # idempotent: kills the proc, closes the log, frees the port
                if attempt < max_attempts:
                    print(
                        f"[minisglang] start attempt {attempt}/{max_attempts} failed "
                        f"({err}); retrying with a new port"
                    )
                    time.sleep(2)
        assert last_err is not None
        raise last_err

    def _start_once(self) -> None:
        self._reservation = allocate_port_pair(f"minisglang/{self.spec.name}")
        self.port = self._reservation.port
        if port_in_use(self.port) or port_in_use(self.port + 1):
            raise RuntimeError(f"port {self.port} or {self.port + 1} is already in use")

        env = os.environ.copy()
        env.setdefault("FLASHINFER_WORKSPACE_BASE", str(FLASHINFER_WORKSPACE_BASE))
        python_bin_dir = str(Path(sys.executable).resolve().parent)
        env["PATH"] = python_bin_dir + (":" + env["PATH"] if env.get("PATH") else "")
        if self.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        minisglang_repo = self.code_root / "engine"
        py_path = str(minisglang_repo / "python")
        env["PYTHONPATH"] = py_path + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "minisgl",
            "--model-path",
            self.spec.path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-running-requests",
            self.max_running_requests,
            "--cuda-graph-max-bs",
            self.cuda_graph_max_bs,
            "--max-seq-len-override",
            self.max_seq_len,
            "--max-extend-length",
            self.max_extend_tokens,
            "--memory-ratio",
            self.memory_ratio,
            "--attention-backend",
            self.attention_backend,
            "--eviction-plan",
            self.eviction_plan,
            "--compact-interval",
            self.compact_interval,
            "--compact-after-prefill" if self.compact_after_prefill else "--no-compact-after-prefill",
            "--compact-before-park" if self.compact_before_park else "--no-compact-before-park",
            "--compact-debug-dir",
            str(self.compact_debug_dir),
        ]
        if self.page_size is not None:
            cmd.extend(["--page-size", self.page_size])
        if self.profile_compact:
            cmd.append("--compact-debug-jsonl")
        if self.compact_debug_artifacts:
            cmd.append("--compact-debug")
        if self.eviction_trace:
            cmd.extend(["--eviction-trace", "--eviction-trace-dir", str(self.eviction_trace_dir)])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("a", encoding="utf-8", errors="replace")
        self._log_file.write(f"$ {' '.join(cmd)}\n")
        self._log_file.flush()
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(minisglang_repo),
                env=env,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        except BaseException:
            self._close_log()
            self._release_reservation()
            raise
        _register_server(self)
        try:
            self._wait_ready()
        except BaseException:
            self.stop()
            raise

    def _wait_ready(self, timeout_s: int = 900) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"mini-sglang exited during startup; see {self.log_path}")
            if self._server_matches_model():
                print(f"[minisglang] ready: {self.base_url} model={self.spec.name}")
                return
            time.sleep(2)
        raise RuntimeError(f"mini-sglang failed to start; see {self.log_path}")

    def _server_matches_model(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/models", timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return False
        for model in payload.get("data", []):
            if model.get("id") == self.spec.path or model.get("root") == self.spec.path:
                return True
        return False

    def stop(self) -> None:
        proc = self.proc
        try:
            if proc is not None:
                _stop_process_group(proc, "minisglang")
        finally:
            self.proc = None
            _unregister_server(self)
            self._close_log()
            self._release_reservation()

    def _close_log(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _release_reservation(self) -> None:
        if self._reservation is not None:
            self._reservation.release()
            self._reservation = None

    def __enter__(self) -> "MiniSGLangServer":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def _register_server(server: MiniSGLangServer) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_SERVERS.add(server)


def _unregister_server(server: MiniSGLangServer) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_SERVERS.discard(server)


def stop_all_servers() -> None:
    global _STOPPING_ALL
    with _ACTIVE_LOCK:
        if _STOPPING_ALL:
            return
        _STOPPING_ALL = True
        servers = list(_ACTIVE_SERVERS)
    for server in reversed(servers):
        try:
            server.stop()
        except Exception as exc:
            print(f"[minisglang] failed to stop cleanly: {exc}", file=sys.stderr)
    with _ACTIVE_LOCK:
        _STOPPING_ALL = False


def _handle_signal(signum: int, _frame: object) -> None:
    stop_all_servers()
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


atexit.register(stop_all_servers)
if threading.current_thread() is threading.main_thread():
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
