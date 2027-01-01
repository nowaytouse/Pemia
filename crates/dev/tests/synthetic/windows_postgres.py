"""Disposable Windows backend for the synthetic corpus. Requires PostgreSQL 19."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile


def _staged_vector(path):
    # Private test builds use extension_control_path. Never copy files to PGROOT.
    root = Path(path)
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError("Expected an absolute vector staging directory without links")
    info = json.loads((root / "vector.json").read_text("utf-8"))
    if info["commit"] != "5ffa949c3f286ec8fe3b37ec4c17dd24d2522afc":
        raise ValueError("Unexpected pgvector build")
    for name in ("extension/vector.control", "extension/vector--1.0.0.sql", "vector.dll"):
        item = root / name
        if item.resolve(strict=True) != item or hashlib.sha256(item.read_bytes()).hexdigest() != info["files"][name]:
            raise ValueError("Pinned vector stage changed")
    if not re.fullmatch(r"[A-Za-z]:/[a-zA-Z0-9._/-]+", root.as_posix()):
        raise ValueError("PostgreSQL staging path needs an unquoted absolute directory")
    if f"module_pathname = '{(root / 'vector').as_posix()}'" not in (root / "extension/vector.control").read_text("utf-8"):
        raise ValueError("Extension does not point at its private binary")
    return root.as_posix()


@contextmanager
def repair_database():
    """Create a fresh SCRAM cluster on loopback. Never reuse an existing endpoint."""
    if os.name != "nt":
        raise RuntimeError("Requires Windows")
    with tempfile.TemporaryDirectory(prefix="pemia-pg-") as tmp:
        root = Path(tmp)
        data = root / "cluster"
        if not root.is_absolute() or root.resolve(strict=True) != root or data.exists():
            raise ValueError("Expected a fresh private cluster location")
        env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT") if k in os.environ}
        env.update(HOME=tmp, USERPROFILE=tmp, TEMP=tmp, TMP=tmp, TMPDIR=tmp, APPDATA=tmp, LOCALAPPDATA=tmp,
                   HOMEDRIVE=root.drive, HOMEPATH=tmp[len(root.drive):])
        binaries = {}
        versions = set()
        for name in ("postgres", "initdb", "pg_ctl", "psql"):
            binary = Path(shutil.which(f"{name}.exe") or "").resolve(strict=True)
            if not binary.is_file():
                raise FileNotFoundError(name)
            binaries[name] = binary
            value = subprocess.check_output([binary, "--version"], cwd=root, env=env, timeout=15)
            versions.add(re.search(rb"\(PostgreSQL\) (19\.\d+)", value)[1])
        if len(versions) != 1 or len({exe.parent for exe in binaries.values()}) != 1:
            raise ValueError("Use a single PostgreSQL 19 installation")
        auth = secrets.token_urlsafe(32)
        user = "pemia_qa_" + secrets.token_hex(8)
        options = "-c max_connections=16 -c shared_buffers=16MB -c max_parallel_workers=0"
        if stage := os.environ.get("PEMIA_TEST_VECTOR_STAGE"):
            options += " -c extension_control_path=" + _staged_vector(stage)
        with (root / "management.log").open("xb") as log:
            def control(name, *args):
                # The server inherits pg_ctl handles. Leave its own output to -l server.log.
                sink = subprocess.DEVNULL if name == "pg_ctl" and args[-1] == "start" else log
                subprocess.run([binaries[name], *args], cwd=root, env=env, stdin=subprocess.DEVNULL,
                               stdout=sink, stderr=sink, check=True, timeout=100,
                               creationflags=subprocess.CREATE_NO_WINDOW)

            with tempfile.NamedTemporaryFile(dir=root, delete_on_close=False) as password:
                password.write(auth.encode("ascii") + b"\n")
                password.close()
                control("initdb", "-D", data, "-U", user, "--no-locale", "--encoding=UTF8",
                        "--auth=scram-sha-256", "--pwfile=" + password.name)
            if data.resolve(strict=True) != data or not (data / "PG_VERSION").is_file():
                raise RuntimeError("Unexpected cluster path")
            with socket.socket() as lease:
                lease.bind(("127.0.0.1", 0))
                port = lease.getsockname()[1]
            ctl = ("-D", data, "-w", "-t", "45")
            pidfile = data / "postmaster.pid"
            if pidfile.exists():
                raise RuntimeError("Unexpected postmaster")

            def query(sql):
                output = subprocess.check_output(
                    [binaries["psql"], "-X", "-w", "-qAt", "-v", "ON_ERROR_STOP=1",
                     "-h", "127.0.0.1", "-p", str(port), "-U", user, "-d", "postgres", "-c", sql],
                    cwd=root, env={**env, "PGPASSWORD": auth}, timeout=40, stdin=subprocess.DEVNULL,
                )
                return output.decode("utf-8").strip()

            try:
                control("pg_ctl", *ctl, "-l", root / "server.log", "-o",
                        f"-h 127.0.0.1 -p {port} {options}", "start")
                state = pidfile.read_text("utf-8").splitlines()
                if (Path(state[1]).resolve(strict=True) != data or int(state[3]) != port
                        or state[5] != "127.0.0.1" or query("SELECT current_user, inet_server_addr(), inet_server_port()")
                        != f"{user}|127.0.0.1|{port}" or Path(query("SHOW data_directory")).resolve(strict=True) != data):
                    raise RuntimeError("Refusing a different database")
                query("CREATE EXTENSION vector")
                if stage and query("SELECT extversion FROM pg_extension WHERE extname='vector'") != "1.0.0":
                    raise RuntimeError("Unexpected vector extension version")
                if query("SELECT '[1,2,3]'::vector <-> '[1,2,7]'::vector") != "4":
                    raise RuntimeError("Vector distance check failed")
                yield f"host=127.0.0.1 port={port} user={user} password={auth} dbname=postgres connect_timeout=3"
            finally:
                if pidfile.exists():
                    if data.resolve(strict=True) != data or Path(pidfile.read_text("utf-8").splitlines()[1]).resolve(strict=True) != data:
                        raise RuntimeError("Refusing to stop a different database")
                    control("pg_ctl", *ctl, "-m", "fast", "stop")
                if pidfile.exists():
                    raise RuntimeError("Disposable database was not stopped")
