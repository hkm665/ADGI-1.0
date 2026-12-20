"""Safe reader leases and generation garbage collection for prepared corpora.

All pointer publication, lease acquisition, and collection decisions serialize
through one advisory process lock. Unknown-host leases are retained
conservatively; local leases are reclaimed only when their PID is provably dead.
"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import socket
import time
import uuid


def generation_host_identity() -> str:
    """Identify the process namespace in which PID liveness can be checked."""
    parts = [socket.gethostname()]
    boot_id = Path("/proc/sys/kernel/random/boot_id")
    pid_namespace = Path("/proc/self/ns/pid")
    try:
        parts.append(boot_id.read_text(encoding="ascii").strip())
    except OSError:
        parts.append("no-boot-id")
    try:
        parts.append(str(os.stat(pid_namespace).st_ino))
    except OSError:
        parts.append("no-pid-namespace")
    return "|".join(parts)


@contextmanager
def exclusive_generation_lock(output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(output_dir / ".publish.lock", os.O_CREAT | os.O_RDWR, 0o600)
    windows_lock = os.name == "nt"
    locked = False
    try:
        # Keep a stable one-byte range for both POSIX and Windows advisory locks.
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        if windows_lock:
            import msvcrt
            while True:
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        locked = True
        yield
    finally:
        if locked:
            if windows_lock:
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _resolve_current_locked(root: Path) -> Path:
    pointer = root / "CURRENT"
    if pointer.is_symlink() or not pointer.is_file():
        raise ValueError("safe generation lease requires a regular CURRENT pointer")
    generations = root / "generations"
    if generations.is_symlink() or not generations.is_dir():
        raise ValueError("corpus generations directory is missing or unsafe")
    generation_id = pointer.read_text(encoding="utf-8").strip()
    if not generation_id or Path(generation_id).name != generation_id or not generation_id.startswith("generation-"):
        raise ValueError("invalid corpus CURRENT generation pointer")
    generation = generations / generation_id
    if generation.is_symlink() or not generation.is_dir():
        raise FileNotFoundError(f"CURRENT points to missing corpus generation or unsafe path: {generation_id}")
    return generation


@contextmanager
def pin_current_generation(output_dir: Path):
    """Atomically resolve CURRENT and register a lease before GC can run."""
    root = Path(output_dir)
    lease_path = None
    with exclusive_generation_lock(root):
        generation = _resolve_current_locked(root)
        leases = generation / ".leases"
        leases.mkdir(mode=0o700, exist_ok=True)
        if leases.is_symlink():
            raise ValueError("generation lease directory must not be a symbolic link")
        lease_path = leases / f"{uuid.uuid4().hex}.json"
        payload = {"pid": os.getpid(), "host_identity": generation_host_identity(), "generation_id": generation.name}
        with lease_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
    try:
        yield generation
    finally:
        if lease_path is not None:
            lease_path.unlink(missing_ok=True)


def _lease_is_live(path: Path, generation_id: str) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        pid = payload.get("pid")
        host_identity = payload.get("host_identity")
        if payload.get("generation_id") != generation_id or isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return True
        if host_identity != generation_host_identity():
            return True
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            path.unlink(missing_ok=True)
            return False
        except PermissionError:
            return True
        except OSError:
            return True
    except (OSError, ValueError, TypeError):
        # Corrupt or unreadable leases are not proof that no reader exists.
        return True


def collect_old_generations(output_dir: Path, *, keep_last: int = 1) -> dict:
    """Remove only unleased, non-current generations while holding the writer lock."""
    if isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 1:
        raise ValueError("keep_last must be a positive integer")
    root = Path(output_dir)
    removed = []
    retained = []
    with exclusive_generation_lock(root):
        current = _resolve_current_locked(root).name
        generations_root = root / "generations"
        def publication_order(path: Path):
            # Reader lease creation changes the generation directory mtime.
            # Use the immutable publication marker instead, so merely reading
            # an old generation cannot make it look like a recent publication.
            marker = path / ".published"
            try:
                return (marker.stat().st_mtime_ns, path.name)
            except OSError:
                # Backward compatibility for generations created before markers.
                try:
                    return ((path / "manifest.json").stat().st_mtime_ns, path.name)
                except OSError:
                    return (path.stat().st_mtime_ns, path.name)

        candidates = sorted(
            (p for p in generations_root.iterdir() if p.name.startswith("generation-") and p.is_dir() and not p.is_symlink()),
            key=publication_order,
            reverse=True,
        )
        keep_names = {p.name for p in candidates[:keep_last]}
        keep_names.add(current)
        for generation in candidates:
            leases_dir = generation / ".leases"
            live_lease = False
            if leases_dir.exists():
                if leases_dir.is_symlink() or not leases_dir.is_dir():
                    live_lease = True
                else:
                    for lease in leases_dir.glob("*.json"):
                        if _lease_is_live(lease, generation.name):
                            live_lease = True
                            break
            if generation.name in keep_names or live_lease:
                retained.append(generation.name)
                continue
            import shutil
            shutil.rmtree(generation)
            removed.append(generation.name)
    return {"current": current, "removed": removed, "retained": retained}
