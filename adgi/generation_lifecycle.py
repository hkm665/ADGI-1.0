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
import re
import socket
import time
import uuid


def _process_start_identity(pid: int) -> str | None:
    """Return a stable identity for this PID incarnation, or None if unverifiable."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_process = kernel32.OpenProcess
            open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            open_process.restype = wintypes.HANDLE
            get_times = kernel32.GetProcessTimes
            get_times.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
            ]
            get_times.restype = wintypes.BOOL
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [wintypes.HANDLE]
            close_handle.restype = wintypes.BOOL
            wait_for_single_object = kernel32.WaitForSingleObject
            wait_for_single_object.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            wait_for_single_object.restype = wintypes.DWORD

            handle = open_process(0x101000, False, pid)  # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
            if not handle:
                return "process-dead" if ctypes.get_last_error() == 87 else None
            try:
                wait_result = wait_for_single_object(handle, 0)
                if wait_result == 0:  # WAIT_OBJECT_0: process has exited
                    return "process-dead"
                if wait_result != 0x102:  # WAIT_TIMEOUT
                    return None
                created = wintypes.FILETIME()
                exited = wintypes.FILETIME()
                kernel = wintypes.FILETIME()
                user = wintypes.FILETIME()
                if not get_times(
                    handle,
                    ctypes.byref(created),
                    ctypes.byref(exited),
                    ctypes.byref(kernel),
                    ctypes.byref(user),
                ):
                    return None
                ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
                return f"windows:{ticks}"
            finally:
                close_handle(handle)
        except (AttributeError, OSError, TypeError, ValueError):
            return None

    stat_path = Path(f"/proc/{pid}/stat")
    try:
        stat = stat_path.read_text(encoding="ascii")
        # The command name is parenthesized and may itself contain spaces or ')'.
        fields_after_comm = stat[stat.rfind(")") + 2 :].split()
        # starttime is field 22; fields_after_comm starts at field 3.
        start_ticks = fields_after_comm[19]
        return f"proc-start:{start_ticks}"
    except (OSError, IndexError, UnicodeError):
        return None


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
        try:
            if locked:
                if windows_lock:
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            # Even a failed unlock must not leak the descriptor. Closing it
            # also releases the process-scoped advisory lock where applicable.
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


def _fsync_directory(path: Path) -> None:
    """Best-effort directory durability; unsupported on some platforms/filesystems."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _write_lease_atomic(leases_dir: Path, payload: dict) -> Path:
    """Publish a complete lease atomically; interrupted temp files are not leases."""
    # pin_current_generation calls this while holding the process lock, so no
    # other cooperating writer can still own one of these temporary files.
    for abandoned in leases_dir.iterdir():
        # Remove only temp files created by this writer, not arbitrary dotfiles.
        if re.fullmatch(r"\.[0-9a-f]{32}\.tmp", abandoned.name) is None:
            continue
        try:
            abandoned.unlink(missing_ok=True)
        except OSError:
            # Stale temporary files are harmless and never treated as leases.
            pass
    lease_path = leases_dir / f"{uuid.uuid4().hex}.json"
    temporary_path = leases_dir / f".{lease_path.stem}.tmp"
    try:
        with temporary_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, lease_path)
        _fsync_directory(leases_dir)
        return lease_path
    except BaseException:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            # Preserve the publication error; any leftover .tmp is never a lease.
            pass
        raise


@contextmanager
def pin_generation(output_dir: Path, generation_id: str):
    """Pin a named immutable generation, even after CURRENT advances."""
    root = Path(output_dir)
    if (
        not isinstance(generation_id, str)
        or not generation_id
        or Path(generation_id).name != generation_id
        or not generation_id.startswith("generation-")
    ):
        raise ValueError("invalid generation id")
    lease_path = None
    with exclusive_generation_lock(root):
        generations = root / "generations"
        if generations.is_symlink() or not generations.is_dir():
            raise ValueError("generation directory is missing or unsafe")
        generation = generations / generation_id
        if generation.is_symlink() or not generation.is_dir():
            raise FileNotFoundError(f"named generation is missing or unsafe: {generation_id}")
        leases = generation / ".leases"
        leases.mkdir(mode=0o700, exist_ok=True)
        if leases.is_symlink():
            raise ValueError("generation lease directory must not be a symbolic link")
        payload = {
            "pid": os.getpid(),
            "host_identity": generation_host_identity(),
            "process_start_identity": _process_start_identity(os.getpid()),
            "generation_id": generation.name,
        }
        lease_path = _write_lease_atomic(leases, payload)
    try:
        yield generation
    finally:
        if lease_path is not None:
            lease_path.unlink(missing_ok=True)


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
        payload = {
            "pid": os.getpid(),
            "host_identity": generation_host_identity(),
            "process_start_identity": _process_start_identity(os.getpid()),
            "generation_id": generation.name,
        }
        lease_path = _write_lease_atomic(leases, payload)
    try:
        yield generation
    finally:
        if lease_path is not None:
            lease_path.unlink(missing_ok=True)


def _lease_is_live(path: Path, generation_id: str) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            # Valid JSON is not necessarily a valid lease record.
            return True
        pid = payload.get("pid")
        host_identity = payload.get("host_identity")
        if payload.get("generation_id") != generation_id or isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return True
        if host_identity != generation_host_identity():
            return True

        recorded_start = payload.get("process_start_identity")
        if not isinstance(recorded_start, str) or not recorded_start:
            # Legacy leases cannot distinguish PID reuse; retain them safely.
            return True
        if os.name == "nt":
            current_start = _process_start_identity(pid)
            if current_start == "process-dead":
                path.unlink(missing_ok=True)
                return False
            if current_start is None:
                return True
        else:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                path.unlink(missing_ok=True)
                return False
            except PermissionError:
                return True
            except OSError:
                return True
            current_start = _process_start_identity(pid)
            if current_start is None:
                return True

        if current_start != recorded_start:
            # The PID now belongs to a different process incarnation.
            path.unlink(missing_ok=True)
            return False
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

        import shutil

        # A previous process may have crashed after atomically moving a
        # generation out of the public namespace but before deleting it.
        pending = []
        for tombstone in generations_root.iterdir():
            # Only reclaim names produced by the publisher itself:
            # .gc-generation-<32 lowercase hex>-<32 lowercase hex UUID hex>.
            # Never treat an arbitrary user-created ".gc-*" path as owned data.
            if re.fullmatch(r"\.gc-generation-[0-9a-f]{32}-[0-9a-f]{32}", tombstone.name) is None:
                continue
            try:
                if tombstone.is_symlink() or not tombstone.is_dir():
                    tombstone.unlink(missing_ok=True)
                else:
                    shutil.rmtree(tombstone)
            except OSError:
                pending.append(tombstone.name)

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
            if leases_dir.is_symlink():
                # Even a dangling symlink is an unverifiable lease location.
                live_lease = True
            elif leases_dir.exists():
                if not leases_dir.is_dir():
                    live_lease = True
                else:
                    for lease in leases_dir.glob("*.json"):
                        if _lease_is_live(lease, generation.name):
                            live_lease = True
                            break
            if generation.name in keep_names or live_lease:
                retained.append(generation.name)
                continue

            # Rename first: readers and publishers never observe a partially
            # deleted generation under its canonical name. The rename is on
            # the same filesystem and is serialized with lease acquisition.
            tombstone = generations_root / f".gc-{generation.name}-{uuid.uuid4().hex}"
            try:
                os.replace(generation, tombstone)
                _fsync_directory(generations_root)
            except OSError:
                retained.append(generation.name)
                continue
            try:
                shutil.rmtree(tombstone)
                removed.append(generation.name)
            except OSError:
                # The canonical generation is already safely detached.
                # A later GC pass retries deleting the tombstone.
                pending.append(tombstone.name)
    return {"current": current, "removed": removed, "retained": retained, "pending": pending}
