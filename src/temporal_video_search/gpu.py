"""VRAM arbitration between the chat model and Vision Center's own models.

One 12 GB card, two 2B-parameter models that both want it: Klara's chat LLM,
resident so a reply starts instantly, and the Qwen3-VL cross-encoder that
reranks search results. Loading the second on top of the first is an OOM, and
an OOM in the middle of a search is worse than a slow search.

So they take turns, and neither module reaches into the other:

* the app registers the chat model as the **host** (``register_host``), giving
  this module a way to evict and restore it;
* Vision Center registers each heavy model it loads as a **guest**
  (``register_guest``), so the chat model can evict *it* when the user goes
  back to talking to Klara.

Whoever is used next wins, and the other side reloads lazily when it is needed
again. Nothing here is required: with no host registered, ``free_for`` simply
reports the VRAM it found.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable

_LOCK = threading.RLock()

GIB = float(1024 ** 3)


@dataclass
class _Host:
    release: Callable[[], bool]
    restore: Callable[[], bool]
    describe: Callable[[], str]


@dataclass
class _Guest:
    name: str
    release: Callable[[], bool]


_HOST: _Host | None = None
_GUESTS: dict[str, _Guest] = {}


# -- registration --

def register_host(
    release: Callable[[], bool],
    restore: Callable[[], bool],
    describe: Callable[[], str] | None = None,
) -> None:
    """Register the resident chat model as the evictable host."""
    global _HOST
    with _LOCK:
        _HOST = _Host(release=release, restore=restore, describe=describe or (lambda: "chat model"))


def register_guest(name: str, release: Callable[[], bool]) -> None:
    """Register a Vision Center model the chat side may evict."""
    with _LOCK:
        _GUESTS[name] = _Guest(name=name, release=release)


def unregister_guest(name: str) -> None:
    with _LOCK:
        _GUESTS.pop(name, None)


# -- memory --

def cuda_memory() -> tuple[float, float]:
    """(free, total) VRAM in GiB. (0, 0) when there is no CUDA device."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0, 0.0
        free, total = torch.cuda.mem_get_info()
        return free / GIB, total / GIB
    except Exception:
        return 0.0, 0.0


def empty_cache() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


_NVRTC_LOADED = False


def ensure_nvrtc() -> bool:
    """Work around a torch install whose NVRTC builtins are off the loader path.

    Symptom: any CUDA reduction that has to be JIT-compiled (the Qwen3-VL
    vision tower does ``image_grid_thw.prod(-1)``) dies with
    ``nvrtc: error: failed to open libnvrtc-builtins.so.13.0`` even though the
    file is sitting in ``site-packages/nvidia/cu13/lib``. Loading it once with
    ``RTLD_GLOBAL`` puts the soname in the process where NVRTC's own dlopen
    finds it. A no-op where the environment is already correct.
    """
    global _NVRTC_LOADED
    if _NVRTC_LOADED:
        return True
    import ctypes
    import glob
    import sys

    pattern = f"{sys.prefix}/lib/python*/site-packages/nvidia/*/lib/libnvrtc-builtins.so*"
    for path in sorted(glob.glob(pattern)):
        if ".alt." in path:
            continue
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            _NVRTC_LOADED = True
        except OSError:
            continue
    return _NVRTC_LOADED


def free_for(required_gb: float, reason: str = "") -> dict[str, Any]:
    """Make room for ``required_gb`` of weights, evicting the host if needed.

    Returns what happened rather than raising: a caller that cannot get its
    VRAM should fall back to a remote model, not fail the search.
    """
    free, total = cuda_memory()
    result: dict[str, Any] = {
        "cuda": total > 0,
        "required_gb": round(required_gb, 2),
        "free_gb": round(free, 2),
        "total_gb": round(total, 2),
        "evicted": None,
    }
    if total <= 0 or free >= required_gb:
        return result

    empty_cache()
    free, _ = cuda_memory()
    if free >= required_gb:
        result["free_gb"] = round(free, 2)
        return result

    with _LOCK:
        host = _HOST
    if host is None:
        result["free_gb"] = round(free, 2)
        result["error"] = "not enough VRAM and no chat model registered to evict"
        return result

    print(f"[gpu] evicting {host.describe()} from the GPU{f' for {reason}' if reason else ''}")
    try:
        released = bool(host.release())
    except Exception as exc:
        result["error"] = f"host release failed: {type(exc).__name__}: {exc}"
        return result
    empty_cache()
    free, _ = cuda_memory()
    result.update(evicted=host.describe() if released else None, free_gb=round(free, 2))
    if free < required_gb:
        result["error"] = f"only {free:.1f} GiB free after eviction, need {required_gb:.1f} GiB"
    return result


def release_guests(reason: str = "") -> list[str]:
    """Evict Vision Center's models  -  called before the chat model reloads."""
    with _LOCK:
        guests = list(_GUESTS.values())
    freed: list[str] = []
    for guest in guests:
        try:
            if guest.release():
                freed.append(guest.name)
        except Exception:
            continue
    if freed:
        print(f"[gpu] released {', '.join(freed)}{f' for {reason}' if reason else ''}")
        empty_cache()
    return freed


def restore_host(reason: str = "") -> bool:
    """Reload the chat model. Only used when a caller wants it back eagerly."""
    with _LOCK:
        host = _HOST
    if host is None:
        return False
    try:
        return bool(host.restore())
    except Exception:
        return False


def status() -> dict[str, Any]:
    free, total = cuda_memory()
    with _LOCK:
        host = _HOST
        guests = sorted(_GUESTS)
    return {
        "cuda": total > 0,
        "free_gb": round(free, 2),
        "total_gb": round(total, 2),
        "host": host.describe() if host else None,
        "guests": guests,
    }
