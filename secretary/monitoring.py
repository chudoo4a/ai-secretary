from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("monitoring")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _read_meminfo() -> dict[str, int | float]:
    info: dict[str, int | float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            parts = v.strip().split()
            if not parts:
                continue
            try:
                val = float(parts[0])
            except ValueError:
                continue
            if len(parts) > 1 and parts[1].lower() == "kb":
                val *= 1024
            info[k.strip()] = int(val)
    except Exception:
        pass
    return info


def _read_loadavg() -> dict[str, Any]:
    try:
        parts = Path("/proc/loadavg").read_text(encoding="utf-8").split()
        return {
            "load_1m": float(parts[0]),
            "load_5m": float(parts[1]),
            "load_15m": float(parts[2]),
        }
    except Exception:
        return {}


def _read_pressure(kind: str) -> dict[str, Any]:
    # kind: cpu/memory/io
    path = Path(f"/proc/pressure/{kind}")
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except Exception:
        return {}
    out: dict[str, Any] = {}
    for line in raw:
        parts = line.split()
        if not parts:
            continue
        scope = parts[0]
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                try:
                    out[f"{scope}_{k}"] = float(v)
                except ValueError:
                    out[f"{scope}_{k}"] = v
    return out


def _process_metrics(pid: int | None = None) -> dict[str, Any]:
    pid = pid or os.getpid()
    out: dict[str, Any] = {"pid": pid}
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        for key in ("VmRSS", "VmHWM", "VmSize", "Threads", "voluntary_ctxt_switches", "nonvoluntary_ctxt_switches"):
            m = None
            for line in status.splitlines():
                if line.startswith(key + ":"):
                    m = line.split(":", 1)[1].strip().split()
                    break
            if m:
                try:
                    val = int(m[0])
                    if len(m) > 1 and m[1].lower() == "kb":
                        val *= 1024
                    out[key] = val
                except ValueError:
                    pass
    except Exception:
        pass
    try:
        # CPU time from /proc/pid/stat
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
        # fields after comm: state(0) ... utime(11) stime(12) ... num_threads(17) ... rss(21)
        out["utime_ticks"] = int(stat[11])
        out["stime_ticks"] = int(stat[12])
        out["num_threads"] = int(stat[17])
    except Exception:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        out["ru_maxrss_kb"] = int(ru.ru_maxrss)
        out["ru_utime"] = float(ru.ru_utime)
        out["ru_stime"] = float(ru.ru_stime)
    except Exception:
        pass
    return out


def _gpu_metrics() -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pstate",
        "--format=csv,noheader,nounits",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        if r.returncode != 0:
            return {"gpu_error": (r.stderr or r.stdout or "").strip()[:300]}
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        gpus = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 12:
                gpus.append({"raw": line})
                continue
            keys = ["name","mem_used_mb","mem_total_mb","mem_free_mb","util_gpu_pct","util_mem_pct","temp_c","power_w","power_limit_w","clock_sm_mhz","clock_mem_mhz","pstate"]
            d: dict[str, Any] = {}
            for k, v in zip(keys, parts):
                if k == "name" or k == "pstate":
                    d[k] = v
                else:
                    try:
                        d[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        d[k] = v
            gpus.append(d)
        return {"gpus": gpus}
    except FileNotFoundError:
        return {"gpu_error": "nvidia-smi not found"}
    except Exception as exc:
        return {"gpu_error": str(exc)[:300]}


def _torch_cuda_metrics() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_available": False}
        out: dict[str, Any] = {"cuda_available": True}
        try:
            out["cuda_device"] = torch.cuda.get_device_name(0)
            out["allocated_mb"] = round(torch.cuda.memory_allocated(0) / 1024 / 1024, 1)
            out["reserved_mb"] = round(torch.cuda.memory_reserved(0) / 1024 / 1024, 1)
            out["max_allocated_mb"] = round(torch.cuda.max_memory_allocated(0) / 1024 / 1024, 1)
            out["max_reserved_mb"] = round(torch.cuda.max_memory_reserved(0) / 1024 / 1024, 1)
        except Exception as exc:
            out["cuda_error"] = str(exc)[:200]
        return out
    except Exception:
        return {}


def collect_metrics(pid: int | None = None, include_gpu: bool = True, include_torch: bool = False) -> dict[str, Any]:
    mem = _read_meminfo()
    mem_total = int(mem.get("MemTotal", 0))
    mem_avail = int(mem.get("MemAvailable", 0))
    swap_total = int(mem.get("SwapTotal", 0))
    swap_free = int(mem.get("SwapFree", 0))
    out: dict[str, Any] = {
        "ts": _now(),
        "pid": pid or os.getpid(),
        "mem_total_mb": round(mem_total / 1024 / 1024, 1),
        "mem_available_mb": round(mem_avail / 1024 / 1024, 1),
        "mem_used_mb": round((mem_total - mem_avail) / 1024 / 1024, 1) if mem_total else None,
        "swap_total_mb": round(swap_total / 1024 / 1024, 1),
        "swap_free_mb": round(swap_free / 1024 / 1024, 1),
        "swap_used_mb": round((swap_total - swap_free) / 1024 / 1024, 1) if swap_total else None,
    }
    out.update(_read_loadavg())
    out["psi_cpu"] = _read_pressure("cpu")
    out["psi_memory"] = _read_pressure("memory")
    out["psi_io"] = _read_pressure("io")
    out["process"] = _process_metrics(pid)
    if include_gpu:
        out["gpu"] = _gpu_metrics()
    if include_torch:
        out["torch_cuda"] = _torch_cuda_metrics()
    try:
        out["disk_free_gb"] = round(shutil.disk_usage(Path.cwd()).free / 1024 / 1024 / 1024, 2)
    except Exception:
        pass
    return out


def metrics_log_path(config: dict[str, Any]) -> Path:
    root = Path(config.get("logs_dir") or Path.cwd() / "logs").expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root / "metrics.jsonl"


def _rotate_metrics_if_needed(path: Path, max_bytes: int = 10 * 1024 * 1024, keep: int = 3) -> None:
    try:
        if not path.exists() or path.stat().st_size < max_bytes:
            return
        for i in range(keep, 0, -1):
            src = path.with_name(f"{path.name}.{i}")
            dst = path.with_name(f"{path.name}.{i+1}")
            if src.exists():
                if i == keep:
                    src.unlink(missing_ok=True)
                else:
                    src.replace(dst)
        path.replace(path.with_name(f"{path.name}.1"))
    except Exception:
        logger.exception("Не удалось ротировать metrics.jsonl")


_METRICS_LAST: dict[str, float] = {}


def log_metrics(config: dict[str, Any], event: str, **fields: Any) -> dict[str, Any]:
    include_torch = bool(fields.pop("include_torch", False))
    now_m = time.monotonic()
    mkey = f"{event}:{fields.get('meeting_id','')}:{fields.get('task','')}:{fields.get('stage','')}"
    if include_torch and event in {"stage", "heartbeat", "subprocess_heartbeat"}:
        last = _METRICS_LAST.get(mkey, 0.0)
        if now_m - last < 15:
            include_torch = False
        else:
            _METRICS_LAST[mkey] = now_m
    rec = collect_metrics(
        pid=fields.pop("pid", None),
        include_gpu=fields.pop("include_gpu", True),
        include_torch=include_torch,
    )
    rec["event"] = event
    rec.update(fields)
    try:
        path = metrics_log_path(config)
        _rotate_metrics_if_needed(path)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception:
        logger.exception("Не удалось записать metrics.jsonl")
    try:
        gpu = rec.get("gpu", {}).get("gpus", [{}])
        g0 = gpu[0] if gpu else {}
        proc = rec.get("process", {})
        logger.info(
            "METRICS event=%s mem=%s/%sMB swap=%sMB gpu=%sMB/%sMB util=%s%% temp=%sC power=%sW rss=%sMB load=%s",
            event,
            rec.get("mem_used_mb"),
            rec.get("mem_total_mb"),
            rec.get("swap_used_mb"),
            g0.get("mem_used_mb", "?"),
            g0.get("mem_total_mb", "?"),
            g0.get("util_gpu_pct", "?"),
            g0.get("temp_c", "?"),
            g0.get("power_w", "?"),
            round(int(proc.get("VmRSS", 0)) / 1024 / 1024, 1) if proc.get("VmRSS") else "?",
            rec.get("load_1m"),
        )
    except Exception:
        pass
    return rec
