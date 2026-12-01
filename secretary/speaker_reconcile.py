from __future__ import annotations

from typing import Any

import numpy as np


def cosine(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float32).reshape(-1)
    bb = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 0:
        return -1.0
    return float(np.dot(aa, bb) / denom)


def reconcile_chunked_turns(
    audio: Any,
    turns_by_window: list[tuple[float, list[tuple[float, float, str]]]],
    inference: Any,
    sr: int = 16000,
    min_turn_sec: float = 1.5,
    min_total_sec: float = 3.0,
    sim_threshold: float = 0.68,
) -> list[tuple[float, float, str]]:
    """Merge speaker labels across chunked diarization windows.

    turns_by_window: [(offset_sec, [(start,end,local_label), ...]), ...] where start/end are local to window.
    Returns global turns with labels S1,S2,...
    """
    import torch

    # build per-window, per-label embeddings
    window_label_embs: list[dict[str, np.ndarray]] = []
    window_label_dur: list[dict[str, float]] = []
    global_turns: list[tuple[float, float, str, int]] = []  # start,end,local,window_idx
    for widx, (offset, turns) in enumerate(turns_by_window):
        embs: dict[str, list[np.ndarray]] = {}
        durs: dict[str, float] = {}
        for st, en, lbl in turns:
            dur = float(en) - float(st)
            global_turns.append((float(st) + offset, float(en) + offset, lbl, widx))
            if dur < min_turn_sec:
                durs[lbl] = durs.get(lbl, 0.0) + dur
                continue
            s0 = max(0, int((float(st) + offset) * sr))
            e0 = min(len(audio), int((float(en) + offset) * sr))
            if e0 - s0 < int(sr * min_turn_sec):
                durs[lbl] = durs.get(lbl, 0.0) + dur
                continue
            seg = np.asarray(audio[s0:e0], dtype=np.float32)
            try:
                emb = inference({"waveform": torch.from_numpy(seg).unsqueeze(0), "sample_rate": sr})
                emb = np.asarray(emb).reshape(-1)
                embs.setdefault(lbl, []).append(emb)
            except Exception:
                pass
            durs[lbl] = durs.get(lbl, 0.0) + dur
        avg = {k: np.mean(v, axis=0) for k, v in embs.items() if v and durs.get(k, 0.0) >= min_total_sec}
        window_label_embs.append(avg)
        window_label_dur.append(durs)

    # assign global labels by greedy matching to existing global speaker centroids
    global_centroids: list[np.ndarray] = []
    global_counts: list[int] = []
    mapping: dict[tuple[int, str], str] = {}
    for widx, avg in enumerate(window_label_embs):
        # match in order of duration desc for stability
        labels = sorted(avg.keys(), key=lambda l: window_label_dur[widx].get(l, 0.0), reverse=True)
        used_global: set[int] = set()
        for lbl in labels:
            emb = avg[lbl]
            best_i, best_sim = -1, -1.0
            for gi, gemb in enumerate(global_centroids):
                if gi in used_global:
                    continue
                sim = cosine(emb, gemb)
                if sim > best_sim:
                    best_sim, best_i = sim, gi
            if best_i >= 0 and best_sim >= sim_threshold:
                used_global.add(best_i)
                gname = f"S{best_i+1}"
                # update centroid
                n = global_counts[best_i]
                global_centroids[best_i] = (global_centroids[best_i] * n + emb) / (n + 1)
                global_counts[best_i] = n + 1
            else:
                global_centroids.append(emb.copy())
                global_counts.append(1)
                used_global.add(len(global_centroids) - 1)
                gname = f"S{len(global_centroids)}"
            mapping[(widx, lbl)] = gname
        # labels with no embedding get unique names
        for lbl in window_label_dur[widx].keys():
            if (widx, lbl) not in mapping:
                global_centroids.append(np.zeros(1, dtype=np.float32))
                global_counts.append(1)
                mapping[(widx, lbl)] = f"S{len(global_centroids)}"

    result = [(st, en, mapping.get((widx, lbl), lbl)) for st, en, lbl, widx in global_turns]
    result.sort(key=lambda x: (x[0], x[1]))
    return result
