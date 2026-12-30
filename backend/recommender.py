from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import ceil
from typing import Any


PRESET_RATES = {
    "highlight": 3.5,   # 3-4/day midpoint
    "balanced": 7.0,    # 6-8/day midpoint
    "deep_dive": 11.0,  # 10-12/day midpoint
}


def _parse_date(d: str | None) -> datetime | None:
    if not d:
        return None
    try:
        if len(d) == 10:
            return datetime.fromisoformat(d + "T00:00:00")
        return datetime.fromisoformat(d.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def trip_days(start_date: str | None, end_date: str | None) -> int:
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    if not s or not e:
        return 1
    days = (e.date() - s.date()).days + 1
    return max(1, days)


def recommend_print_target(
    *,
    start_date: str | None,
    end_date: str | None,
    unique_stacks: int,
    pacing_preset: str = "balanced",
) -> dict[str, int]:
    days = trip_days(start_date, end_date)
    rate = PRESET_RATES.get(pacing_preset, PRESET_RATES["balanced"])
    raw_target = days * rate
    # Soft-cap by actual unique moments so short/quiet trips don't over-suggest.
    cap_by_moments = unique_stacks * 0.45 if unique_stacks > 0 else raw_target
    suggested = int(round(min(raw_target, max(cap_by_moments, 10))))
    # Ensure we don't suggest more than unique stacks.
    if unique_stacks > 0:
        suggested = min(suggested, unique_stacks)
    suggested = max(10, suggested) if unique_stacks >= 10 else max(unique_stacks, 0)
    target_min = max(0, int(round(suggested * 0.85))) if suggested else 0
    target_max = max(target_min + (4 if suggested >= 10 else 2), int(round(suggested * 1.15))) if suggested else 0
    # Keep within bounds.
    if unique_stacks > 0:
        target_max = min(target_max, unique_stacks)
        target_min = min(target_min, target_max)
    return {
        "suggested": suggested,
        "target_min": target_min,
        "target_max": target_max,
        "trip_days": days,
        "preset_rate": int(rate) if rate.is_integer() else rate,
        "unique_stacks": unique_stacks,
    }


def yearly_balance_summary(project_photos: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute month-by-month and trip-vs-in-between counts for a yearly project."""
    months = {m: {"keep": 0, "maybe": 0, "reject": 0, "unreviewed": 0, "total": 0} for m in range(1, 13)}
    source_counts = {"trip_highlight": 0, "in_between": 0, "scan": 0, "other": 0}
    total_keep = 0
    for row in project_photos:
        ts = row.get("taken_at")
        month = None
        dt = _parse_date(ts)
        if dt:
            month = dt.month
        status = row.get("status") or "unreviewed"
        if month:
            months[month]["total"] += 1
            if status in months[month]:
                months[month][status] += 1
        if status == "keep":
            total_keep += 1
        src = row.get("source") or "other"
        if src not in source_counts:
            src = "other"
        if status == "keep":
            source_counts[src] += 1

    # format months as list
    month_list = []
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for i, name in enumerate(names, start=1):
        entry = {"month": i, "name": name}
        entry.update(months[i])
        month_list.append(entry)

    return {
        "months": month_list,
        "keep_total": total_keep,
        "kept_by_source": source_counts,
        "trips_kept": source_counts.get("trip_highlight", 0),
        "in_betweens_kept": source_counts.get("in_between", 0),
    }
