"""Streamlit operations console for the Drone Security Analyst Agent."""

from __future__ import annotations

import html
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.alert_engine import evaluate_clip_alerts, send_phone_alert
from src.indexer import (
    DEFAULT_DB_PATH,
    get_alerts,
    get_frames,
    get_summary,
    search_frames,
)
from src.vlm_client import answer_followup_question, summarize_clip

VIDEOS_DIR = Path("data/videos")
FALLBACK_CLIPS = ["day_gate", "night_gate"]
SECRET_KEYS = ("GEMINI_API_KEY", "GEMINI_MODEL", "NTFY_TOPIC", "ENABLE_PHONE_ALERTS")
FRAMES_PER_PAGE = 9
FRAME_CARD_HEIGHT = 410
SAMPLE_QUESTIONS = (
    "When did the person return in day_gate?",
    "What happened at the main gate after midnight?",
    "Which frames triggered HIGH alerts?",
)

ALERT_TYPE_LABELS: dict[str, str] = {
    "NIGHT_LOITERING": "Night loitering",
    "REPEAT_VISIT": "Repeat visit",
    "SUSPICIOUS_BEHAVIOR": "Suspicious behavior",
    "LOW_BATTERY": "Low battery",
}
SEVERITY_COLORS: dict[str, tuple[str, str]] = {
    "HIGH": ("#f87171", "rgba(248, 113, 113, 0.12)"),
    "MEDIUM": ("#fbbf24", "rgba(251, 191, 36, 0.12)"),
    "LOW": ("#93c5fd", "rgba(147, 197, 253, 0.12)"),
}

CUSTOM_CSS = """
<style>
:root {
    --bg: #0f1115;
    --surface: #161920;
    --surface-raised: #1c2029;
    --border: rgba(230, 232, 238, 0.09);
    --text-primary: #e6e8ee;
    --text-secondary: #b0b6c2;
    --text-muted: #8f96a3;
    --accent: #0d9488;
    --accent-hover: #0f766e;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

.block-container {
    max-width: 1440px;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}

/* Primary buttons synced to teal accent with white text */
div.stButton > button[kind="primary"] {
    color: #ffffff;
    background-color: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 8px;
    font-weight: 500;
    transition: background-color 140ms ease, border-color 140ms ease;
}
div.stButton > button[kind="primary"]:hover {
    color: #ffffff;
    background-color: var(--accent-hover);
    border-color: var(--accent-hover);
}
div.stButton > button[kind="secondary"] {
    border-radius: 8px;
    border-color: var(--border);
    background-color: var(--surface);
    color: var(--text-primary);
    font-weight: 400;
    transition: background-color 140ms ease, border-color 140ms ease;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: var(--surface-raised);
    border-color: rgba(230, 232, 238, 0.2);
}

/* Bordered card polish & uniform 16:9 thumbnail crop inside Search Frames cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--surface);
    border-color: var(--border) !important;
    border-radius: 10px;
}
div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stImage"] img {
    aspect-ratio: 16 / 9;
    width: 100%;
    object-fit: cover;
    border-radius: 6px;
}

/* Header */
.console-header {
    margin-bottom: 12px;
}
.console-title {
    font-size: 24px;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.2;
}
.console-sub {
    font-size: 13px;
    color: var(--text-muted);
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
}

/* Summary banner */
.summary-banner {
    padding: 14px 16px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface);
    margin: 8px 0 20px 0;
}
.summary-meta {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-muted);
    margin-bottom: 4px;
}
.summary-text {
    font-size: 14px;
    line-height: 1.5;
    color: var(--text-primary);
}

/* Non-truncating 4-cell telemetry bar */
.telemetry-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(112px, 1fr));
    gap: 8px;
    margin: 8px 0 12px 0;
}
.telemetry-cell {
    padding: 10px 12px;
    border-radius: 8px;
    background: var(--surface);
    border: 1px solid var(--border);
    min-width: 0;
}
.telemetry-label {
    font-size: 11px;
    font-weight: 500;
    color: var(--text-muted);
    margin-bottom: 4px;
}
.telemetry-value {
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 500;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

/* Frame metadata block under inspector thumbnail */
.inspector-meta {
    padding: 12px 14px;
    border-radius: 8px;
    background: var(--surface);
    border: 1px solid var(--border);
    margin-top: 8px;
    font-size: 13px;
    line-height: 1.55;
    color: var(--text-secondary);
}
.inspector-meta strong {
    color: var(--text-primary);
    font-weight: 500;
}
.mono-line {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
    margin: 4px 0 8px 0;
}

/* Alert cards */
.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
}
.alert-card {
    padding: 14px 16px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface);
    margin-bottom: 10px;
}
.alert-top {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
}
.tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 500;
    line-height: 1.5;
}
.alert-type-text {
    font-size: 13px;
    font-weight: 500;
    color: var(--text-primary);
}
.alert-message {
    font-size: 14px;
    line-height: 1.45;
    color: var(--text-primary);
}
.alert-meta {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
    margin-top: 6px;
}

/* Uniform Search Frames card typography & line clamps */
.frame-meta-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-top: 4px;
    font-size: 13px;
    font-weight: 500;
    color: var(--text-primary);
}
.frame-meta-time {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
    margin: 2px 0 8px 0;
}
.frame-meta-line {
    font-size: 12px;
    line-height: 1.45;
    color: var(--text-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.frame-meta-line span.lbl {
    color: var(--text-muted);
    font-weight: 500;
}
.frame-meta-desc {
    font-size: 12px;
    line-height: 1.45;
    color: var(--text-secondary);
    margin-top: 6px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Tab spacing */
div[data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
}
button[data-baseweb="tab"] {
    font-size: 14px;
    font-weight: 500;
    padding: 8px 12px;
}

/* Sidebar density */
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}
.sidebar-meta {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}
</style>
"""


def _configure_secrets() -> None:
    """Load .env locally and mirror unset Streamlit Cloud secrets into os.environ."""
    load_dotenv()
    try:
        secrets = st.secrets
        for key in SECRET_KEYS:
            if key in os.environ and os.environ[key].strip():
                continue
            if key in secrets:
                raw_val = str(secrets[key]).strip()
                if raw_val:
                    os.environ[key] = raw_val
    except Exception:
        pass


def _discover_clips(db_path: Path) -> list[str]:
    """Return sorted unique clip IDs from SQLite, falling back to default clips."""
    try:
        rows = get_frames(db_path)
    except Exception:
        return list(FALLBACK_CLIPS)
    clip_ids = sorted({str(row["clip_id"]) for row in rows if row.get("clip_id")})
    return clip_ids if clip_ids else list(FALLBACK_CLIPS)


def _parse_telemetry(frame: dict[str, Any]) -> dict[str, Any]:
    """Safely decode telemetry_json from a FrameRecord dict."""
    raw = frame.get("telemetry_json", "{}")
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        return {}


def _format_timestamp(raw: Any) -> str:
    """Format ISO timestamps cleanly as YYYY-MM-DD HH:MM:SS."""
    text = str(raw or "").strip()
    if not text:
        return "N/A"
    return re.sub(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})", r"\1 \2", text)


def _format_zone(raw: Any) -> str:
    """Convert zone slugs like main_gate into plain English (Main gate)."""
    text = str(raw or "").strip()
    if not text:
        return "Unknown"
    return text.replace("_", " ").capitalize()


def _format_alert_type(raw: Any) -> str:
    """Convert uppercase alert codes into readable plain-English labels."""
    code = str(raw or "").strip().upper()
    if code in ALERT_TYPE_LABELS:
        return ALERT_TYPE_LABELS[code]
    if not code:
        return "Alert"
    return code.replace("_", " ").capitalize()


def _format_severity(raw: Any) -> str:
    """Format severity codes cleanly (HIGH -> High)."""
    text = str(raw or "LOW").strip()
    return text.capitalize() if text else "Low"


def _format_tag(label: str, color: str, bg: str) -> str:
    """Render a compact HTML-escaped severity tag with a 6px dot."""
    return (
        f'<span class="tag" style="color:{color};background:{bg};'
        f'border:1px solid {color}33;">'
        f'<span class="status-dot" style="background:{color};"></span>'
        f"{html.escape(label)}</span>"
    )


def _format_qa_markdown(raw_text: str) -> str:
    """Rewrite raw offline Q&A output into clean, spaced, plain-English Markdown."""
    lines = [line.rstrip() for line in raw_text.strip().splitlines()]
    if not lines:
        return "No answer returned"

    formatted: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if formatted and formatted[-1] != "":
                formatted.append("")
            continue

        lowered = stripped.lower()
        if lowered == "offline keyword matches (frames):":
            if formatted and formatted[-1] != "":
                formatted.append("")
            formatted.append("#### Matching frames")
            continue
        if lowered == "offline keyword matches (alerts):":
            if formatted and formatted[-1] != "":
                formatted.append("")
            formatted.append("#### Matching alerts")
            continue

        alert_match = re.match(
            r"^[-*]\s+frame\s+(\d+)\s*\(([^)]+)\)\s*\[([A-Za-z]+)\s+([A-Za-z0-9_]+)\]:\s*(.+)$",
            stripped,
            flags=re.IGNORECASE,
        )
        if alert_match:
            fid, ts, sev, atype, msg = alert_match.groups()
            clean_line = (
                f"- **Frame {int(fid):02d}** ({_format_timestamp(ts)}) · "
                f"**{_format_severity(sev)} · {_format_alert_type(atype)}** — "
                f"{_format_timestamp(msg)}"
            )
            is_bullet = True
        else:
            frame_match = re.match(
                r"^[-*]\s+frame\s+(\d+)\s*\(([^)]+)\):\s*(.+)$",
                stripped,
                flags=re.IGNORECASE,
            )
            if frame_match:
                fid, ts, desc = frame_match.groups()
                clean_line = (
                    f"- **Frame {int(fid):02d}** ({_format_timestamp(ts)}) — "
                    f"{_format_timestamp(desc)}"
                )
                is_bullet = True
            else:
                clean_line = _format_timestamp(stripped)
                is_bullet = bool(re.match(r"^[-*]\s+", clean_line))

        if (
            is_bullet
            and formatted
            and formatted[-1] != ""
            and not re.match(r"^[-*]\s+", formatted[-1])
        ):
            formatted.append("")
        elif not is_bullet and formatted and re.match(r"^[-*]\s+", formatted[-1]):
            formatted.append("")

        formatted.append(clean_line)

    return "\n".join(formatted)


def _render_header(selected_clip: str, frame_count: int) -> None:
    """Render the clean header with title and clip metadata."""
    st.markdown(
        f'<div class="console-header">'
        f'<h1 class="console-title">Drone Security</h1>'
        f'<div class="console-sub">{html.escape(selected_clip)} · '
        f"{frame_count} frames</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_summary_banner(summary_text: str, has_high_alert: bool) -> None:
    """Render the one-sentence summary strip on a matte graphite surface."""
    accent = "#f87171" if has_high_alert else "#64748b"
    st.markdown(
        f'<div class="summary-banner" style="border-left:3px solid {accent};">'
        f'<div class="summary-meta">Summary</div>'
        f'<div class="summary-text">{html.escape(summary_text)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_telemetry_bar(
    zone: str,
    altitude: Any,
    battery: Any,
    status: str,
) -> None:
    """Render a non-truncating 4-cell monospace telemetry readout bar."""
    alt_str = f"{float(altitude):.1f} m" if altitude is not None else "N/A"
    bat_str = f"{float(battery):.1f}%" if battery is not None else "N/A"
    cells = (
        ("Zone", _format_zone(zone)),
        ("Altitude", alt_str),
        ("Battery", bat_str),
        ("Status", status.capitalize()),
    )
    cells_html = "".join(
        f'<div class="telemetry-cell">'
        f'<div class="telemetry-label">{html.escape(label)}</div>'
        f'<div class="telemetry-value">{html.escape(value)}</div>'
        f"</div>"
        for label, value in cells
    )
    st.markdown(f'<div class="telemetry-bar">{cells_html}</div>', unsafe_allow_html=True)


def _render_alert_card(alert: dict[str, Any]) -> None:
    """Render a clean alert card without internal engine tags."""
    severity_key = str(alert.get("severity", "LOW")).upper()
    severity_label = _format_severity(severity_key)
    alert_label = _format_alert_type(alert.get("alert_type", "ALERT"))
    zone_label = _format_zone(alert.get("zone", "unknown"))
    timestamp_label = _format_timestamp(alert.get("timestamp", ""))
    frame_id = int(alert.get("frame_id", 0))
    message = _format_timestamp(alert.get("message", ""))
    phone_status = "Yes" if alert.get("phone_notified") else "No"

    sev_fg, sev_bg = SEVERITY_COLORS.get(severity_key, SEVERITY_COLORS["LOW"])
    sev_tag = _format_tag(severity_label, sev_fg, sev_bg)

    st.markdown(
        f'<div class="alert-card" style="border-left:3px solid {sev_fg};">'
        f'<div class="alert-top">{sev_tag}'
        f'<span class="alert-type-text">{html.escape(alert_label)}</span></div>'
        f'<div class="alert-message">{html.escape(message)}</div>'
        f'<div class="alert-meta">'
        f"Frame {frame_id:02d} · {html.escape(timestamp_label)} · "
        f"{html.escape(zone_label)} · Phone notified: {phone_status}"
        f"</div></div>",
        unsafe_allow_html=True,
    )


def _set_sample_question(question: str) -> None:
    """Populate the Q&A text input cleanly via a Streamlit button callback."""
    st.session_state["qa_question"] = question


def _change_page(delta: int, total_pages: int) -> None:
    """Step Search Frames pagination safely within [1, total_pages]."""
    current = int(st.session_state.get("fts_page", 1))
    st.session_state["fts_page"] = max(1, min(total_pages, current + delta))


def _render_sidebar(clips: list[str]) -> tuple[str, bool, bool, Any]:
    """Render sidebar controls and return (clip, offline, send_phone, counts_slot)."""
    with st.sidebar:
        st.subheader("Controls")
        selected_clip = st.selectbox("Video clip", clips, index=0)
        st.divider()

        simulate_offline = st.toggle(
            "Offline simulation",
            value=False,
            help=(
                "Run alerts, summaries, and Q&A without an internet connection "
                "using the built-in backup rules"
            ),
        )
        send_phone_enabled = st.toggle(
            "Send phone alerts",
            value=False,
            help=(
                "Turn on to show a button for sending high-severity alerts "
                "to your phone. Alerts are never sent automatically"
            ),
        )
        st.divider()
        counts_slot = st.empty()
    return selected_clip, simulate_offline, send_phone_enabled, counts_slot


def _update_sidebar_counts(
    counts_slot: Any,
    frame_count: int,
    alert_count: int,
) -> None:
    """Populate the sidebar with only frame and alert counts."""
    counts_slot.markdown(
        f'<div class="sidebar-meta">Frames: {frame_count} · Alerts: {alert_count}</div>',
        unsafe_allow_html=True,
    )


def _render_inspector(clip_id: str, clip_frames: list[dict[str, Any]]) -> None:
    """Render video playback paired with the drone status and frame view."""
    video_col, telem_col = st.columns([1.1, 1.0], gap="large")

    with video_col:
        st.subheader("Video")
        video_path = VIDEOS_DIR / f"{clip_id}.mp4"
        if video_path.is_file():
            st.video(str(video_path))
        else:
            st.warning(f"Video file not found: {video_path.as_posix()}")

    with telem_col:
        st.subheader("Drone Status & Frame")
        if not clip_frames:
            st.info("No frames available for this clip")
            return

        if len(clip_frames) == 1:
            selected_idx = 0
        else:
            selected_idx = st.slider(
                "Frame",
                min_value=0,
                max_value=len(clip_frames) - 1,
                value=0,
                key=f"frame_slider_{clip_id}",
            )

        frame = clip_frames[selected_idx]
        telemetry = _parse_telemetry(frame)
        zone = str(telemetry.get("zone") or frame.get("zone") or "unknown")
        altitude = telemetry.get("altitude_m")
        battery = telemetry.get("battery_pct")
        status = str(telemetry.get("status") or "hovering")
        timestamp = _format_timestamp(
            frame.get("timestamp") or telemetry.get("timestamp") or ""
        )
        frame_id = int(frame.get("frame_id", 0))
        activity = str(frame.get("activity", "unknown")).replace("_", " ").capitalize()

        _render_telemetry_bar(zone, altitude, battery, status)
        st.markdown(
            f'<div class="mono-line">Frame {frame_id:02d} · '
            f"{html.escape(timestamp)} · {html.escape(activity)}</div>",
            unsafe_allow_html=True,
        )

        thumb_path = Path(str(frame.get("thumbnail_path", "")))
        if thumb_path.is_file():
            st.image(str(thumb_path), use_container_width=True)
        else:
            st.caption(f"Thumbnail unavailable: {thumb_path.as_posix()}")

        yolo_objs = ", ".join(frame.get("yolo_objects") or []) or "None"
        vlm_objs = ", ".join(frame.get("vlm_objects") or []) or "None"
        desc = _format_timestamp(frame.get("description") or "N/A")
        st.markdown(
            f'<div class="inspector-meta">'
            f"<strong>Detected objects</strong>: {html.escape(yolo_objs)}<br/>"
            f"<strong>AI detected objects</strong>: {html.escape(vlm_objs)}<br/>"
            f"<strong>Description</strong>: {html.escape(desc)}"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_alerts_section(
    clip_id: str,
    display_alerts: list[dict[str, Any]],
    send_phone_enabled: bool,
) -> None:
    """Render plain-English alerts and optional phone notification button."""
    st.subheader("Alerts")

    high_alerts = [
        a for a in display_alerts if str(a.get("severity", "")).upper() == "HIGH"
    ]
    if send_phone_enabled:
        if high_alerts:
            if st.button(
                "Send High Alert to Phone",
                type="primary",
                key=f"push_high_{clip_id}",
            ):
                sent_count = sum(
                    1
                    for alert in high_alerts
                    if send_phone_alert(alert, enable_phone_alerts=True)
                )
                if sent_count > 0:
                    st.success(
                        f"Sent {sent_count}/{len(high_alerts)} alert notification(s) "
                        "to your phone"
                    )
                else:
                    st.warning(
                        "Could not send the phone alert. Check your alert settings "
                        "and try again"
                    )
        else:
            st.caption("No high-severity alerts on this clip to send")

    if not display_alerts:
        st.info(f"No alerts recorded for {clip_id}")
        return

    for alert in display_alerts:
        _render_alert_card(alert)


def _render_search_tab(db_path: Path, selected_clip: str) -> None:
    """Render frame search with uniform-height 3-column thumbnail cards."""
    st.subheader("Search Frames")
    c1, c2, c3 = st.columns([2.2, 1.0, 1.1], vertical_alignment="bottom")
    with c1:
        query = st.text_input(
            "Search",
            placeholder="person, hoodie, car, loitering, main gate",
            key="fts_search_query",
        )
    with c2:
        scope = st.selectbox(
            "Scope",
            ["Current clip", "All clips"],
            index=0,
            key="fts_search_scope",
        )
    with c3:
        only_detected = st.checkbox(
            "Detections only",
            value=False,
            key="fts_only_detected",
        )

    clip_filter = selected_clip if scope == "Current clip" else None
    matches = search_frames(db_path, query, clip_id=clip_filter)
    if only_detected:
        matches = [m for m in matches if m.get("yolo_objects") or m.get("vlm_objects")]

    filter_sig = (query.strip(), scope, only_detected, clip_filter or "ALL")
    if st.session_state.get("fts_filter_sig") != filter_sig:
        st.session_state["fts_filter_sig"] = filter_sig
        st.session_state["fts_page"] = 1

    total_matches = len(matches)
    if total_matches == 0:
        st.info("No frames matched your search")
        return

    total_pages = max(1, math.ceil(total_matches / FRAMES_PER_PAGE))
    current_page = max(1, min(total_pages, int(st.session_state.get("fts_page", 1))))
    st.session_state["fts_page"] = current_page

    start_idx = (current_page - 1) * FRAMES_PER_PAGE
    end_idx = min(total_matches, start_idx + FRAMES_PER_PAGE)
    page_items = matches[start_idx:end_idx]

    nav_left, nav_mid, nav_right = st.columns([1.0, 2.2, 1.0], vertical_alignment="center")
    with nav_left:
        st.button(
            "Previous",
            on_click=_change_page,
            args=(-1, total_pages),
            disabled=current_page <= 1,
            use_container_width=True,
            key="fts_prev",
        )
    with nav_mid:
        st.markdown(
            f'<div class="mono-line" style="text-align:center;margin:0;">'
            f"Showing {start_idx + 1}–{end_idx} of {total_matches} · "
            f"Page {current_page} / {total_pages}</div>",
            unsafe_allow_html=True,
        )
    with nav_right:
        st.button(
            "Next",
            on_click=_change_page,
            args=(1, total_pages),
            disabled=current_page >= total_pages,
            use_container_width=True,
            key="fts_next",
        )

    cols_per_row = 3
    for row_start in range(0, len(page_items), cols_per_row):
        row_items = page_items[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for col, frame in zip(cols, row_items):
            with col:
                with st.container(border=True, height=FRAME_CARD_HEIGHT):
                    thumb = Path(str(frame.get("thumbnail_path", "")))
                    if thumb.is_file():
                        st.image(str(thumb), use_container_width=True)
                    else:
                        st.caption(f"Missing thumbnail: {thumb.as_posix()}")

                    clip_lbl = html.escape(str(frame.get("clip_id", "")))
                    fid = int(frame.get("frame_id", 0))
                    ts = html.escape(_format_timestamp(frame.get("timestamp", "")))
                    zone = html.escape(_format_zone(frame.get("zone", "")))
                    activity = html.escape(
                        str(frame.get("activity", "unknown")).replace("_", " ").capitalize()
                    )
                    yolo_raw = ", ".join(frame.get("yolo_objects") or []) or "None"
                    vlm_raw = ", ".join(frame.get("vlm_objects") or []) or "None"
                    desc_raw = _format_timestamp(frame.get("description", ""))

                    yolo_str = html.escape(yolo_raw)
                    vlm_str = html.escape(vlm_raw)
                    desc = html.escape(desc_raw)

                    st.markdown(
                        f'<div class="frame-meta-head">'
                        f"<span>{clip_lbl} · Frame {fid:02d}</span>"
                        f'<span style="color:#8f96a3;font-weight:400;font-size:12px;">'
                        f"{activity}</span>"
                        f"</div>"
                        f'<div class="frame-meta-time">{ts} · {zone}</div>'
                        f'<div class="frame-meta-line" title="{yolo_str}">'
                        f'<span class="lbl">Detected objects:</span> {yolo_str}</div>'
                        f'<div class="frame-meta-line" title="{vlm_str}">'
                        f'<span class="lbl">AI detected objects:</span> {vlm_str}</div>'
                        f'<div class="frame-meta-desc" title="{desc}">{desc}</div>',
                        unsafe_allow_html=True,
                    )


def _render_qa_tab(
    selected_clip: str,
    clip_frames: list[dict[str, Any]],
    clip_alerts: list[dict[str, Any]],
    all_frames: list[dict[str, Any]],
    all_alerts: list[dict[str, Any]],
    simulate_offline: bool,
) -> None:
    """Render follow-up Q&A with clean answer formatting and session caching."""
    st.subheader("Q&A")
    st.caption("Sample questions")
    btn_cols = st.columns(len(SAMPLE_QUESTIONS), gap="small")
    for col, sample_q in zip(btn_cols, SAMPLE_QUESTIONS):
        with col:
            st.button(
                sample_q,
                on_click=_set_sample_question,
                args=(sample_q,),
                use_container_width=True,
            )

    if "qa_question" not in st.session_state:
        st.session_state["qa_question"] = ""

    q_col, scope_col = st.columns([3.0, 1.0], vertical_alignment="bottom")
    with q_col:
        question = st.text_input(
            "Question",
            placeholder="Ask about timestamps, objects, or alerts",
            key="qa_question",
        )
    with scope_col:
        qa_scope = st.selectbox(
            "Context",
            ["All clips", "Current clip"],
            index=0,
            key="qa_scope",
        )

    ask_clicked = st.button("Ask", type="primary")
    cleaned_question = question.strip()
    cache_key = (
        cleaned_question,
        qa_scope,
        selected_clip if qa_scope == "Current clip" else "ALL",
        simulate_offline,
    )

    if ask_clicked:
        if not cleaned_question:
            st.warning("Enter a question or pick one of the sample prompts above")
        else:
            qa_frames = clip_frames if qa_scope == "Current clip" else all_frames
            qa_alerts = clip_alerts if qa_scope == "Current clip" else all_alerts
            with st.spinner("Searching..."):
                answer = answer_followup_question(
                    cleaned_question,
                    qa_frames,
                    qa_alerts,
                    offline=simulate_offline,
                )
            st.session_state["qa_last_key"] = cache_key
            st.session_state["qa_last_answer"] = answer

    if st.session_state.get("qa_last_key") == cache_key and st.session_state.get(
        "qa_last_answer"
    ):
        with st.container(border=True):
            st.markdown(_format_qa_markdown(str(st.session_state["qa_last_answer"])))


def main() -> None:
    """Entrypoint for the Drone Security Streamlit application."""
    st.set_page_config(
        page_title="Drone Security",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _configure_secrets()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    db_path = Path(DEFAULT_DB_PATH)
    if not db_path.is_file():
        st.title("Drone Security")
        st.warning(
            f"Indexed database not found at {db_path.as_posix()} — run "
            "`python -m src.pipeline` (or `python -m src.pipeline --offline`) and refresh"
        )
        return

    clips = _discover_clips(db_path)
    selected_clip, simulate_offline, send_phone_enabled, counts_slot = _render_sidebar(clips)

    all_frames = get_frames(db_path)
    all_alerts = get_alerts(db_path)
    clip_frames = [f for f in all_frames if f.get("clip_id") == selected_clip]

    if simulate_offline:
        display_alerts = evaluate_clip_alerts(
            clip_frames,
            offline=True,
            enable_phone_alerts=False,
        )
        summary_text = summarize_clip(
            selected_clip, clip_frames, display_alerts, offline=True
        )
    else:
        display_alerts = [a for a in all_alerts if a.get("clip_id") == selected_clip]
        saved_summary = get_summary(db_path, selected_clip)
        if saved_summary and saved_summary.get("one_sentence_summary"):
            summary_text = str(saved_summary["one_sentence_summary"])
        else:
            summary_text = summarize_clip(
                selected_clip, clip_frames, display_alerts, offline=True
            )

    _update_sidebar_counts(
        counts_slot,
        frame_count=len(clip_frames),
        alert_count=len(display_alerts),
    )

    has_high = any(str(a.get("severity", "")).upper() == "HIGH" for a in display_alerts)
    _render_header(selected_clip, len(clip_frames))
    _render_summary_banner(summary_text, has_high_alert=has_high)

    tab_live, tab_index, tab_qa = st.tabs(
        ["Video & Alerts", "Search Frames", "Q&A"]
    )
    with tab_live:
        _render_inspector(selected_clip, clip_frames)
        st.divider()
        _render_alerts_section(selected_clip, display_alerts, send_phone_enabled)
    with tab_index:
        _render_search_tab(db_path, selected_clip)
    with tab_qa:
        _render_qa_tab(
            selected_clip,
            clip_frames,
            display_alerts,
            all_frames,
            all_alerts,
            simulate_offline,
        )


if __name__ == "__main__":
    main()
