from __future__ import annotations

import json
import sys
from datetime import datetime, time as datetime_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = PROJECT_ROOT / "phase3_system"
if str(PHASE3_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE3_DIR))

from dashboard.data_service import (
    DashboardDataService,
    VM_NAMES,
    allocation_summary,
    load_lstm,
    verified_successful_actions,
    verified_initial_allocations,
)


VM_COLORS = {
    "testvm1": "#49a8ff",
    "testvm2": "#b17cff",
    "testvm3": "#42d6b3",
}


st.set_page_config(
    page_title="AI-Powered Proactive VM Memory Optimization",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #08111f; color: #edf4ff; }
    [data-testid="stHeader"] { background: rgba(8,17,31,.96); }
    [data-testid="stSidebar"] { background: #0d1a2b; }
    [data-testid="stMetric"] {
      background: #101d2e; border: 1px solid #1f3552; padding: 12px;
      border-radius: 10px; min-height: 104px;
    }
    [data-testid="stMetricLabel"] p { font-size: .88rem; }
    [data-testid="stMetricValue"] { font-size: 1.65rem; }
    h1, h2, h3 { color: #f3f7ff !important; }
    [data-testid="stCaptionContainer"] { color: #a7b9d1; }
    .status-ok { color:#45d483; font-weight:700; }
    .status-warn { color:#ffc857; font-weight:700; }
    .status-critical { color:#ff7777; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_dashboard_service() -> DashboardDataService:
    return DashboardDataService()


SERVICE = get_dashboard_service()


with st.sidebar:
    st.title("Monitoring Control")
    auto_refresh = st.toggle(
        "Live auto-refresh",
        value=True,
        key="dashboard_auto_refresh",
        help="Refresh live telemetry and reload appended CSV/JSONL records automatically.",
    )
    refresh_seconds = st.slider(
        "Refresh interval (seconds)", min_value=5, max_value=60, value=5, step=5,
        key="dashboard_refresh_seconds",
        help="The dashboard samples through the existing collector. It does not launch another collector process.",
    )
    if st.button("Refresh now", use_container_width=True):
        st.rerun()
    selected_vm = st.selectbox(
        "VM selection", ["All VMs", *VM_NAMES], key="dashboard_vm_selection"
    )
    st.caption(
        "Read-only dashboard. It never invokes the actuator or changes VM memory."
    )


def is_missing(value) -> bool:
    return value is None or pd.isna(value)


def fmt_mib(value) -> str:
    return "N/A" if is_missing(value) else f"{float(value):,.1f} MiB"


def fmt_gib(value) -> str:
    return "N/A" if is_missing(value) else f"{float(value) / 1024.0:,.2f} GiB"


def format_timestamp_ist(value) -> str:
    if is_missing(value):
        return "N/A"
    try:
        timestamp = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(timestamp):
            return "N/A"
        return timestamp.tz_convert("Asia/Kolkata").strftime(
            "%Y-%m-%d %H:%M:%S IST"
        )
    except (TypeError, ValueError, OverflowError):
        return "N/A"


def age_seconds(timestamp) -> float | None:
    if is_missing(timestamp):
        return None
    try:
        timestamp = pd.to_datetime(timestamp, utc=True)
        return max(0.0, (pd.Timestamp.now(tz="UTC") - timestamp).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def status_badge(label: str, tone: str = "ok") -> str:
    css_class = {
        "ok": "status-ok",
        "warn": "status-warn",
        "critical": "status-critical",
    }.get(tone, "status-warn")
    return f'<span class="{css_class}">{label}</span>'


def selected_rows(frame: pd.DataFrame, vm_name: str) -> pd.DataFrame:
    if frame.empty or vm_name == "All VMs" or "vm_id" not in frame:
        return frame
    return frame.loc[frame["vm_id"] == vm_name]


def line_with_time_gaps(
    frame: pd.DataFrame,
    value_column: str,
    max_gap_seconds: float | None = None,
) -> tuple[list, list]:
    ordered = frame.sort_values("timestamp")
    x_values, y_values = [], []
    previous_timestamp = None
    expected_interval = None
    if "elapsed_seconds_since_previous_sample" in ordered:
        recorded_intervals = pd.to_numeric(
            ordered["elapsed_seconds_since_previous_sample"], errors="coerce"
        )
        recorded_intervals = recorded_intervals[recorded_intervals > 0]
        if not recorded_intervals.empty:
            expected_interval = float(recorded_intervals.median())
    if expected_interval is None:
        observed_intervals = ordered["timestamp"].diff().dt.total_seconds()
        observed_intervals = observed_intervals[observed_intervals > 0]
        expected_interval = (
            float(observed_intervals.median()) if not observed_intervals.empty else 5.0
        )
    gap_threshold = (
        max_gap_seconds
        if max_gap_seconds is not None
        else max(expected_interval * 1.5, expected_interval + 2.0)
    )
    for row in ordered.itertuples(index=False):
        timestamp = getattr(row, "timestamp")
        value = getattr(row, value_column)
        plot_timestamp = pd.to_datetime(timestamp, utc=True, errors="coerce")
        if not pd.isna(plot_timestamp):
            plot_timestamp = plot_timestamp.tz_convert("Asia/Kolkata").tz_localize(None)
        if (
            previous_timestamp is not None
            and (timestamp - previous_timestamp).total_seconds() > gap_threshold
        ):
            x_values.append(plot_timestamp)
            y_values.append(None)
        x_values.append(plot_timestamp)
        y_values.append(None if is_missing(value) else float(value))
        previous_timestamp = timestamp
    return x_values, y_values


def memory_timeseries(
    history: pd.DataFrame,
    evaluations: pd.DataFrame,
    vm_rows: list[dict],
    vm_filter: str = "All VMs",
) -> go.Figure:
    figure = go.Figure()
    colors = {
        "allocated": "#b7c8dc",
    }
    dashes = ("solid", "dash", "dot")
    names = [vm_filter] if vm_filter != "All VMs" else VM_NAMES
    show_detail_series = vm_filter != "All VMs"
    for index, name in enumerate(names):
        all_vm_history = (
            history.loc[history["vm_id"] == name]
            .sort_values("timestamp", kind="stable")
            if not history.empty
            else pd.DataFrame()
        )
        if show_detail_series and {"phase", "timestamp"}.issubset(all_vm_history):
            phase_rows = all_vm_history.dropna(subset=["phase", "timestamp"])
            phase_rows = phase_rows.sort_values("timestamp", kind="stable")
            phase_rows = phase_rows.loc[
                phase_rows["phase"].astype(str)
                .ne(phase_rows["phase"].astype(str).shift())
            ]
            for phase_row in phase_rows.itertuples(index=False):
                phase_timestamp = pd.to_datetime(
                    phase_row.timestamp, utc=True, errors="coerce"
                )
                if pd.isna(phase_timestamp):
                    continue
                phase_timestamp = (
                    phase_timestamp.tz_convert("Asia/Kolkata").tz_localize(None)
                )
                figure.add_vline(
                    x=phase_timestamp,
                    line_width=1,
                    line_dash="dot",
                    line_color="#66778c",
                    annotation_text=f"{name}: {phase_row.phase}",
                    annotation_position="top",
                    annotation_font_size=9,
                )
        experiment_groups = (
            all_vm_history.groupby("experiment_id", sort=False, dropna=False)
            if "experiment_id" in all_vm_history
            else [(None, all_vm_history)]
        )
        for experiment_index, (experiment_id, vm_history) in enumerate(experiment_groups):
            vm_history = vm_history.drop_duplicates(
                ["timestamp"], keep="last"
            ).sort_values("timestamp", kind="stable")
            run_suffix = ""
            if not is_missing(experiment_id) and all_vm_history[
                "experiment_id"
            ].nunique(dropna=False) > 1:
                first_time = pd.to_datetime(
                    vm_history["timestamp"].min(), utc=True, errors="coerce"
                )
                run_suffix = (
                    f" · {first_time.tz_convert('Asia/Kolkata').strftime('%b %d %H:%M IST')}"
                    if not pd.isna(first_time)
                    else " · historical run"
                )
            dash = dashes[(index + experiment_index) % len(dashes)]
            if (
                "guest_memory_used_mib" in vm_history
                and vm_history["guest_memory_used_mib"].notna().any()
            ):
                x_values, y_values = line_with_time_gaps(
                    vm_history, "guest_memory_used_mib"
                )
                figure.add_trace(
                    go.Scatter(
                        x=x_values,
                        y=y_values,
                        mode="lines",
                        name=f"{name} · Guest used{run_suffix}",
                        legendgroup=f"{name}-actual",
                        line=dict(color=VM_COLORS.get(name, "#49a8ff"), dash=dash, width=2),
                        connectgaps=False,
                        hovertemplate="%{x|%Y-%m-%d %H:%M:%S IST}<br>Guest used: %{y:.1f} MiB<extra>%{fullData.name}</extra>",
                    )
                )
            if show_detail_series:
                allocation_history = vm_history.dropna(
                    subset=["current_allocation_mib"]
                ) if "current_allocation_mib" in vm_history else pd.DataFrame()
                if not allocation_history.empty:
                    x_values, y_values = line_with_time_gaps(
                        allocation_history, "current_allocation_mib"
                    )
                    figure.add_trace(
                        go.Scatter(
                            x=x_values,
                            y=y_values,
                            mode="lines",
                            name=f"{name} · Allocated{run_suffix}",
                            legendgroup=f"{name}-allocation",
                            line=dict(color=colors["allocated"], width=1.6, dash="dot"),
                            connectgaps=False,
                            hovertemplate="%{x|%Y-%m-%d %H:%M:%S IST}<br>Libvirt assigned: %{y:.1f} MiB<extra>%{fullData.name}</extra>",
                        )
                    )
        forecast_rows = (
            evaluations.loc[evaluations["vm_id"] == name]
            if show_detail_series and not evaluations.empty
            else pd.DataFrame()
        )
        if not forecast_rows.empty:
            forecast_plot_rows = forecast_rows[
                ["target_timestamp", "predicted_memory_mib"]
            ].rename(
                columns={"target_timestamp": "timestamp"}
            )
            forecast_x, forecast_y = line_with_time_gaps(
                forecast_plot_rows,
                "predicted_memory_mib",
                max_gap_seconds=15,
            )
            figure.add_trace(
                go.Scatter(
                    x=forecast_x,
                    y=forecast_y,
                    mode="lines+markers",
                    name=f"{name} · LSTM forecast",
                    legendgroup=f"{name}-prediction",
                    line=dict(color=VM_COLORS.get(name, "#49a8ff"), dash="dash", width=2),
                    marker=dict(size=5),
                    connectgaps=False,
                    hovertemplate="%{x|%Y-%m-%d %H:%M:%S}<br>LSTM forecast: %{y:.1f} MiB<extra>%{fullData.name}</extra>",
                )
            )
        current = next((row for row in vm_rows if row["vm_id"] == name), None)
        if show_detail_series and current and current["prediction"]["predicted_mib"] is not None:
            prediction = current["prediction"]
            figure.add_trace(
                go.Scatter(
                    x=[
                        pd.to_datetime(
                            prediction["target_timestamp"], utc=True, errors="coerce"
                        )
                        .tz_convert("Asia/Kolkata")
                        .tz_localize(None)
                    ],
                    y=[prediction["predicted_mib"]],
                    mode="markers",
                    name=f"{name} · Latest forecast",
                    legendgroup=f"{name}-prediction",
                    marker=dict(color=VM_COLORS.get(name, "#49a8ff"), size=12, symbol="diamond"),
                    hovertemplate=(
                        f"{name}<br>Input timestamp (IST): {format_timestamp_ist(prediction['timestamp'])}<br>"
                        "Forecast target (IST): %{x|%Y-%m-%d %H:%M:%S}<br>"
                        "Predicted demand: %{y:.1f} MiB<extra></extra>"
                    ),
                )
            )
    figure.update_layout(
        template="plotly_dark",
        height=360,
        margin=dict(l=20, r=20, t=55, b=35),
        paper_bgcolor="#0b1626",
        plot_bgcolor="#0b1626",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0),
        xaxis_title="Sample timestamp (IST)",
        yaxis_title="Memory (MiB)",
        hovermode="x unified",
    )
    figure.update_xaxes(type="date", showgrid=True, gridcolor="#1b2b40")
    figure.update_yaxes(showgrid=True, gridcolor="#1b2b40", rangemode="tozero")
    return figure


def historical_metric_chart(
    history: pd.DataFrame,
    value_column: str,
    title: str,
    y_axis_title: str,
    vm_filter: str = "All VMs",
) -> go.Figure:
    figure = go.Figure()
    rows = selected_rows(history, vm_filter).copy()
    if not rows.empty and value_column in rows:
        rows[value_column] = pd.to_numeric(rows[value_column], errors="coerce")
        group_columns = ["vm_id"]
        if "experiment_id" in rows:
            group_columns.append("experiment_id")
        for key, group in rows.groupby(group_columns, sort=True, dropna=False):
            vm_name = key[0] if isinstance(key, tuple) else key
            experiment = (
                group["experiment_label"].dropna().iloc[0]
                if "experiment_label" in group
                and group["experiment_label"].notna().any()
                else key[1]
                if isinstance(key, tuple) and len(key) > 1
                else None
            )
            suffix = f" · {experiment}" if not is_missing(experiment) else ""
            group = group.sort_values("timestamp")
            if group[value_column].notna().sum() == 0:
                continue
            x_values, y_values = line_with_time_gaps(group, value_column)
            figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="lines",
                    name=f"{vm_name}{suffix}",
                    connectgaps=False,
                    hovertemplate="%{x|%Y-%m-%d %H:%M:%S}<br>%{y:.2f}<extra>%{fullData.name}</extra>",
                )
            )
    figure.update_layout(
        template="plotly_dark",
        title=title,
        height=340,
        paper_bgcolor="#0b1626",
        plot_bgcolor="#0b1626",
        xaxis_title="Experiment timestamp (IST)",
        yaxis_title=y_axis_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    figure.update_xaxes(type="date", showgrid=True, gridcolor="#1b2b40")
    figure.update_yaxes(showgrid=True, gridcolor="#1b2b40")
    return figure


def phase_comparison_chart(history: pd.DataFrame, vm_filter: str = "All VMs") -> go.Figure:
    figure = go.Figure()
    rows = selected_rows(history, vm_filter).copy()
    if {"phase", "guest_memory_used_mib"}.issubset(rows.columns):
        rows["guest_memory_used_mib"] = pd.to_numeric(
            rows["guest_memory_used_mib"], errors="coerce"
        )
        rows = rows.dropna(subset=["phase", "guest_memory_used_mib"])
        for vm_name, group in rows.groupby("vm_id", sort=True):
            figure.add_trace(
                go.Box(
                    x=group["phase"],
                    y=group["guest_memory_used_mib"],
                    name=vm_name,
                    boxpoints=False,
                )
            )
    figure.update_layout(
        template="plotly_dark",
        title="Historical guest memory by workload phase",
        height=340,
        paper_bgcolor="#0b1626",
        plot_bgcolor="#0b1626",
        xaxis_title="Experiment phase",
        yaxis_title="Guest memory used (MiB)",
        boxmode="group",
    )
    return figure


def forecast_comparison(
    evaluations: pd.DataFrame, vm_filter: str = "All VMs"
) -> go.Figure:
    figure = go.Figure()
    rows = selected_rows(evaluations, vm_filter)
    if not rows.empty:
        group_columns = ["vm_id"]
        if "run_id" in rows:
            group_columns.append("run_id")
        for group_key, vm_rows in rows.groupby(group_columns, sort=True, dropna=False):
            name = group_key[0] if isinstance(group_key, tuple) else group_key
            run = group_key[1] if isinstance(group_key, tuple) and len(group_key) > 1 else None
            run_label = (
                vm_rows["experiment_label"].dropna().iloc[0]
                if "experiment_label" in vm_rows
                and vm_rows["experiment_label"].notna().any()
                else run
            )
            trace_suffix = f" · {run_label}" if not is_missing(run_label) else ""
            vm_color = VM_COLORS.get(name, "#49a8ff")
            vm_rows = vm_rows.sort_values("target_timestamp")
            plot_rows = vm_rows[
                ["target_timestamp", "actual_memory_mib", "predicted_memory_mib"]
            ].rename(columns={"target_timestamp": "timestamp"})
            actual_x, actual_y = line_with_time_gaps(
                plot_rows, "actual_memory_mib", max_gap_seconds=15
            )
            predicted_x, predicted_y = line_with_time_gaps(
                plot_rows, "predicted_memory_mib", max_gap_seconds=15
            )
            figure.add_trace(
                go.Scatter(
                    x=actual_x,
                    y=actual_y,
                    mode="lines+markers",
                    name=f"{name}{trace_suffix} · Actual",
                    line=dict(color="#49a8ff", width=2),
                    connectgaps=False,
                )
            )
            target_times = pd.to_datetime(
                vm_rows["target_timestamp"], utc=True, errors="coerce"
            ).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            observation_times = pd.to_datetime(
                vm_rows.get("actual_timestamp", vm_rows["timestamp"]),
                utc=True,
                errors="coerce",
            ).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.strftime(
                "%Y-%m-%d %H:%M:%S IST"
            )
            timing_deviation = pd.to_numeric(
                vm_rows.get(
                    "target_timing_error_seconds",
                    pd.Series(pd.NA, index=vm_rows.index),
                ),
                errors="coerce",
            )
            figure.add_trace(
                go.Scatter(
                    x=target_times,
                    y=pd.to_numeric(
                        vm_rows["predicted_memory_mib"], errors="coerce"
                    ),
                    mode="markers",
                    marker=dict(size=10, opacity=0.01),
                    customdata=np.column_stack(
                        [
                            observation_times.fillna("N/A"),
                            timing_deviation.astype("string").fillna("N/A"),
                            vm_rows.get(
                                "prediction_id",
                                pd.Series("", index=vm_rows.index),
                            ).astype(str),
                        ]
                    ),
                    hovertemplate=(
                        "Forecast target (IST): %{x|%Y-%m-%d %H:%M:%S}<br>"
                        "Actual observation (IST): %{customdata[0]}<br>"
                        "Target timing deviation: %{customdata[1]} s<br>"
                        "Prediction ID: %{customdata[2]}<extra></extra>"
                    ),
                    showlegend=False,
                    name=f"{name} evaluation details",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=predicted_x,
                    y=predicted_y,
                    mode="lines+markers",
                    name=f"{name}{trace_suffix} · LSTM prediction",
                    line=dict(color="#ff9b54", width=2, dash="dash"),
                    connectgaps=False,
                )
            )
    figure.update_layout(
        template="plotly_dark",
        title="Controller-recorded forecast evaluations",
        height=400,
        paper_bgcolor="#0b1626",
        plot_bgcolor="#0b1626",
        xaxis_title="Forecast target timestamp (IST)",
        yaxis_title="Guest memory (MiB)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    return figure


def prediction_history_chart(
    predictions: pd.DataFrame, vm_filter: str = "All VMs"
) -> go.Figure:
    figure = go.Figure()
    rows = selected_rows(predictions, vm_filter).copy()
    if not rows.empty:
        group_columns = ["vm_id"]
        if "source" in rows:
            group_columns.append("source")
        if "run_id" in rows:
            group_columns.append("run_id")
        for key, group in rows.groupby(group_columns, sort=True, dropna=False):
            vm_name = key[0] if isinstance(key, tuple) else key
            source = key[1] if isinstance(key, tuple) and len(key) > 1 else "controller"
            run_id = key[2] if isinstance(key, tuple) and len(key) > 2 else None
            run_label = (
                group["experiment_label"].dropna().iloc[0]
                if "experiment_label" in group
                and group["experiment_label"].notna().any()
                else run_id
            )
            suffix = f" · {run_label}" if not is_missing(run_label) else ""
            vm_color = VM_COLORS.get(vm_name, "#49a8ff")
            plot_rows = group[
                ["target_timestamp", "predicted_memory_mib"]
            ].rename(columns={"target_timestamp": "timestamp"})
            x_values, y_values = line_with_time_gaps(
                plot_rows, "predicted_memory_mib", max_gap_seconds=20
            )
            figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="lines+markers",
                    name=f"{vm_name} · {source}{suffix}",
                    connectgaps=False,
                    line=dict(color=vm_color, width=2),
                    hovertemplate="%{x|%Y-%m-%d %H:%M:%S}<br>LSTM prediction: %{y:.1f} MiB<extra>%{fullData.name}</extra>",
                )
            )
    figure.update_layout(
        template="plotly_dark",
        title="Controller-recorded LSTM prediction history",
        height=380,
        paper_bgcolor="#0b1626",
        plot_bgcolor="#0b1626",
        xaxis_title="Prediction target timestamp (IST)",
        yaxis_title="Predicted guest memory (MiB)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    return figure


def _ist_plot_time(value):
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return None
    return timestamp.tz_convert("Asia/Kolkata").tz_localize(None)


def memory_optimization_timeline(
    history: pd.DataFrame,
    evaluations: pd.DataFrame,
    verified_actions: pd.DataFrame,
    initial_allocations: pd.DataFrame,
    vm_filter: str = "All VMs",
) -> tuple[go.Figure | None, str | None]:
    """Build a single-run view from telemetry, target-time forecasts, and verified readbacks."""
    required_initial = {
        "timestamp",
        "vm_id",
        "initial_allocation_mib",
    }
    if history.empty or initial_allocations.empty or not required_initial.issubset(
        initial_allocations.columns
    ):
        return None, "A verified initial allocation is unavailable for this run."
    if evaluations.empty or not {
        "vm_id",
        "target_timestamp",
        "predicted_memory_mib",
    }.issubset(evaluations.columns):
        return None, "Target-timestamp forecast evaluations are unavailable for this run."

    actual = selected_rows(history, vm_filter).copy()
    initial = selected_rows(initial_allocations, vm_filter).copy()
    forecasts = selected_rows(evaluations, vm_filter).copy()
    actions = selected_rows(verified_actions, vm_filter).copy()
    if "guest_memory_used_mib" not in actual:
        return None, "Historical guest memory usage is unavailable for this run."

    actual["timestamp"] = pd.to_datetime(
        actual["timestamp"], utc=True, errors="coerce"
    )
    actual["guest_memory_used_mib"] = pd.to_numeric(
        actual["guest_memory_used_mib"], errors="coerce"
    )
    actual = actual.dropna(
        subset=["timestamp", "vm_id", "guest_memory_used_mib"]
    )
    if actual.empty:
        return None, "No valid historical guest memory samples are available."

    forecasts["target_timestamp"] = pd.to_datetime(
        forecasts["target_timestamp"], utc=True, errors="coerce"
    )
    forecasts["predicted_memory_mib"] = pd.to_numeric(
        forecasts["predicted_memory_mib"], errors="coerce"
    )
    forecasts = forecasts.dropna(
        subset=["vm_id", "target_timestamp", "predicted_memory_mib"]
    )
    if forecasts.empty:
        return None, "No valid forecasts with target timestamps are available."

    initial["timestamp"] = pd.to_datetime(
        initial["timestamp"], utc=True, errors="coerce"
    )
    initial["initial_allocation_mib"] = pd.to_numeric(
        initial["initial_allocation_mib"], errors="coerce"
    )
    initial = initial.dropna(
        subset=["timestamp", "vm_id", "initial_allocation_mib"]
    )
    names = sorted(actual["vm_id"].astype(str).unique())
    initial_by_vm = {
        str(row.vm_id): row
        for row in initial.sort_values("timestamp", kind="stable").itertuples()
    }
    if any(name not in initial_by_vm for name in names):
        return None, "A verified initial allocation is missing for one or more VMs in this selection."

    figure = go.Figure()
    plot_end = max(actual["timestamp"].max(), forecasts["target_timestamp"].max())
    for name in names:
        vm_actual = actual.loc[actual["vm_id"].astype(str) == name].copy()
        if "source" in vm_actual:
            vm_actual["_source_rank"] = vm_actual["source"].map(
                {
                    "Controller JSONL telemetry": 0,
                    "Historical experiment CSV": 1,
                }
            ).fillna(0)
            vm_actual = vm_actual.sort_values(
                ["timestamp", "_source_rank"], kind="stable"
            )
        else:
            vm_actual = vm_actual.sort_values("timestamp", kind="stable")
        vm_actual = vm_actual.drop_duplicates("timestamp", keep="last")
        actual_x, actual_y = line_with_time_gaps(
            vm_actual, "guest_memory_used_mib"
        )
        figure.add_trace(
            go.Scatter(
                x=actual_x,
                y=actual_y,
                mode="lines",
                name=f"{name} · Actual guest usage",
                line=dict(color="#49a8ff", width=2),
                connectgaps=False,
                hovertemplate=(
                    "%{x|%Y-%m-%d %H:%M:%S IST}<br>"
                    "Actual guest usage: %{y:.1f} MiB<extra>%{fullData.name}</extra>"
                ),
            )
        )

        vm_forecasts = forecasts.loc[
            forecasts["vm_id"].astype(str) == name
        ].sort_values("target_timestamp", kind="stable")
        forecast_plot = vm_forecasts[
            ["target_timestamp", "predicted_memory_mib"]
        ].rename(columns={"target_timestamp": "timestamp"})
        forecast_x, forecast_y = line_with_time_gaps(
            forecast_plot, "predicted_memory_mib", max_gap_seconds=15
        )
        figure.add_trace(
            go.Scatter(
                x=forecast_x,
                y=forecast_y,
                mode="lines+markers",
                name=f"{name} · LSTM predicted usage",
                line=dict(color="#ff9b54", width=2, dash="dash"),
                marker=dict(size=5),
                connectgaps=False,
                hovertemplate=(
                    "%{x|%Y-%m-%d %H:%M:%S IST}<br>"
                    "Predicted guest usage: %{y:.1f} MiB<extra>%{fullData.name}</extra>"
                ),
            )
        )

        vm_initial = initial_by_vm[name]
        vm_actions = actions.loc[
            actions["vm_id"].astype(str) == name
        ].copy()
        if not vm_actions.empty:
            vm_actions["timestamp"] = pd.to_datetime(
                vm_actions["timestamp"], utc=True, errors="coerce"
            )
            vm_actions["observed_mib"] = pd.to_numeric(
                vm_actions["observed_mib"], errors="coerce"
            )
            vm_actions = vm_actions.dropna(
                subset=["timestamp", "observed_mib"]
            ).sort_values("timestamp", kind="stable")
        if not vm_actions.empty:
            plot_end = max(plot_end, vm_actions["timestamp"].max())
        allocation_times = [vm_initial.timestamp]
        allocation_values = [float(vm_initial.initial_allocation_mib)]
        if not vm_actions.empty:
            allocation_times.extend(vm_actions["timestamp"].tolist())
            allocation_values.extend(vm_actions["observed_mib"].astype(float).tolist())
        if plot_end > allocation_times[-1]:
            allocation_times.append(plot_end)
            allocation_values.append(allocation_values[-1])
        figure.add_trace(
            go.Scatter(
                x=[_ist_plot_time(value) for value in allocation_times],
                y=allocation_values,
                mode="lines",
                name=f"{name} · Verified VM allocation",
                line=dict(color="#42d6b3", width=2.5, shape="hv"),
                connectgaps=False,
                hovertemplate=(
                    "%{x|%Y-%m-%d %H:%M:%S IST}<br>"
                    "Verified allocation: %{y:.1f} MiB<extra>%{fullData.name}</extra>"
                ),
            )
        )

        for action in vm_actions.itertuples(index=False):
            change = float(action.observed_mib) - float(action.previous_mib)
            label = f"{change:+.0f} MiB · verified"
            color = "#42d6b3" if change > 0 else "#ff7777"
            action_time = _ist_plot_time(action.timestamp)
            figure.add_annotation(
                x=action_time,
                y=float(action.observed_mib),
                text=label,
                showarrow=True,
                arrowhead=2,
                ax=0,
                ay=-28 if change > 0 else 28,
                font=dict(color=color, size=10),
                bgcolor="#0b1626",
                bordercolor=color,
            )
            figure.add_trace(
                go.Scatter(
                    x=[action_time],
                    y=[float(action.observed_mib)],
                    mode="markers",
                    marker=dict(color=color, size=8, symbol="diamond"),
                    name=f"{name} · Verified {action.action}",
                    legendgroup=f"{name}-verified-actions",
                    showlegend=False,
                    customdata=[
                        [
                            action.action,
                            float(action.previous_mib),
                            float(action.requested_mib),
                            float(action.observed_mib),
                            action.status,
                        ]
                    ],
                    hovertemplate=(
                        "%{x|%Y-%m-%d %H:%M:%S IST}<br>"
                        "Action: %{customdata[0]}<br>"
                        "Previous: %{customdata[1]:.1f} MiB<br>"
                        "Requested: %{customdata[2]:.1f} MiB<br>"
                        "Verified observed: %{customdata[3]:.1f} MiB<br>"
                        "Outcome: %{customdata[4]}<extra></extra>"
                    ),
                )
            )

        if len(names) == 1 and "phase" in vm_actual:
            phase_rows = vm_actual.dropna(subset=["phase"]).copy()
            phase_rows["phase"] = phase_rows["phase"].astype(str)
            phase_rows = phase_rows.loc[
                phase_rows["phase"].isin(["baseline", "workload", "recovery"])
            ].sort_values("timestamp", kind="stable")
            phase_rows = phase_rows.loc[
                phase_rows["phase"].ne(phase_rows["phase"].shift())
            ]
            if phase_rows["phase"].nunique() > 1:
                phase_times = phase_rows["timestamp"].tolist()
                last_interval = pd.to_numeric(
                    vm_actual.get(
                        "elapsed_seconds_since_previous_sample",
                        pd.Series(dtype=float),
                    ),
                    errors="coerce",
                ).dropna()
                phase_end = vm_actual["timestamp"].max() + pd.Timedelta(
                    seconds=float(last_interval.median())
                    if not last_interval.empty
                    else 5.0
                )
                phase_times.append(phase_end)
                phase_colors = {
                    "baseline": "#6b829d",
                    "workload": "#e6b450",
                    "recovery": "#687b91",
                }
                for index, phase_row in enumerate(phase_rows.itertuples()):
                    start = _ist_plot_time(phase_times[index])
                    end = _ist_plot_time(phase_times[index + 1])
                    figure.add_vrect(
                        x0=start,
                        x1=end,
                        fillcolor=phase_colors[phase_row.phase],
                        opacity=0.08,
                        line_width=0,
                        annotation_text=phase_row.phase,
                        annotation_position="top left",
                        annotation_font_color="#a7b9d1",
                    )

    figure.update_layout(
        template="plotly_dark",
        title="Memory optimization timeline",
        height=430,
        margin=dict(l=20, r=20, t=55, b=35),
        paper_bgcolor="#0b1626",
        plot_bgcolor="#0b1626",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0),
        xaxis_title="Timestamp (IST)",
        yaxis_title="Memory (MiB)",
        hovermode="x unified",
    )
    figure.update_xaxes(type="date", showgrid=True, gridcolor="#1b2b40")
    figure.update_yaxes(showgrid=True, gridcolor="#1b2b40", rangemode="tozero")
    return figure, None


def calculate_metrics(
    evaluations: pd.DataFrame, timing_tolerance_seconds: float | None = 5.0
) -> dict:
    empty_metrics = {
        "count": 0,
        "mae": None,
        "mse": None,
        "rmse": None,
        "mape": None,
        "r2": None,
        "mean_signed_error": None,
        "mean_timing_error_seconds": None,
        "timing_evaluated": 0,
        "timing_unavailable": 0,
        "within_timing_tolerance": 0,
        "outside_timing_tolerance": 0,
    }
    if evaluations.empty:
        return empty_metrics
    if not {"actual_memory_mib", "predicted_memory_mib"}.issubset(
        evaluations.columns
    ):
        return empty_metrics
    actual = pd.to_numeric(evaluations["actual_memory_mib"], errors="coerce").to_numpy()
    predicted = pd.to_numeric(evaluations["predicted_memory_mib"], errors="coerce").to_numpy()
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return empty_metrics
    error = predicted - actual
    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = 1.0 - float(np.sum(error**2)) / denominator if len(actual) >= 2 and denominator > 0 else None
    nonzero_actual = actual != 0
    mape = (
        float(np.mean(np.abs(error[nonzero_actual] / actual[nonzero_actual])) * 100.0)
        if nonzero_actual.any()
        else None
    )
    timing = pd.to_numeric(
        evaluations.get(
            "target_timing_error_seconds",
            pd.Series(pd.NA, index=evaluations.index),
        ),
        errors="coerce",
    )
    timing = timing[np.isfinite(timing)]
    return {
        "count": len(actual),
        "mae": float(np.mean(np.abs(error))),
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape": mape,
        "r2": r2,
        "mean_signed_error": float(np.mean(error)),
        "mean_timing_error_seconds": (
            float(timing.mean()) if not timing.empty else None
        ),
        "timing_evaluated": int(len(timing)),
        "timing_unavailable": int(len(evaluations) - len(timing)),
        "within_timing_tolerance": (
            int((timing.abs() <= timing_tolerance_seconds).sum())
            if timing_tolerance_seconds is not None
            else None
        ),
        "outside_timing_tolerance": (
            int((timing.abs() > timing_tolerance_seconds).sum())
            if timing_tolerance_seconds is not None
            else None
        ),
    }


def allocation_step_figures(
    records: pd.DataFrame,
    initial_allocations: pd.DataFrame | None = None,
    end_timestamp=None,
) -> tuple[go.Figure, go.Figure]:
    per_vm_figure = go.Figure()
    total_figure = go.Figure()
    if (
        records.empty
        or initial_allocations is None
        or initial_allocations.empty
        or not {
            "timestamp", "vm_id", "previous_mib", "observed_mib"
        }.issubset(records.columns)
        or not {
            "timestamp", "vm_id", "initial_allocation_mib"
        }.issubset(initial_allocations.columns)
    ):
        return per_vm_figure, total_figure
    rows = records.copy()
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], utc=True, errors="coerce")
    rows["previous_mib"] = pd.to_numeric(rows["previous_mib"], errors="coerce")
    rows["observed_mib"] = pd.to_numeric(rows["observed_mib"], errors="coerce")
    rows = rows.dropna(
        subset=["timestamp", "vm_id", "previous_mib", "observed_mib"]
    ).sort_values("timestamp", kind="stable")
    if rows.empty:
        return per_vm_figure, total_figure
    initial_rows = initial_allocations.copy()
    initial_rows["timestamp"] = pd.to_datetime(
        initial_rows["timestamp"], utc=True, errors="coerce"
    )
    initial_rows["initial_allocation_mib"] = pd.to_numeric(
        initial_rows["initial_allocation_mib"], errors="coerce"
    )
    initial_rows = initial_rows.dropna(
        subset=["timestamp", "vm_id", "initial_allocation_mib"]
    )
    initial_by_vm = {
        row.vm_id: row for row in initial_rows.itertuples(index=False)
    }
    action_vms = set(rows["vm_id"].astype(str))
    if any(vm_id not in initial_by_vm for vm_id in action_vms):
        return per_vm_figure, total_figure
    requested_end = pd.to_datetime(end_timestamp, utc=True, errors="coerce")
    if pd.isna(requested_end):
        requested_end = rows["timestamp"].max()
    state = {
        vm_id: float(initial_row.initial_allocation_mib)
        for vm_id, initial_row in initial_by_vm.items()
    }
    total_events = []
    total_y = []
    for vm_id, vm_rows in rows.groupby("vm_id", sort=True):
        vm_rows = vm_rows.sort_values("timestamp", kind="stable")
        initial_row = initial_by_vm[vm_id]
        initial = float(initial_row.initial_allocation_mib)
        vm_rows = vm_rows.loc[vm_rows["timestamp"] >= initial_row.timestamp]
        if vm_rows.empty:
            continue
        vm_end = max(requested_end, vm_rows["timestamp"].max())
        times = [initial_row.timestamp, *vm_rows["timestamp"].tolist()]
        values = [initial, *vm_rows["observed_mib"].astype(float).tolist()]
        if vm_end > times[-1]:
            times.append(vm_end)
            values.append(values[-1])
        x_values = [_ist_plot_time(value) for value in times]
        per_vm_figure.add_trace(
            go.Scatter(
                x=x_values,
                y=values,
                mode="lines",
                name=str(vm_id),
                line=dict(
                    color=VM_COLORS.get(vm_id, "#49a8ff"),
                    width=2,
                    shape="hv",
                ),
                hovertemplate="%{x|%Y-%m-%d %H:%M:%S IST}<br>Verified allocation: %{y:.1f} MiB<extra>%{fullData.name}</extra>",
            )
        )
        state[vm_id] = values[-1]
        total_events.extend(
            (row.timestamp, vm_id, float(row.observed_mib))
            for row in vm_rows.itertuples(index=False)
        )
    all_action_vms_have_baseline = action_vms.issubset(initial_by_vm)
    if all_action_vms_have_baseline and state:
        vm_names = sorted(state)
        initial_total = sum(
            float(initial_by_vm[vm].initial_allocation_mib) for vm in vm_names
        )
        current_state = {
            vm: float(initial_by_vm[vm].initial_allocation_mib)
            for vm in vm_names
        }
        total_times = [min(initial_by_vm[vm].timestamp for vm in vm_names)]
        total_values = [initial_total]
        for timestamp, vm_id, value in sorted(
            total_events, key=lambda item: item[0]
        ):
            current_state[vm_id] = value
            total_times.append(timestamp)
            total_values.append(sum(current_state.values()))
        total_end = max(
            requested_end,
            max((time for time, _, _ in total_events), default=total_times[-1]),
        )
        if total_end > total_times[-1]:
            total_times.append(total_end)
            total_values.append(total_values[-1])
        total_figure.add_trace(
            go.Scatter(
                x=[_ist_plot_time(value) for value in total_times],
                y=total_values,
                mode="lines",
                name="Total verified allocation",
                line=dict(color="#b7c8dc", width=2, shape="hv"),
                hovertemplate="%{x|%Y-%m-%d %H:%M:%S IST}<br>Total allocation: %{y:.1f} MiB<extra></extra>",
            )
        )
    focused_values = []
    for figure in (per_vm_figure, total_figure):
        for trace in figure.data:
            focused_values.extend(
                float(value) for value in trace.y if value is not None
            )
    y_range = None
    if focused_values:
        low, high = min(focused_values), max(focused_values)
        padding = max(64.0, (high - low) * 0.1)
        y_range = [max(0.0, low - padding), high + padding]
    for figure, title in (
        (per_vm_figure, "Verified allocation by VM"),
        (total_figure, "Total verified VM allocation"),
    ):
        figure.update_layout(
            template="plotly_dark",
            title=title,
            height=330,
            paper_bgcolor="#0b1626",
            plot_bgcolor="#0b1626",
            xaxis_title="Action timestamp (IST)",
            yaxis_title="Assigned memory (MiB)",
            hovermode="x unified",
        )
        figure.update_xaxes(type="date", showgrid=True, gridcolor="#1b2b40")
        figure.update_yaxes(
            showgrid=True,
            gridcolor="#1b2b40",
            range=y_range,
            title_text="Assigned memory (MiB)",
        )
    if per_vm_figure.data:
        for row in rows.itertuples(index=False):
            change = float(row.observed_mib) - float(row.previous_mib)
            per_vm_figure.add_annotation(
                x=_ist_plot_time(row.timestamp),
                y=float(row.observed_mib),
                text=f"{change:+.0f} MiB",
                showarrow=True,
                arrowhead=2,
                ax=0,
                ay=-26 if change > 0 else 26,
                font=dict(
                    color="#42d6b3" if change > 0 else "#ff7777",
                    size=10,
                ),
            )
    return per_vm_figure, total_figure


def _historical_csv_for_controller_run(
    history: pd.DataFrame,
    controller_events: pd.DataFrame,
    run_started_at,
    run_ended_at,
) -> pd.DataFrame:
    if history.empty or "timestamp" not in history or controller_events.empty:
        return history.iloc[0:0].copy()
    run_start = pd.to_datetime(run_started_at, utc=True, errors="coerce")
    run_end = pd.to_datetime(run_ended_at, utc=True, errors="coerce")
    if pd.isna(run_start) or pd.isna(run_end):
        return history.iloc[0:0].copy()

    events = controller_events
    controller_vms = (
        set(events["vm_id"].dropna().astype(str))
        if "vm_id" in events
        else set()
    )
    profiles = (
        set(events["workload_profile"].dropna().astype(str))
        if "workload_profile" in events
        else set()
    )
    candidate_history = history.copy()
    candidate_history["timestamp"] = pd.to_datetime(
        candidate_history["timestamp"], utc=True, errors="coerce"
    )
    candidate_history = candidate_history.dropna(
        subset=["timestamp", "vm_id"]
    )
    if candidate_history.empty:
        return history.iloc[0:0].copy()

    groups = (
        candidate_history.groupby("experiment_id", sort=False, dropna=False)
        if "experiment_id" in candidate_history
        else [(None, candidate_history)]
    )
    matches = []
    for _, candidate in groups:
        candidate_start = candidate["timestamp"].min()
        candidate_end = candidate["timestamp"].max()
        if (
            abs((candidate_start - run_start).total_seconds()) > 30
            or abs((candidate_end - run_end).total_seconds()) > 30
        ):
            continue
        candidate_vms = set(candidate["vm_id"].dropna().astype(str))
        if controller_vms and not controller_vms.intersection(candidate_vms):
            continue
        if profiles and "workload_profile" in candidate:
            candidate_profiles = set(
                candidate["workload_profile"].dropna().astype(str)
            )
            if candidate_profiles and not profiles.intersection(candidate_profiles):
                continue
        matches.append(candidate)

    if len(matches) != 1:
        return history.iloc[0:0].copy()
    return matches[0]


def _filter_timestamp_range(frame: pd.DataFrame, start_utc, end_utc) -> pd.DataFrame:
    if frame.empty or "timestamp" not in frame:
        return frame
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    return frame.loc[(timestamps >= start_utc) & (timestamps < end_utc)].copy()


@st.fragment(run_every=f"{refresh_seconds}s" if auto_refresh else None)
def render_dashboard() -> None:
    st.title("AI-Powered Proactive VM Memory Optimization")
    st.caption(
        "Live KVM/libvirt telemetry · Existing LSTM · Recorded controller decisions · Confirmed actuator results"
    )

    try:
        all_historical_csv = SERVICE.read_history(limit=50000)
        all_controller_events, log_errors = SERVICE.controller_events()
        history, live_errors = SERVICE.combine_live_and_history(
            limit=50000, csv_history=all_historical_csv
        )
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f"Dashboard data could not be loaded: {exc}")
        return

    catalog: dict[str, dict] = {}
    if not all_controller_events.empty:
        controller_runs = all_controller_events.dropna(
            subset=["experiment_id"]
        ).groupby("experiment_id", sort=False)
        for experiment_id, run in controller_runs:
            catalog[str(experiment_id)] = {
                "label": str(run["experiment_label"].dropna().iloc[0])
                if run["experiment_label"].notna().any()
                else str(experiment_id),
                "kind": "controller",
                "mode": str(run["mode"].dropna().iloc[0])
                if run["mode"].notna().any()
                else "unknown",
                "started_at": run["timestamp"].min(),
                "ended_at": run["timestamp"].max(),
                "source": str(run["source"].dropna().iloc[0])
                if run["source"].notna().any()
                else "unknown log",
            }
    if not all_historical_csv.empty and "experiment_id" in all_historical_csv:
        csv_group_columns = (
            ["source_file", "experiment_id"]
            if "source_file" in all_historical_csv
            else ["experiment_id"]
        )
        for group_key, run in all_historical_csv.dropna(
            subset=["experiment_id"]
        ).groupby(csv_group_columns, sort=False, dropna=False):
            if len(csv_group_columns) == 2:
                source_file, experiment_id = group_key
            else:
                source_file = "historical telemetry"
                experiment_id = group_key
            catalog_key = f"csv::{source_file}::{experiment_id}"
            catalog[catalog_key] = {
                "label": (
                    f"{pd.to_datetime(run['timestamp'], utc=True).max().tz_convert('Asia/Kolkata').strftime('%b %d %H:%M IST')} · "
                    f"CSV · {run['workload_profile'].dropna().iloc[-1] if 'workload_profile' in run and run['workload_profile'].notna().any() else 'experiment'} · "
                    f"{source_file}"
                ),
                "kind": "csv",
                "mode": "historical",
                "started_at": pd.to_datetime(run["timestamp"], utc=True).min(),
                "ended_at": pd.to_datetime(run["timestamp"], utc=True).max(),
                "source": source_file,
                "csv_experiment_id": str(experiment_id),
                "source_file": str(source_file),
            }

    latest_live_id = next(
        (
            key
            for key, _ in sorted(
                (
                    (key, meta)
                    for key, meta in catalog.items()
                    if meta["kind"] == "controller" and meta["mode"] == "live"
                ),
                key=lambda item: item[1]["started_at"],
                reverse=True,
            )
        ),
        None,
    )
    latest_dry_id = next(
        (
            key
            for key, _ in sorted(
                (
                    (key, meta)
                    for key, meta in catalog.items()
                    if meta["kind"] == "controller"
                    and meta["mode"] in {"dry_run", "dry-run"}
                ),
                key=lambda item: item[1]["started_at"],
                reverse=True,
            )
        ),
        None,
    )
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    with st.sidebar:
        st.subheader("Experiment scope")
        experiment_options = [
            "__latest_live__",
            "__latest_dry__",
            "__all__",
            *sorted(
                catalog,
                key=lambda key: catalog[key]["started_at"],
                reverse=True,
            ),
        ]
        experiment_labels = {
            "__latest_live__": (
                "Latest live experiment"
                if latest_live_id
                else "Latest live experiment (none found)"
            ),
            "__latest_dry__": (
                "Latest dry-run experiment"
                if latest_dry_id
                else "Latest dry-run experiment (none found)"
            ),
            "__all__": "All historical experiments",
            **{
                key: (
                    f"{meta['label']} · run {key.rsplit('run-', 1)[-1]}"
                    if "::run-" in key
                    else meta["label"]
                )
                for key, meta in catalog.items()
            },
        }
        default_choice = (
            "__latest_live__"
            if latest_live_id
            else "__latest_dry__"
            if latest_dry_id
            else "__all__"
        )
        experiment_choice = st.selectbox(
            "Experiment",
            experiment_options,
            index=experiment_options.index(default_choice),
            format_func=lambda key: experiment_labels.get(key, key),
            key="dashboard_experiment_selection",
        )
        default_start = now_ist.date() - timedelta(days=30)
        selected_dates = st.date_input(
            "Time range (IST)",
            value=(default_start, now_ist.date()),
            key="dashboard_time_range",
        )
        st.caption(
            "Raw controller log names and event payloads are available in System Event Logs."
        )

    date_values = (
        selected_dates
        if isinstance(selected_dates, tuple)
        else (selected_dates, selected_dates)
    )
    range_start, range_end = (
        date_values[0],
        date_values[-1],
    ) if date_values else (now_ist.date() - timedelta(days=30), now_ist.date())
    start_utc = datetime.combine(
        range_start, datetime_time.min, tzinfo=ZoneInfo("Asia/Kolkata")
    ).astimezone(ZoneInfo("UTC"))
    end_utc = datetime.combine(
        range_end + timedelta(days=1),
        datetime_time.min,
        tzinfo=ZoneInfo("Asia/Kolkata"),
    ).astimezone(ZoneInfo("UTC"))

    selected_experiment_id = None
    selected_kind = None
    if experiment_choice == "__latest_live__":
        selected_experiment_id = latest_live_id
    elif experiment_choice == "__latest_dry__":
        selected_experiment_id = latest_dry_id
    elif experiment_choice != "__all__":
        selected_experiment_id = experiment_choice
        selected_kind = catalog.get(experiment_choice, {}).get("kind")
    if selected_experiment_id and selected_kind is None:
        selected_kind = catalog.get(selected_experiment_id, {}).get("kind")

    historical_csv = all_historical_csv.copy()
    controller_events = all_controller_events.copy()
    if experiment_choice != "__all__":
        if selected_kind == "controller" and not controller_events.empty:
            controller_events = controller_events.loc[
                controller_events["experiment_id"] == selected_experiment_id
            ].copy()
        else:
            controller_events = controller_events.iloc[0:0].copy()
        if selected_kind == "csv" and "experiment_id" in historical_csv:
            run_meta = catalog[selected_experiment_id]
            historical_csv = historical_csv.loc[
                (historical_csv["experiment_id"].astype(str) == run_meta["csv_experiment_id"])
                & (
                    historical_csv["source_file"].astype(str)
                    == run_meta["source_file"]
                    if "source_file" in historical_csv
                    else True
                )
            ].copy()
        elif selected_kind == "controller" and selected_experiment_id in catalog:
            run_meta = catalog[selected_experiment_id]
            historical_csv = _historical_csv_for_controller_run(
                historical_csv,
                controller_events,
                run_meta["started_at"],
                run_meta["ended_at"],
            )
    historical_csv = _filter_timestamp_range(historical_csv, start_utc, end_utc)
    controller_events = _filter_timestamp_range(
        controller_events, start_utc, end_utc
    )
    controller_telemetry = SERVICE.telemetry_history(controller_events)
    selected_historical_records = pd.concat(
        [historical_csv, controller_telemetry],
        ignore_index=True,
        sort=False,
    )
    history, _ = SERVICE.combine_live_and_history(
        limit=50000, csv_history=selected_historical_records
    )
    overview_history = selected_rows(selected_historical_records, selected_vm)

    host = SERVICE.host_memory()
    predictions = {
        name: SERVICE.predict(history, name) for name in VM_NAMES
    }
    vm_rows = []
    for name in VM_NAMES:
        vm_history = (
            history.loc[
                (history["vm_id"] == name)
                & (history["source"] == "Live collector")
            ].sort_values("timestamp")
            if not history.empty and "source" in history
            else pd.DataFrame()
        )
        latest = vm_history.iloc[-1].to_dict() if not vm_history.empty else {}
        timestamp = latest.get("timestamp")
        telemetry_age = age_seconds(timestamp)
        state = SERVICE.live_status.get(name, "Unavailable")
        if state == "Running":
            state_label = (
                "Running · telemetry fresh"
                if telemetry_age is not None and telemetry_age <= 15
                else "Running · telemetry stale/unavailable"
            )
        elif state == "Stopped":
            state_label = "Stopped"
        else:
            state_label = (
                "State unavailable · last telemetry stale"
                if telemetry_age is None or telemetry_age > 15
                else "Libvirt state unavailable · showing last sample"
            )
        sample_fresh = (
            state == "Running"
            and telemetry_age is not None
            and telemetry_age <= 15
        )
        vm_rows.append(
            {
                "vm_id": name,
                "state": state,
                "state_label": state_label,
                "timestamp": timestamp,
                "telemetry_age": telemetry_age,
                "sample_fresh": sample_fresh,
                "current_allocation_mib": latest.get("current_allocation_mib"),
                "guest_used_mib": latest.get("guest_memory_used_mib"),
                "guest_total_mib": latest.get("guest_memory_total_mib"),
                "guest_available_mib": latest.get("guest_memory_available_mib"),
                "guest_used_pct": latest.get("guest_memory_used_pct"),
                "guest_swap_used_mib": latest.get("guest_swap_used_mib"),
                "balloon_current_mib": latest.get("balloon_current_mib"),
                "balloon_maximum_mib": latest.get("balloon_maximum_mib"),
                "cpu_pct": latest.get("cpu_utilization_pct"),
                "network_rx": latest.get("network_rx_bytes_per_sec"),
                "network_tx": latest.get("network_tx_bytes_per_sec"),
                "raw_telemetry": latest,
                "prediction": predictions[name],
            }
        )

    forecast_evaluations = SERVICE.forecast_evaluations(controller_events)
    prediction_records = SERVICE.prediction_history(controller_events)
    decisions = SERVICE.decision_history(controller_events)
    allocations = SERVICE.allocation_history(controller_events)
    actuation_records = SERVICE.actuation_history(controller_events)
    for column in (
        "timestamp", "vm_id", "experiment_id", "experiment_label", "run_id",
        "record_id", "record_type", "mode", "action",
        "previous_mib", "requested_mib", "observed_mib", "adjustment_mib",
        "reason", "result", "status", "verification", "actuator_success",
        "prediction_id", "predicted_growth_mib",
        "projected_guest_available_mib", "required_guest_available_mib",
        "projected_reserve_deficit_mib", "expansion_trigger",
        "forecast_driven_expansion", "safety_adjusted_target_mib",
        "remaining_reserve_deficit_mib", "source",
    ):
        if column not in actuation_records:
            actuation_records[column] = pd.NA
    for column in (
        "timestamp", "vm_id", "experiment_id", "experiment_label", "run_id",
        "record_id", "previous_mib", "requested_mib",
        "new_mib", "adjustment_mib", "action", "reason", "result", "status",
        "verification", "actuator_success", "source",
    ):
        if column not in allocations:
            allocations[column] = pd.NA
    if "record_id" in actuation_records:
        identified = actuation_records["record_id"].notna()
        actuation_records = pd.concat(
            [
                actuation_records.loc[~identified],
                actuation_records.loc[identified].drop_duplicates(
                    ["record_id"], keep="last"
                ),
            ],
            ignore_index=True,
        )
    if "record_id" in allocations:
        identified = allocations["record_id"].notna()
        allocations = pd.concat(
            [
                allocations.loc[~identified],
                allocations.loc[identified].drop_duplicates(
                    ["record_id"], keep="last"
                ),
            ],
            ignore_index=True,
        )
    forecast_evaluations = selected_rows(forecast_evaluations, selected_vm)
    prediction_records = selected_rows(prediction_records, selected_vm)
    decisions = selected_rows(decisions, selected_vm)
    allocations = selected_rows(allocations, selected_vm)
    actuation_records = selected_rows(actuation_records, selected_vm)
    if not allocations.empty and "timestamp" in allocations:
        allocations = allocations.sort_values("timestamp", ascending=False)
    initial_allocation_records = selected_rows(
        verified_initial_allocations(controller_events), selected_vm
    )
    action_summary = allocation_summary(
        actuation_records, initial_allocation_records
    )
    verified_records = verified_successful_actions(actuation_records)
    successful_actions = action_summary["verified_actions"]
    failed_actions = (
        int(
            allocations["status"].astype(str).str.startswith("Failed").sum()
        )
        if not allocations.empty else 0
    )
    recovered_actions = (
        int(
            allocations["status"]
            .eq("Recovered (unsafe decrease rolled back)")
            .sum()
        )
        if not allocations.empty else 0
    )
    if not verified_records.empty:
        verified_records["adjustment_mib"] = pd.to_numeric(
            verified_records["adjustment_mib"], errors="coerce"
        )
        verified_records = verified_records.loc[
            verified_records["adjustment_mib"].notna()
            & verified_records["adjustment_mib"].ne(0)
        ].copy()
    verified_increases = (
        verified_records.loc[verified_records["adjustment_mib"] > 0]
        if not verified_records.empty else pd.DataFrame()
    )
    verified_decreases = (
        verified_records.loc[verified_records["adjustment_mib"] < 0]
        if not verified_records.empty else pd.DataFrame()
    )
    total_increase_mib = action_summary["gross_added_mib"]
    total_decrease_mib = action_summary["gross_reclaimed_mib"]
    proposed_actions = (
        int((actuation_records["status"] == "Proposed (dry-run)").sum())
        if not actuation_records.empty
        else 0
    )
    blocked_actions = (
        int(actuation_records["status"].astype(str).str.startswith("Blocked").sum())
        if not actuation_records.empty
        else 0
    )
    scoped_vm_rows = [
        row
        for row in vm_rows
        if selected_vm == "All VMs" or row["vm_id"] == selected_vm
    ]
    running_count = sum(row["state"] == "Running" for row in scoped_vm_rows) if SERVICE.libvirt_available else None
    stopped_count = sum(row["state"] == "Stopped" for row in scoped_vm_rows) if SERVICE.libvirt_available else None
    live_allocations = [
        row["current_allocation_mib"]
        for row in scoped_vm_rows
        if row["state"] == "Running"
        and row["telemetry_age"] is not None
        and row["telemetry_age"] <= 15
        and not is_missing(row["current_allocation_mib"])
    ]
    allocated_total = sum(live_allocations) if live_allocations else None

    model_status = (
        "Loaded" if SERVICE.model_loaded
        else "Unavailable" if SERVICE.model_error
        else "Not loaded"
    )
    status_events = controller_events
    latest_run_start = pd.DataFrame()
    if not controller_events.empty:
        start_events = controller_events.loc[
            controller_events["event"].eq("startup")
        ].sort_values("timestamp", kind="stable")
        if not start_events.empty:
            latest_run_start = start_events.tail(1)
            latest_run_id = latest_run_start.iloc[0]["experiment_id"]
            status_events = controller_events.loc[
                controller_events["experiment_id"] == latest_run_id
            ]
    latest_controller_timestamp = (
        status_events["timestamp"].max()
        if not status_events.empty and "timestamp" in status_events
        else None
    )
    controller_age = age_seconds(latest_controller_timestamp)
    has_terminal_event = (
        not status_events.empty
        and status_events["event"].isin(["stopped", "shutdown"]).any()
    )
    has_start_event = (
        not latest_run_start.empty
    )
    controller_recent = (
        has_start_event
        and not has_terminal_event
        and controller_age is not None
        and controller_age <= 15
    )
    controller_status = (
        "Running"
        if controller_recent
        else "Stopped"
        if has_terminal_event
        else "Unknown"
    )
    latest_mode = (
        latest_run_start.iloc[0]["mode"]
        if not latest_run_start.empty
        else None
    )
    startup_config = (
        latest_run_start.iloc[0].to_dict()
        if not latest_run_start.empty
        else {}
    )

    current_guest_values = [
        (row["guest_used_mib"], row["guest_total_mib"])
        for row in scoped_vm_rows
        if row["sample_fresh"]
        and not is_missing(row["guest_used_mib"])
        and not is_missing(row["guest_total_mib"])
        and float(row["guest_total_mib"]) > 0
    ]
    current_guest_utilization = (
        100.0
        * sum(float(used) for used, _ in current_guest_values)
        / sum(float(total) for _, total in current_guest_values)
        if current_guest_values
        else None
    )
    configured_host_reserve_mib = None
    if not controller_events.empty and "host_available_reserve_mib" in controller_events:
        reserve_values = pd.to_numeric(
            controller_events["host_available_reserve_mib"], errors="coerce"
        ).dropna()
        if not reserve_values.empty:
            configured_host_reserve_mib = float(reserve_values.iloc[-1])
    host_headroom_mib = (
        max(0.0, float(host["available_mib"]) - configured_host_reserve_mib)
        if host["available_mib"] is not None
        and configured_host_reserve_mib is not None
        else None
    )
    latest_telemetry_timestamp = max(
        (
            row["timestamp"]
            for row in vm_rows
            if not is_missing(row["timestamp"])
        ),
        default=None,
    )

    tabs = st.tabs(
        [
            "Overview", "VM Monitoring", "LSTM Predictions",
            "Memory Optimization", "Allocation History",
            "Model Performance", "System Event Logs",
        ]
    )

    with tabs[0]:
        overview_metrics = st.columns(4)
        overview_metrics[0].metric(
            "VMs running",
            "N/A" if running_count is None else f"{running_count} / {len(scoped_vm_rows)}",
            help=f"{stopped_count if stopped_count is not None else 'N/A'} stopped",
        )
        overview_metrics[1].metric(
            "Host available / safe headroom",
            f"{fmt_gib(host['available_mib'])} / {fmt_gib(host_headroom_mib)}",
            help=(
                "Current host available RAM / safe headroom: available host RAM above the configured host reserve. "
                f"Configured reserve: {fmt_mib(configured_host_reserve_mib)}."
            ),
        )
        overview_metrics[2].metric(
            "Current VM allocation",
            fmt_gib(allocated_total),
            help="Current libvirt allocation summed only for running VMs with fresh telemetry.",
        )
        overview_metrics[3].metric(
            "Current guest utilization",
            "N/A"
            if current_guest_utilization is None
            else f"{current_guest_utilization:.1f}%",
            help="Weighted guest usage as a percentage of guest memory total.",
        )
        latest_inference_timestamp = max(
            (
                prediction.get("timestamp")
                for prediction in predictions.values()
                if prediction.get("timestamp") is not None
            ),
            default=None,
        )
        initial_total = action_summary["initial_total_mib"]
        final_total = action_summary["final_total_mib"]
        allocation_transition = (
            f"{fmt_mib(initial_total)} → {fmt_mib(final_total)}"
            if initial_total is not None and final_total is not None
            else "N/A"
        )
        net_reduction_mib = (
            initial_total - final_total
            if initial_total is not None and final_total is not None
            else None
        )
        run_metrics = st.columns(4)
        run_metrics[0].metric(
            "Verified adjustments",
            successful_actions,
            help="Live adjustments counted only when actuator success and allocation readback were verified.",
        )
        run_metrics[1].metric(
            "Gross memory added",
            f"{action_summary['gross_added_mib']:,.0f} MiB",
            help="Sum of verified increases. VM allocation is not the same as physical host RAM savings.",
        )
        run_metrics[2].metric(
            "Gross memory reclaimed",
            f"{action_summary['gross_reclaimed_mib']:,.0f} MiB",
            help="Gross decrease measured from verified readback; not equivalent to physical host RAM savings.",
        )
        run_metrics[3].metric(
            "Net allocation reduction",
            (
                f"{net_reduction_mib:,.0f} MiB"
                if net_reduction_mib is not None
                else "N/A"
            ),
            delta=(
                f"{action_summary['reduction_pct']:.2f}%"
                if action_summary["reduction_pct"] is not None
                else None
            ),
            help=(
                "Initial verified allocation minus final verified allocation. "
                f"Selected-run allocation: {allocation_transition}. "
                "Allocation reduction is not physical host RAM savings."
            ),
        )
        telemetry_text = (
            pd.to_datetime(latest_telemetry_timestamp, utc=True)
            .tz_convert("Asia/Kolkata")
            .strftime("%Y-%m-%d %H:%M:%S IST")
            if latest_telemetry_timestamp is not None
            else "N/A"
        )

        model_text = f"LSTM: {model_status}"
        controller_text = (
            f"{str(latest_mode).replace('_', ' ').title()} · {controller_status}"
            if not is_missing(latest_mode)
            else controller_status
        )
        experiment_display = (
            experiment_labels.get(experiment_choice, "All historical experiments")
        )
        st.caption(
            f"Selected scope: {experiment_display} · "
            f"Controller: {controller_text} · {model_text} · "
            f"Verified actuator actions: {successful_actions}"
        )
        st.caption(
            "Live telemetry → LSTM forecasting → Safety-aware decision engine → "
            "Hypervisor actuator → Verified allocation readback"
        )
        with st.expander("Host and experiment diagnostics"):
            diagnostic_columns = st.columns(3)
            diagnostic_columns[0].metric(
                "Host memory used",
                f"{fmt_gib(host['used_mib'])} / {fmt_gib(host['total_mib'])}",
            )
            diagnostic_columns[1].metric(
                "Host swap used",
                f"{fmt_gib(host['swap_used_mib'])} / {fmt_gib(host['swap_total_mib'])}",
            )
            diagnostic_columns[2].metric(
                "Verified allocation added",
                f"{action_summary['gross_added_mib']:,.0f} MiB",
            )
            diagnostic_columns = st.columns(3)
            diagnostic_columns[0].metric(
                "Latest dashboard LSTM preview",
                format_timestamp_ist(latest_inference_timestamp),
            )
            diagnostic_columns[1].metric(
                "Latest live VM telemetry",
                telemetry_text,
            )
            diagnostic_columns[2].metric(
                "Experiment mode",
                str(latest_mode).replace("_", " ").title()
                if not is_missing(latest_mode)
                else "N/A",
            )
            if selected_kind == "controller" and selected_experiment_id:
                st.caption(
                    f"Controller run started at "
                    f"{pd.to_datetime(catalog[selected_experiment_id]['started_at'], utc=True).tz_convert('Asia/Kolkata').strftime('%Y-%m-%d %H:%M:%S IST')}."
                )

        if not SERVICE.libvirt_available:
            st.warning("Live VM state is unavailable. Historical telemetry is not presented as current state.")
        if SERVICE.history_warning:
            st.warning(SERVICE.history_warning)
        if live_errors or log_errors:
            warnings = live_errors[:2] + log_errors[:1]
            st.caption("Data warnings: " + " · ".join(warnings))

        st.subheader("Memory optimization timeline")
        timeline_figure = None
        timeline_message = None
        if selected_kind == "controller" and selected_experiment_id:
            timeline_figure, timeline_message = memory_optimization_timeline(
                selected_historical_records,
                forecast_evaluations,
                verified_records,
                verified_initial_allocations(controller_events),
                selected_vm,
            )
        else:
            timeline_message = (
                "Select one controller experiment to align telemetry, forecast targets, "
                "and verified allocation readbacks. All-history and CSV-only selections "
                "remain available in the separate charts."
            )
        if timeline_figure is not None:
            st.plotly_chart(
                timeline_figure,
                width="stretch",
                key="overview-memory-optimization-timeline",
            )
            st.caption(
                "Actual use comes from the selected run's guest telemetry; forecasts use their recorded target timestamps; allocation steps use the live-run baseline readback and successful verified actuator readbacks only."
            )
        else:
            st.info(timeline_message or "A unified historical timeline is unavailable.")
            if overview_history.empty:
                st.info(
                    "No historical telemetry is available for the selected experiment, VM, and time range. "
                    "Current live VM status remains shown above."
                )
            else:
                st.plotly_chart(
                    memory_timeseries(
                        overview_history, forecast_evaluations, [], selected_vm
                    ),
                    width="stretch",
                    key="overview-separate-memory-timeseries",
                )
        if not overview_history.empty:
            st.caption(
                "Current host and VM status above is live read-only telemetry; historical charts are scoped to the selected experiment."
            )

    with tabs[1]:
        st.subheader("Virtual machine monitoring")
        for vm in vm_rows:
            if selected_vm != "All VMs" and vm["vm_id"] != selected_vm:
                continue
            prediction = vm["prediction"]
            pct = vm["guest_used_pct"]
            pct_value = None if is_missing(pct) else float(pct)
            tone = "critical" if pct_value is not None and pct_value >= 85 else "warn" if pct_value is not None and pct_value >= 70 else "ok"
            with st.container(border=True):
                heading, state_col = st.columns([3, 1])
                heading.markdown(f"### {vm['vm_id']}")
                state_tone = "ok" if vm["state"] == "Running" and vm["telemetry_age"] is not None and vm["telemetry_age"] <= 15 else "warn" if vm["state"] == "Running" else "critical" if vm["state"] == "Stopped" else "warn"
                state_col.markdown(status_badge(vm["state_label"], state_tone), unsafe_allow_html=True)
                st.caption("Allocated memory is libvirt-assigned RAM; guest used/available values come from the guest OS collector.")
                columns = st.columns(4)
                allocation_value = vm["current_allocation_mib"] if vm["sample_fresh"] else None
                columns[0].metric("Allocated (libvirt)", fmt_mib(allocation_value))
                columns[1].metric("Actual guest used", fmt_mib(vm["guest_used_mib"] if vm["sample_fresh"] else None), help="Current guest MemTotal − MemAvailable; N/A when live telemetry is stale or unavailable.")
                columns[2].metric(
                    "Guest available",
                    fmt_mib(vm["guest_available_mib"] if vm["sample_fresh"] else None),
                    help="Guest OS MemAvailable. Hidden as N/A when the sample is stale or unavailable.",
                )
                columns[3].metric("Guest utilization", "N/A" if not vm["sample_fresh"] or is_missing(pct) else f"{float(pct):.1f}%", help="Guest memory used percentage, not allocated-memory percentage.")
                timestamp_text = (
                    format_timestamp_ist(vm["timestamp"])
                )
                st.caption(
                    f"Latest telemetry: {timestamp_text}  ·  "
                    f"LSTM preview: {fmt_mib(prediction['predicted_mib'])}"
                )
                if not vm["sample_fresh"] and not is_missing(vm["timestamp"]):
                    st.info(f"Last sample at {timestamp_text}; current VM metrics are shown as N/A because this telemetry is not fresh.")
                sample = vm["raw_telemetry"]
                with st.expander("Technical details"):
                    detail_columns = st.columns(4)
                    detail_columns[0].metric(
                        "CPU utilization",
                        "N/A" if not vm["sample_fresh"] or is_missing(vm["cpu_pct"]) else f"{float(vm['cpu_pct']):.1f}%",
                    )
                    detail_columns[1].metric("Guest total", fmt_mib(vm["guest_total_mib"] if vm["sample_fresh"] else None))
                    detail_columns[2].metric(
                        "Guest swap used",
                        fmt_mib(vm["guest_swap_used_mib"] if vm["sample_fresh"] else None),
                        help="Swap use reported by the guest OS collector.",
                    )
                    detail_columns[3].metric(
                        "Configured VM maximum",
                        fmt_mib(vm["balloon_maximum_mib"] if vm["sample_fresh"] else None),
                        help="Current maximum from libvirt domain.info; not balloon current/unused statistics.",
                    )
                    network_rx_value = (
                        vm["network_rx"] if vm["sample_fresh"] else None
                    )
                    network_tx_value = (
                        vm["network_tx"] if vm["sample_fresh"] else None
                    )
                    network_rx = "N/A" if is_missing(network_rx_value) else f"{float(network_rx_value):,.0f}"
                    network_tx = "N/A" if is_missing(network_tx_value) else f"{float(network_tx_value):,.0f}"
                    telemetry_age = (
                        "N/A"
                        if vm["telemetry_age"] is None
                        else f"{vm['telemetry_age']:.0f} seconds"
                    )
                    st.caption(
                        f"Network RX / TX: {network_rx} / {network_tx} B/s  ·  "
                        f"Telemetry age: {telemetry_age} · "
                        "Libvirt balloon-stat freshness is not exposed by the collector; those values are not treated as current guest usage."
                    )
                    if sample:
                        st.caption(
                            "Values below are from the latest persisted sample, not a live value when the status above is stale or unavailable."
                        )
                        details = pd.DataFrame(
                            [
                                {
                                    "Field": key,
                                    "Recorded value": "N/A" if is_missing(value) else str(value),
                                }
                                for key, value in sample.items()
                                if key not in {"source", "vm_id"}
                            ]
                        )
                        st.dataframe(
                            details,
                            width="stretch",
                            hide_index=True,
                            key=f"collector-sample-fields-{vm['vm_id']}",
                        )
                if prediction["status"] != "Loaded":
                    st.info(f"LSTM prediction unavailable: {prediction['status']}" + (f" — {prediction['error']}" if prediction["error"] else ""))
                elif prediction.get("stale_seconds", 0) > 15:
                    st.warning("This is a historical forecast from stale telemetry, not a current demand estimate.")

        st.markdown("### Selected experiment telemetry history")
        if selected_historical_records.empty:
            st.info("No CSV or controller telemetry is available for this experiment and time range.")
        else:
            historical_view = selected_rows(
                selected_historical_records, selected_vm
            ).copy()
            st.caption(
                "Selected-run records are separate from current live telemetry. "
                "Traces are split by VM and experiment, sorted by timestamp, and broken across gaps over 15 seconds."
            )
            if (
                "current_allocation_mib" not in historical_view
                or not historical_view["current_allocation_mib"].notna().any()
            ):
                st.info(
                    "This historical data source does not contain a verified libvirt allocation value. "
                    "Current assigned memory is read separately from live libvirt."
                )
            st.plotly_chart(
                historical_metric_chart(
                    historical_view,
                    "guest_memory_used_mib",
                    "Historical guest memory usage",
                    "Guest memory used (MiB)",
                    selected_vm,
                ),
                width="stretch",
                key="history-guest-used",
            )
            with st.expander("More historical telemetry charts"):
                chart_specs = [
                    ("guest_memory_available_mib", "Historical guest memory available", "Guest MemAvailable (MiB)", "history-guest-available"),
                    ("guest_memory_total_mib", "Historical guest memory total", "Guest MemTotal (MiB)", "history-guest-total"),
                    ("balloon_current_mib", "Historical balloon current memory", "Balloon current (MiB)", "history-balloon-current"),
                    ("balloon_maximum_mib", "Historical balloon maximum memory", "Balloon maximum (MiB)", "history-balloon-maximum"),
                    ("cpu_utilization_pct", "Historical CPU utilization", "CPU utilization (% of vCPU capacity)", "history-cpu"),
                    ("network_rx_bytes_per_sec", "Historical network receive rate", "RX (bytes/s)", "history-network-rx"),
                    ("network_tx_bytes_per_sec", "Historical network transmit rate", "TX (bytes/s)", "history-network-tx"),
                ]
                for value_column, title, axis_title, chart_key in chart_specs:
                    st.plotly_chart(
                        historical_metric_chart(
                            historical_view, value_column, title, axis_title, selected_vm
                        ),
                        width="stretch",
                        key=chart_key,
                    )
                st.plotly_chart(
                    phase_comparison_chart(historical_view, selected_vm),
                    width="stretch",
                    key="history-workload-phase-comparison",
                )

    with tabs[2]:
        st.subheader("LSTM predictions")
        artifact_config_path = PHASE3_DIR / "artifacts" / "model_config.json"
        model_config = {}
        try:
            model_config = json.loads(
                artifact_config_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            st.warning(f"Model configuration is unavailable: {exc}")
        monitoring_records = controller_events.loc[
            controller_events["event"].eq("monitoring")
        ] if not controller_events.empty else pd.DataFrame()
        monitoring_record = (
            monitoring_records.iloc[-1].to_dict()
            if not monitoring_records.empty
            else {}
        )
        sample_interval = monitoring_record.get(
            "interval_seconds",
            model_config.get("sampling_interval_seconds"),
        )
        if is_missing(sample_interval):
            sample_interval = model_config.get("sampling_interval_seconds")
        sequence_length = monitoring_record.get(
            "sequence_length", model_config.get("sequence_length")
        )
        if is_missing(sequence_length):
            sequence_length = model_config.get("sequence_length")
        forecast_horizon = monitoring_record.get(
            "forecast_horizon", model_config.get("forecast_horizon")
        )
        if is_missing(forecast_horizon):
            forecast_horizon = model_config.get("forecast_horizon")
        forecast_seconds = (
            float(sample_interval) * int(forecast_horizon)
            if not is_missing(sample_interval) and not is_missing(forecast_horizon)
            else None
        )
        with st.expander("Model and forecast setup"):
            config_columns = st.columns(4)
            config_columns[0].metric(
                "Model",
                str(model_config.get("model_type", "N/A")),
                help="Model type recorded in the existing model configuration.",
            )
            config_columns[1].metric(
                "Sampling interval",
                f"{float(sample_interval):g} s" if not is_missing(sample_interval) else "N/A",
                help="Read from this controller run's monitoring event or model configuration.",
            )
            config_columns[2].metric(
                "Input sequence",
                f"{int(sequence_length)} samples" if not is_missing(sequence_length) else "N/A",
                help="Number of prior samples used by the controller LSTM.",
            )
            config_columns[3].metric(
                "Forecast horizon",
                (
                    f"{int(forecast_horizon)} samples · {forecast_seconds:g} s"
                    if forecast_seconds is not None
                    else "N/A"
                ),
                help="Derived from this run's forecast horizon and sampling interval.",
            )
            artifact_paths = [
                PHASE3_DIR / "artifacts" / "best_proactive_memory_lstm.keras",
                PHASE3_DIR / "artifacts" / "feature_scaler.pkl",
                PHASE3_DIR / "artifacts" / "target_scaler.pkl",
            ]
            artifact_status = (
                "Available"
                if all(path.is_file() for path in artifact_paths)
                else "Missing artifacts"
            )
            model_features = model_config.get("features") or []
            st.caption(
                f"Features: {', '.join(map(str, model_features)) or 'N/A'} · "
                f"Target: {model_config.get('target', 'N/A')} · "
                f"Artifact set: {artifact_status} · "
                "No feature importance or forecast confidence is inferred."
            )
        prediction_rows = selected_rows(prediction_records, selected_vm)
        if prediction_rows.empty:
            st.info("No controller-recorded LSTM prediction history is available in the JSONL logs.")
        else:
            st.plotly_chart(
                prediction_history_chart(prediction_records, selected_vm),
                width="stretch",
                key="controller-prediction-history",
            )
        prediction_rows = prediction_rows.sort_values("timestamp", kind="stable")
        latest_predictions = (
            prediction_rows.groupby("vm_id", sort=False).tail(1).set_index("vm_id")
            if not prediction_rows.empty
            else pd.DataFrame()
        )
        latest_decisions = (
            decisions.sort_values("timestamp", kind="stable")
            .groupby("vm_id", sort=False)
            .tail(1)
            .set_index("vm_id")
            if not decisions.empty
            else pd.DataFrame()
        )
        controlled_vms = (
            set(controller_events["vm_id"].dropna().astype(str))
            if not controller_events.empty and "vm_id" in controller_events
            else set()
        )
        prediction_summary = []
        for vm in vm_rows:
            if selected_vm != "All VMs" and vm["vm_id"] != selected_vm:
                continue
            controlled_in_run = vm["vm_id"] in controlled_vms
            recorded = (
                latest_predictions.loc[vm["vm_id"]].to_dict()
                if not latest_predictions.empty and vm["vm_id"] in latest_predictions.index
                else {}
            )
            latest_decision = (
                latest_decisions.loc[vm["vm_id"]].to_dict()
                if not latest_decisions.empty and vm["vm_id"] in latest_decisions.index
                else {}
            )
            target_timestamp = recorded.get("target_timestamp")
            run_note = (
                "Not controlled in selected run"
                if not controlled_in_run
                else "Controlled in selected run"
            )
            prediction_summary.append(
                {
                    "VM": vm["vm_id"],
                    "Run coverage": run_note,
                    "VM status": vm["state_label"],
                    "Current allocation (MiB)": (
                        vm["current_allocation_mib"] if vm["sample_fresh"] else pd.NA
                    ),
                    "Current guest usage (MiB)": (
                        vm["guest_used_mib"] if vm["sample_fresh"] else pd.NA
                    ),
                    "Forecast demand (MiB)": recorded.get(
                        "predicted_memory_mib",
                        "No forecast recorded in selected run"
                        if controlled_in_run
                        else "Not controlled in selected run",
                    ),
                    "Forecast target (IST)": (
                        format_timestamp_ist(target_timestamp)
                        if not is_missing(target_timestamp)
                        else (
                            "No target recorded in selected run"
                            if controlled_in_run
                            else "Not controlled in selected run"
                        )
                    ),
                    "Safety-adjusted target (MiB)": latest_decision.get(
                        "safety_adjusted_target_mib",
                        "No decision recorded in selected run"
                        if controlled_in_run
                        else "Not controlled in selected run",
                    ),
                    "Decision": latest_decision.get(
                        "action",
                        "No decision recorded in selected run"
                        if controlled_in_run
                        else "Not controlled in selected run",
                    ),
                }
            )
        if prediction_summary:
            st.dataframe(
                pd.DataFrame(prediction_summary),
                width="stretch",
                hide_index=True,
                key="prediction-summary-table",
                column_config={
                    "Current allocation (MiB)": st.column_config.NumberColumn(format="%.1f"),
                    "Current guest usage (MiB)": st.column_config.NumberColumn(format="%.1f"),
                    "Forecast target (IST)": st.column_config.TextColumn(),
                },
            )
            st.caption(
                "Forecast demand is predicted guest use, not the VM allocation. Historical controller forecasts are separate from the current dashboard preview; the safety-adjusted target is a recorded controller decision."
            )
        if not forecast_evaluations.empty:
            with st.expander("Actual vs predicted evaluation history"):
                st.plotly_chart(
                    forecast_comparison(forecast_evaluations, selected_vm),
                    width="stretch",
                    key="prediction-evaluation-history",
                )
        else:
            st.caption("No prediction/evaluation pair matched by experiment, VM, and prediction ID in this selection.")
        if not controller_recent:
            st.caption(
                "Controller predictions and decisions are historical records. A live dashboard preview uses fresh collector samples but is not a controller decision and is not being executed."
            )

    with tabs[3]:
        st.subheader("Controller decisions")
        st.caption(
            "Historical controller decisions are read from logs. The dashboard does not change VM memory."
        )
        if not controller_recent:
            st.caption("Controller logs are historical; they are not current recommendations.")
        configured_limits = [
            ("Minimum VM allocation (MiB)", "minimum_memory_mib"),
            ("Maximum VM allocation (MiB)", "maximum_memory_mib"),
            ("Guest available reserve (MiB)", "guest_available_reserve_mib"),
            ("Host available reserve (MiB)", "host_available_reserve_mib"),
            ("Workload memory cap (MiB)", "workload_memory_cap_mib"),
            ("Maximum increase per action (MiB)", "maximum_increase_per_action_mib"),
            ("Maximum decrease per action (MiB)", "maximum_decrease_per_action_mib"),
            ("Cooldown (s)", "cooldown_seconds"),
            ("Low-demand confirmations", "low_demand_predictions_required"),
            ("Maximum guest swap used (MiB)", "maximum_swap_used_mib"),
        ]
        with st.expander("Controller safety settings recorded at startup"):
            if startup_config:
                configured_table = [
                    {
                        "Safety setting": label,
                        "Configured value": (
                            "N/A"
                            if is_missing(startup_config.get(field))
                            else str(startup_config.get(field))
                        ),
                    }
                    for label, field in configured_limits
                ]
                configured_table.append(
                    {
                        "Safety setting": "Prediction safety margin (MiB)",
                        "Configured value": (
                            str(model_config.get("safety_margin_mib", "N/A"))
                            if model_config
                            else "N/A"
                        ),
                    }
                )
                st.dataframe(
                    pd.DataFrame(configured_table),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "Values are taken from the selected controller startup record or model configuration. "
                    "A value not recorded in either source is shown as N/A."
                )
            else:
                st.info("No controller startup event exists in the selected experiment.")
        if decisions.empty:
            st.info("No decision-engine records are available in the existing controller logs.")
        for vm in vm_rows:
            if selected_vm != "All VMs" and vm["vm_id"] != selected_vm:
                continue
            vm_decisions = decisions.loc[decisions["vm_id"] == vm["vm_id"]] if not decisions.empty and "vm_id" in decisions else pd.DataFrame()
            latest_decision = vm_decisions.iloc[0].to_dict() if not vm_decisions.empty else {}
            with st.container(border=True):
                st.markdown(f"#### {vm['vm_id']}")
                row = st.columns(4)
                row[0].metric("Current allocation", fmt_mib(vm["current_allocation_mib"] if vm["sample_fresh"] else None))
                row[1].metric("Actual guest usage", fmt_mib(vm["guest_used_mib"] if vm["sample_fresh"] else None))
                row[2].metric("LSTM preview", fmt_mib(vm["prediction"]["predicted_mib"]), help="Existing-model dashboard inference from fresh telemetry; not a controller decision.")
                row[3].metric(
                    "Raw recommended allocation",
                    fmt_mib(latest_decision.get("recommended_mib")),
                    help="Controller's unadjusted allocation recommendation; it is not the allocation target.",
                )
                st.metric(
                    "Safety-adjusted allocation target",
                    fmt_mib(
                        latest_decision.get(
                            "safety_adjusted_target_mib", pd.NA
                        )
                    ),
                    help="Recorded controller target after applying configured reserves and safety checks.",
                )
                decision_status = latest_decision.get("result", "No record")
                if latest_decision:
                    mode = latest_decision.get("mode", "unknown")
                    policy = latest_decision.get("allocation_policy", "unknown")
                    reason = latest_decision.get("error") or latest_decision.get("reason")
                    action = latest_decision.get("action", "N/A")
                    action_label = (
                        "BLOCKED"
                        if str(decision_status).startswith("blocked")
                        else str(action).replace("_", " ").upper()
                    )
                    delta = latest_decision.get("delta_mib")
                    delta_text = "N/A" if is_missing(delta) else f"{float(delta):+,.1f} MiB"
                    safe_target = latest_decision.get(
                        "safety_adjusted_target_mib", pd.NA
                    )
                    st.markdown(f"**Recorded controller outcome: {action_label}**")
                    st.caption(
                        f"Decision: {decision_status} · Mode: {mode} · Policy: {policy} · "
                        f"Action: {action} · "
                        f"Proposed change: {delta_text} · "
                        f"Recorded safety-adjusted target: {fmt_mib(safe_target)} · "
                        f"Host available: {fmt_mib(host['available_mib'])}"
                    )
                    if not is_missing(reason) and str(reason).strip():
                        st.write(f"**Reason:** {reason}")
                    workload_active = latest_decision.get("workload_active")
                    workload_phase = latest_decision.get("workload_phase", "unknown")
                    workload_profile = latest_decision.get("workload_profile", "")
                    st.caption(
                        f"Workload: {workload_profile or 'unspecified'} · "
                        f"Phase: {workload_phase} · Active: {workload_active}"
                    )
                    with st.expander(f"Why did {vm['vm_id']} get this decision?"):
                        explanation_fields = [
                            ("Actual guest usage (MiB)", "actual_memory_mib"),
                            ("Predicted demand (MiB)", "predicted_memory_mib"),
                            ("Raw recommendation (MiB)", "recommended_mib"),
                            ("Safety-adjusted target (MiB)", "safety_adjusted_target_mib"),
                            ("Guest available (MiB)", "guest_available_mib"),
                            ("Guest reserve (MiB)", "guest_available_reserve_mib"),
                            ("Workload reserve (MiB)", "workload_reserve_mib"),
                            ("Guest swap used (MiB)", "guest_swap_used_mib"),
                            ("Consecutive low-demand forecasts", "consecutive_low_demand_predictions"),
                            ("Cooldown", "cooldown"),
                            ("Host increase reservation (MiB)", "host_reserved_increase_mib"),
                            ("Workload phase", "workload_phase"),
                            ("Workload profile", "workload_profile"),
                        ]
                        explanation = [
                            {
                                "Recorded check": label,
                                "Value": (
                                    "N/A"
                                    if is_missing(latest_decision.get(field))
                                    else str(latest_decision.get(field))
                                ),
                            }
                            for label, field in explanation_fields
                        ]
                        st.dataframe(
                            pd.DataFrame(explanation),
                            width="stretch",
                            hide_index=True,
                        )
                        checks = latest_decision.get("safety_checks")
                        if isinstance(checks, dict):
                            st.json(checks, expanded=False)
                        elif not is_missing(checks):
                            st.code(str(checks), language="json")
                        st.caption(
                            "Predicted memory demand is a forecast of guest use; the allocation recommendation adds model/controller safety rules. "
                            "No LSTM feature importance or confidence score is inferred."
                        )
                    if mode != "live" or str(decision_status).startswith(("would_", "blocked")):
                        st.caption("Proposal only — no memory change is implied.")
                else:
                    st.caption("No controller decision recorded.")
                vm_actions = (
                    actuation_records.loc[
                        (actuation_records["vm_id"] == vm["vm_id"])
                        & actuation_records["record_type"].isin(
                            ["action_dispatch", "action"]
                        )
                    ]
                    if not actuation_records.empty
                    else pd.DataFrame()
                )
                if vm_actions.empty:
                    st.caption("Actuator: no live dispatch/result recorded.")
                else:
                    st.caption(
                        f"Latest actuator record: {vm_actions.iloc[0]['status']} · "
                        f"{format_timestamp_ist(vm_actions.iloc[0]['timestamp'])}"
                    )

    with tabs[4]:
        st.subheader("Verified allocation history")
        status_columns = st.columns(4)
        status_columns[0].metric(
            "Verified expansions",
            len(verified_increases),
            delta=f"+{action_summary['gross_added_mib']:,.0f} MiB gross",
            help="Successful live increases with verified allocation readback.",
        )
        status_columns[1].metric(
            "Verified reclamations",
            len(verified_decreases),
            delta=f"−{action_summary['gross_reclaimed_mib']:,.0f} MiB gross",
            help=(
                "Successful live decreases with verified allocation readback. "
                "Recovered changes are excluded."
            ),
        )
        status_columns[2].metric(
            "Total verified actions",
            successful_actions,
            help="Verified expansion and reclamation actions combined.",
        )
        status_columns[3].metric(
            "Failed / recovered",
            f"{failed_actions} / {recovered_actions}",
            help="Failed live actuator actions / actions whose unsafe decrease was rolled back.",
        )

        allocation_transition = (
            f"{fmt_mib(action_summary['initial_total_mib'])} → "
            f"{fmt_mib(action_summary['final_total_mib'])}"
        )
        net_reduction = (
            action_summary["initial_total_mib"]
            - action_summary["final_total_mib"]
            if action_summary["initial_total_mib"] is not None
            and action_summary["final_total_mib"] is not None
            else None
        )
        evidence_columns = st.columns(4)
        evidence_columns[0].metric(
            "Gross memory added",
            f"{action_summary['gross_added_mib']:,.0f} MiB",
        )
        evidence_columns[1].metric(
            "Gross memory reclaimed",
            f"{action_summary['gross_reclaimed_mib']:,.0f} MiB",
        )
        evidence_columns[2].metric(
            "Net allocation reduction",
            (
                f"{net_reduction:,.0f} MiB"
                if net_reduction is not None
                else "N/A"
            ),
            help="Initial verified allocation minus final verified allocation.",
        )
        evidence_columns[3].metric(
            "Net reduction",
            (
                f"{action_summary['reduction_pct']:.2f}%"
                if action_summary["reduction_pct"] is not None
                else "N/A"
            ),
        )
        st.caption(
            f"Verified allocation: {allocation_transition}. "
            "VM allocation reduction is not equivalent to physical host RAM savings."
        )
        with st.expander("Other action outcomes"):
            outcome_columns = st.columns(2)
            outcome_columns[0].metric(
                "Blocked actions",
                blocked_actions,
                help="Actions blocked by policy or safety checks; no actuator request was made.",
            )
            outcome_columns[1].metric(
                "Dry-run proposals",
                proposed_actions,
                help="Controller recommendations marked would_apply in dry-run mode; no memory change was applied.",
            )
        if not verified_records.empty:
            per_vm_allocation = action_summary["per_vm"].copy()
            per_vm_allocation["net_change_mib"] = pd.to_numeric(
                per_vm_allocation["net_change_mib"], errors="coerce"
            )
            st.markdown("#### Verified before-and-after allocation")
            st.dataframe(
                per_vm_allocation.rename(
                    columns={
                        "vm_id": "VM",
                        "initial_mib": "Initial allocation (MiB)",
                        "final_mib": "Final allocation (MiB)",
                        "net_change_mib": "Net change (MiB)",
                    }
                ),
                width="stretch",
                hide_index=True,
                key="allocation-before-after",
                column_config={
                    "Initial allocation (MiB)": st.column_config.NumberColumn(format="%.1f"),
                    "Final allocation (MiB)": st.column_config.NumberColumn(format="%.1f"),
                    "Net change (MiB)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
            initial_rows = initial_allocation_records
            run_end = (
                controller_events["timestamp"].max()
                if not controller_events.empty
                and "timestamp" in controller_events
                else None
            )
            per_vm_figure, total_figure = allocation_step_figures(
                verified_records, initial_rows, run_end
            )
            if not per_vm_figure.data:
                st.info(
                    "The selected run has no verified initial allocation record. "
                    "The graph is omitted rather than inferring a starting value."
                )
            else:
                vm_count = (
                    verified_records["vm_id"].nunique()
                    if "vm_id" in verified_records
                    else 0
                )
                if selected_vm != "All VMs" or vm_count <= 1:
                    st.plotly_chart(
                        per_vm_figure,
                        width="stretch",
                        key="verified-allocation-by-vm",
                    )
                else:
                    chart_columns = st.columns(2)
                    chart_columns[0].plotly_chart(
                        per_vm_figure,
                        width="stretch",
                        key="verified-allocation-by-vm",
                    )
                    if total_figure.data:
                        chart_columns[1].plotly_chart(
                            total_figure,
                            width="stretch",
                            key="verified-allocation-total",
                        )
                st.caption(
                    "Step changes use the verified run baseline and successful actuator readbacks. "
                    "The focused y-axis shows the observed allocation range and does not start at zero."
                )
        if actuation_records.empty:
            st.info(
                "No proposed or executed actuator records are available in the controller JSONL logs."
            )
        else:
            if verified_records.empty:
                st.info(
                    "No verified actuator execution records are available. "
                    "Proposals, blocked requests, and results without verified allocation readback are not counted as successful adjustments."
                )
            shown = selected_rows(verified_records, selected_vm)
            if shown.empty:
                st.info("No actuation records are available for this VM selection.")
            else:
                table = shown.sort_values(
                    "timestamp", ascending=False, kind="stable"
                ).copy()
                table["timestamp"] = table["timestamp"].map(format_timestamp_ist)
                table = table[
                    [
                        "timestamp", "vm_id", "action", "previous_mib",
                        "requested_mib", "observed_mib", "adjustment_mib",
                        "expansion_trigger", "verification", "status",
                    ]
                ]
                st.dataframe(
                    table,
                    width="stretch",
                    hide_index=True,
                    key="verified-allocation-actions",
                    column_config={
                        "timestamp": st.column_config.TextColumn("Timestamp (IST)"),
                        "previous_mib": st.column_config.NumberColumn("Previous allocation (MiB)", format="%.1f"),
                        "requested_mib": st.column_config.NumberColumn("Requested allocation (MiB)", format="%.1f"),
                        "observed_mib": st.column_config.NumberColumn("Verified observed allocation (MiB)", format="%.1f"),
                        "adjustment_mib": st.column_config.NumberColumn("Memory change (MiB)", format="%+.1f"),
                        "expansion_trigger": st.column_config.TextColumn("Expansion trigger"),
                        "verification": st.column_config.TextColumn("Verification status"),
                    },
                )
                st.caption(
                    "Only successful live actions with verified allocation readback appear in this table."
                )

            non_executed = selected_rows(actuation_records, selected_vm)
            non_executed = non_executed.loc[
                ~(
                    non_executed["record_type"].eq("action")
                    & non_executed["status"].eq("Succeeded (verified)")
                )
            ].copy()
            with st.expander("HOLD, blocked, dry-run, and other outcomes"):
                if non_executed.empty:
                    st.info("No non-verified action outcomes are recorded for this selection.")
                else:
                    non_executed["timestamp"] = non_executed["timestamp"].map(
                        format_timestamp_ist
                    )
                    st.dataframe(
                        non_executed[
                            [
                                "timestamp", "vm_id", "record_type", "mode",
                                "action", "requested_mib", "observed_mib",
                                "status", "reason",
                            ]
                        ],
                        width="stretch",
                        hide_index=True,
                        key="allocation-non-executed-outcomes",
                    )
            if not actuation_records.empty:
                with st.expander("Full controller action details"):
                    details = selected_rows(
                        actuation_records, selected_vm
                    ).copy()
                    details["timestamp"] = details["timestamp"].map(
                        format_timestamp_ist
                    )
                    st.dataframe(
                        details[
                            [
                                "timestamp", "vm_id", "run_id", "record_type",
                                "mode", "action", "previous_mib",
                                "requested_mib", "observed_mib",
                                "adjustment_mib", "reason", "status",
                                "verification", "predicted_growth_mib",
                                "projected_guest_available_mib",
                                "required_guest_available_mib",
                                "projected_reserve_deficit_mib",
                                "expansion_trigger",
                                "forecast_driven_expansion",
                                "safety_adjusted_target_mib",
                                "remaining_reserve_deficit_mib", "source",
                            ]
                        ],
                        width="stretch",
                        hide_index=True,
                        key="allocation-history-details",
                    )

    with tabs[5]:
        st.subheader("LSTM model performance")
        timing_tolerance_seconds = (
            float(sample_interval) if not is_missing(sample_interval) else None
        )
        metrics = calculate_metrics(
            forecast_evaluations, timing_tolerance_seconds
        )
        evaluated_ids = set()
        if not forecast_evaluations.empty and "prediction_id" in forecast_evaluations:
            evaluated_ids = set(
                zip(
                    forecast_evaluations["vm_id"].astype(str),
                    forecast_evaluations["prediction_id"].astype(str),
                )
            )
        pending_count = 0
        if not prediction_records.empty and "prediction_id" in prediction_records:
            prediction_ids = set(
                zip(
                    prediction_records["vm_id"].astype(str),
                    prediction_records["prediction_id"].astype(str),
                )
            )
            pending_count = len(prediction_ids - evaluated_ids)
        if metrics["count"]:
            metric_columns = st.columns(4)
            metric_columns[0].metric(
                "Evaluated forecasts",
                f"{metrics['count']:,}",
                help="Forecast/actual pairs matched to their target timestamps.",
            )
            metric_columns[1].metric(
                "MAE",
                f"{metrics['mae']:.2f} MiB",
                help="Mean absolute difference between predicted and actual guest memory.",
            )
            metric_columns[2].metric(
                "RMSE",
                f"{metrics['rmse']:.2f} MiB",
                help="Root mean squared prediction error; larger errors receive more weight.",
            )
            metric_columns[3].metric(
                "R²",
                "N/A" if metrics["r2"] is None else f"{metrics['r2']:.4f}",
                help=(
                    "Standard coefficient of determination against the mean-actual baseline. "
                    "Negative values are valid and mean squared prediction error is worse than that baseline."
                ),
            )
            secondary_metrics = st.columns(3)
            secondary_metrics[0].metric(
                "MAPE",
                "N/A" if metrics["mape"] is None else f"{metrics['mape']:.2f}%",
                help="Mean absolute percentage error, computed only for non-zero actual-memory observations.",
            )
            secondary_metrics[1].metric(
                "Mean prediction bias",
                f"{metrics['mean_signed_error']:+.2f} MiB",
                help="Mean predicted minus actual memory; positive means overprediction and negative means underprediction.",
            )
            secondary_metrics[2].metric(
                "Pending forecasts",
                pending_count,
                help="Historical predictions without a matching recorded actual measurement yet.",
            )
            tolerance_label = (
                f"±{timing_tolerance_seconds:g} seconds (one sampling interval)"
                if timing_tolerance_seconds is not None
                else "unavailable (no sampling interval recorded)"
            )
            with st.expander("Timing and score interpretation"):
                timing_columns = st.columns(4)
                timing_columns[0].metric(
                    "Mean timing deviation",
                    (
                        f"{metrics['mean_timing_error_seconds']:+.2f} s"
                        if metrics["mean_timing_error_seconds"] is not None
                        else "N/A"
                    ),
                )
                timing_columns[1].metric(
                    "Within timing tolerance",
                    (
                        metrics["within_timing_tolerance"]
                        if metrics["within_timing_tolerance"] is not None
                        else "N/A"
                    ),
                )
                timing_columns[2].metric(
                    "Outside timing tolerance",
                    (
                        metrics["outside_timing_tolerance"]
                        if metrics["outside_timing_tolerance"] is not None
                        else "N/A"
                    ),
                )
                timing_columns[3].metric(
                    "Timing unavailable", metrics["timing_unavailable"]
                )
                st.caption(
                    f"Timing tolerance: {tolerance_label}. All valid forecast/actual pairs remain included in regression metrics; "
                    "timing deviations are reported rather than silently excluded. These are live-deployment measurements, not offline test-set scores."
                )
                st.caption(
                    "R² = 1 − (prediction squared error ÷ squared error from predicting the actual-value mean). "
                    "A negative R² is possible and is not clipped: it means the model scored worse than the mean-value baseline for this selected sample."
                )
            if metrics["r2"] is not None and metrics["r2"] < 0:
                st.warning(
                    f"R² is negative ({metrics['r2']:.3f}) for this selection: these forecasts have greater squared error than a constant prediction of the sample mean. "
                    "The value is mathematically valid; review it together with MAE/RMSE and the forecast comparison, rather than treating it as a percentage accuracy."
                )
            per_vm_metrics = []
            for vm_id, vm_evaluations in forecast_evaluations.groupby(
                "vm_id", sort=True
            ):
                vm_metrics = calculate_metrics(
                    vm_evaluations, timing_tolerance_seconds
                )
                per_vm_metrics.append(
                    {
                        "VM": vm_id,
                        "Evaluated": vm_metrics["count"],
                        "MAE (MiB)": vm_metrics["mae"],
                        "RMSE (MiB)": vm_metrics["rmse"],
                        "R²": vm_metrics["r2"],
                    }
                )
            st.dataframe(
                pd.DataFrame(per_vm_metrics),
                width="stretch",
                hide_index=True,
                key="performance-by-vm",
                column_config={
                    "MAE (MiB)": st.column_config.NumberColumn(format="%.2f"),
                    "RMSE (MiB)": st.column_config.NumberColumn(format="%.2f"),
                    "R²": st.column_config.NumberColumn(format="%.3f"),
                },
            )
            workload_columns = [
                column
                for column in ("workload_profile", "workload_phase")
                if column in forecast_evaluations
                and forecast_evaluations[column].notna().any()
                and forecast_evaluations[column].astype(str).str.strip().ne("").any()
            ]
            if workload_columns:
                with st.expander("Performance by recorded workload phase"):
                    workload_metrics = []
                    for group_key, group_rows in forecast_evaluations.groupby(
                        workload_columns, dropna=False, sort=True
                    ):
                        group_key = (
                            group_key
                            if isinstance(group_key, tuple)
                            else (group_key,)
                        )
                        group_metrics = calculate_metrics(
                            group_rows, timing_tolerance_seconds
                        )
                        workload_metrics.append(
                            {
                                **dict(zip(workload_columns, group_key)),
                                "Evaluated": group_metrics["count"],
                                "MAE (MiB)": group_metrics["mae"],
                                "RMSE (MiB)": group_metrics["rmse"],
                                "Mean timing deviation (s)": group_metrics[
                                    "mean_timing_error_seconds"
                                ],
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(workload_metrics),
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.caption(
                    "This selected run does not attach workload profile/phase labels to forecast evaluations; no workload grouping is inferred."
                )
            st.plotly_chart(
                forecast_comparison(forecast_evaluations, selected_vm),
                width="stretch",
                key="model-performance-comparison",
            )
            with st.expander("Additional forecast comparisons"):
                scatter = go.Figure()
                scatter.add_trace(
                    go.Scatter(
                        x=forecast_evaluations["actual_memory_mib"],
                        y=forecast_evaluations["predicted_memory_mib"],
                        mode="markers",
                        marker=dict(
                            color=[
                                VM_COLORS.get(vm_id, "#49a8ff")
                                for vm_id in forecast_evaluations["vm_id"]
                            ],
                            opacity=0.8,
                        ),
                        text=forecast_evaluations["vm_id"],
                        hovertemplate=(
                            "VM: %{text}<br>Actual: %{x:.1f} MiB"
                            "<br>Predicted: %{y:.1f} MiB<extra></extra>"
                        ),
                        name="Evaluated forecasts",
                    )
                )
                finite_values = pd.concat(
                    [
                        pd.to_numeric(forecast_evaluations["actual_memory_mib"], errors="coerce"),
                        pd.to_numeric(forecast_evaluations["predicted_memory_mib"], errors="coerce"),
                    ],
                    ignore_index=True,
                ).dropna()
                if not finite_values.empty:
                    scatter.add_trace(
                        go.Scatter(
                            x=[finite_values.min(), finite_values.max()],
                            y=[finite_values.min(), finite_values.max()],
                            mode="lines",
                            line=dict(color="#a7b9d1", dash="dash"),
                            name="Ideal prediction",
                        )
                    )
                scatter.update_layout(
                    template="plotly_dark",
                    title="Actual versus predicted memory",
                    height=360,
                    paper_bgcolor="#0b1626",
                    plot_bgcolor="#0b1626",
                    xaxis_title="Actual guest memory (MiB)",
                    yaxis_title="Predicted guest memory (MiB)",
                )
                st.plotly_chart(
                    scatter, width="stretch", key="model-performance-scatter"
                )
            errors = selected_rows(forecast_evaluations, selected_vm).copy()
            if not errors.empty:
                with st.expander("Prediction error details"):
                    errors["prediction_error_mib"] = errors["predicted_memory_mib"] - errors["actual_memory_mib"]
                    error_figure = go.Figure()
                    group_columns = ["vm_id"]
                    if "run_id" in errors:
                        group_columns.append("run_id")
                    for group_key, rows in errors.groupby(group_columns, sort=True, dropna=False):
                        name = group_key[0] if isinstance(group_key, tuple) else group_key
                        rows = rows.sort_values("target_timestamp")
                        plot_rows = rows[
                            ["target_timestamp", "prediction_error_mib"]
                        ].rename(columns={"target_timestamp": "timestamp"})
                        x_values, y_values = line_with_time_gaps(
                            plot_rows, "prediction_error_mib", max_gap_seconds=15
                        )
                        error_figure.add_trace(go.Scatter(x=x_values, y=y_values, mode="lines", name=f"{name} · error", connectgaps=False))
                    error_figure.add_hline(y=0, line_dash="dash", line_color="#a7b9d1")
                    error_figure.update_layout(
                        template="plotly_dark", title="Forecast error (predicted − actual)",
                        height=300, paper_bgcolor="#0b1626", plot_bgcolor="#0b1626",
                        xaxis_title="Forecast target timestamp (IST)", yaxis_title="Error (MiB)",
                    )
                    st.plotly_chart(error_figure, width="stretch", key="model-performance-error")
                    distribution = go.Figure(
                        go.Histogram(
                            x=errors["prediction_error_mib"],
                            marker_color="#b17cff",
                            name="Error distribution",
                        )
                    )
                    distribution.update_layout(
                        template="plotly_dark",
                        title="Prediction error distribution",
                        height=280,
                        paper_bgcolor="#0b1626",
                        plot_bgcolor="#0b1626",
                        xaxis_title="Predicted − actual (MiB)",
                        yaxis_title="Forecast count",
                    )
                    st.plotly_chart(
                        distribution,
                        width="stretch",
                        key="model-performance-error-distribution",
                    )
                    if "target_timing_error_seconds" in errors:
                        timing_chart = go.Figure(
                            go.Scatter(
                                x=errors["target_timestamp"],
                                y=pd.to_numeric(
                                    errors["target_timing_error_seconds"],
                                    errors="coerce",
                                ),
                                mode="markers",
                                marker=dict(color="#ffc857"),
                                name="Timing deviation",
                                hovertemplate="%{x}<br>Timing deviation: %{y:.2f} s<extra></extra>",
                            )
                        )
                        if timing_tolerance_seconds is not None:
                            timing_chart.add_hline(
                                y=timing_tolerance_seconds,
                                line_dash="dash",
                                line_color="#ff7777",
                            )
                            timing_chart.add_hline(
                                y=-timing_tolerance_seconds,
                                line_dash="dash",
                                line_color="#ff7777",
                            )
                        timing_chart.update_layout(
                            template="plotly_dark",
                            title="Forecast target timing deviation",
                            height=280,
                            paper_bgcolor="#0b1626",
                            plot_bgcolor="#0b1626",
                            xaxis_title="Forecast target timestamp (IST)",
                            yaxis_title="Observed timing deviation (s)",
                        )
                        st.plotly_chart(
                            timing_chart,
                            width="stretch",
                            key="model-performance-timing",
                        )
        else:
            st.info("No valid forecast evaluations were found for this experiment, VM, and time range. No performance score is fabricated.")
        with st.expander("Saved test-set metrics"):
            try:
                config = json.loads((PHASE3_DIR / "artifacts" / "model_config.json").read_text(encoding="utf-8"))
                test_metrics = config.get("test_metrics", {})
                st.caption("Saved model evaluation results; these are not live accuracy.")
                metric_columns = st.columns(3)
                metric_columns[0].metric("Test MAE", f"{test_metrics['mae_mib']:.2f} MiB" if test_metrics.get("mae_mib") is not None else "N/A")
                metric_columns[1].metric("Test RMSE", f"{test_metrics['rmse_mib']:.2f} MiB" if test_metrics.get("rmse_mib") is not None else "N/A")
                metric_columns[2].metric("Test R²", f"{test_metrics['r2']:.4f}" if test_metrics.get("r2") is not None else "N/A")
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                st.warning(f"Saved model evaluation metrics are unavailable: {exc}")

    with tabs[6]:
        st.subheader("Controller event viewer")
        log_rows = controller_events.copy()
        if log_rows.empty:
            st.info("No controller events are available in the JSONL logs.")
        else:
            if selected_vm != "All VMs" and "vm_id" in log_rows:
                log_rows = log_rows.loc[
                    log_rows["vm_id"].isna() | log_rows["vm_id"].eq(selected_vm)
                ].copy()
            result = log_rows.get(
                "result", pd.Series(pd.NA, index=log_rows.index)
            ).fillna("")
            log_rows["status"] = result.astype(str).replace("", "Recorded")
            verified_ids = set(verified_records["record_id"].dropna().astype(str))
            log_rows.loc[
                log_rows["event"].eq("action_dispatch"), "status"
            ] = "Dispatched (not verified)"
            log_rows.loc[
                log_rows["event"].eq("action")
                & log_rows["record_id"].astype(str).isin(verified_ids),
                "status",
            ] = "Succeeded (verified)"
            log_rows.loc[
                log_rows["event"].eq("action")
                & result.astype(str).str.startswith("blocked"),
                "status",
            ] = "Blocked (not executed)"
            log_rows.loc[
                log_rows["event"].eq("action")
                & result.astype(str).eq("success")
                & ~log_rows["record_id"].astype(str).isin(verified_ids),
                "status",
            ] = "Unverified (readback unavailable)"
            log_rows.loc[
                log_rows["event"].eq("decision")
                & log_rows["mode"].eq("dry_run")
                & result.astype(str).eq("would_apply"),
                "status",
            ] = "Proposed (dry-run)"
            log_rows.loc[
                log_rows["event"].eq("decision")
                & result.astype(str).str.startswith("blocked"),
                "status",
            ] = "Blocked (decision; not executed)"
            log_rows.loc[
                log_rows["event"].eq("decision")
                & result.astype(str).str.startswith("hold"),
                "status",
            ] = "Hold (no resize requested)"
            log_rows.loc[
                log_rows["event"].eq("action")
                & result.astype(str).isin(["error", "failed"]),
                "status",
            ] = "Failed"
            log_rows.loc[
                log_rows["event"].eq("action")
                & result.astype(str).eq("recovered"),
                "status",
            ] = "Recovered; original request not successful"
            log_rows.loc[
                log_rows["event"].eq("safety_recovery")
                & result.astype(str).eq("failed"),
                "status",
            ] = "Safety recovery failed"

            def format_event_details(row):
                detail_value = next(
                    (
                        value
                        for value in (
                            row.get("error"),
                            row.get("reason"),
                            row.get("predicted_memory_mib"),
                            row.get("guest_memory_used_mib"),
                            row.get("result"),
                        )
                        if not is_missing(value) and str(value).strip()
                    ),
                    None,
                )
                details = (
                    str(detail_value)
                    if detail_value is not None
                    else "Controller event recorded"
                )
                phase = row.get("workload_phase")
                profile = row.get("workload_profile")
                if not is_missing(phase):
                    details += f" · Phase: {phase}"
                    if not is_missing(profile) and str(profile).strip():
                        details += f" ({profile})"
                return details

            log_rows["details"] = log_rows.apply(format_event_details, axis=1)
            log_rows["severity"] = "INFO"
            blocked_mask = (
                log_rows["status"].astype(str).str.startswith("Blocked")
                | log_rows["status"].astype(str).str.contains(
                    "cooldown|confirmation|reserve", case=False, regex=True
                )
            )
            log_rows.loc[blocked_mask, "severity"] = "WARNING"
            error_mask = (
                log_rows["status"].astype(str).str.startswith("Failed")
                | log_rows["status"].eq("Safety recovery failed")
                | (
                    log_rows.get("error", pd.Series("", index=log_rows.index))
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .ne("")
                    & ~blocked_mask
                )
            )
            log_rows.loc[error_mask, "severity"] = "ERROR"
            log_rows.loc[
                log_rows["status"].astype(str).str.startswith("Recovered"),
                "severity",
            ] = "WARNING"
            event_types = sorted(log_rows["event"].dropna().astype(str).unique())
            modes = sorted(log_rows["mode"].dropna().astype(str).unique())
            actions = sorted(log_rows["action"].dropna().astype(str).unique())
            results = sorted(result.astype(str).replace("", "Missing").unique())
            filters = st.columns(3)
            event_filter = filters[0].multiselect(
                "Event types",
                event_types,
                key="system-event-type-filter",
            )
            mode_filter = filters[1].selectbox(
                "Mode",
                ["All", *modes],
                key="system-event-mode-filter",
            )
            action_filter = filters[2].selectbox(
                "Action",
                ["All", *actions],
                key="system-event-action-filter",
            )
            filters = st.columns(3)
            result_filter = filters[0].selectbox(
                "Result",
                ["All", *results],
                key="system-event-result-filter",
            )
            severity_filter = filters[1].selectbox(
                "Severity",
                ["All", "INFO", "WARNING", "ERROR"],
                key="system-event-severity-filter",
            )
            search_text = filters[2].text_input(
                "Search event details",
                key="system-event-search",
            )
            if event_filter:
                log_rows = log_rows.loc[log_rows["event"].isin(event_filter)]
            if mode_filter != "All":
                log_rows = log_rows.loc[log_rows["mode"].astype(str) == mode_filter]
            if action_filter != "All":
                log_rows = log_rows.loc[log_rows["action"].astype(str) == action_filter]
            if result_filter != "All":
                log_rows = log_rows.loc[
                    log_rows["result"].fillna("Missing").astype(str) == result_filter
                ]
            if severity_filter != "All":
                log_rows = log_rows.loc[log_rows["severity"] == severity_filter]
            if search_text.strip():
                searchable = log_rows[
                    ["details", "source", "event", "status", "vm_id"]
                ].fillna("").astype(str).agg(" ".join, axis=1)
                log_rows = log_rows.loc[
                    searchable.str.contains(search_text.strip(), case=False, regex=False)
                ]
            if log_rows.empty:
                st.info("No events match the selected experiment, time range, VM, and event filters.")
            else:
                log_rows = log_rows.sort_values(
                    "timestamp", ascending=False, kind="stable"
                )
                display_rows = log_rows.head(100).copy()
                display_rows["Timestamp (IST)"] = display_rows["timestamp"].map(
                    format_timestamp_ist
                )
                st.dataframe(
                    display_rows[
                        [
                            "Timestamp (IST)", "vm_id", "event", "mode",
                            "action", "severity", "status", "details", "source",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                    key="system-event-log-table",
                )
                st.caption(
                    f"Showing {len(display_rows)} of {len(log_rows)} matching events. "
                    "Safety blocks are warnings, not execution failures."
                )
                with st.expander("Raw JSONL events"):
                    raw = display_rows.copy()
                    raw["raw_json"] = raw.apply(
                        lambda row: json.dumps(
                            {
                                key: value
                                for key, value in row.items()
                                if key not in {"raw_json"}
                                and not (
                                    isinstance(value, float) and np.isnan(value)
                                )
                            },
                            default=str,
                            ensure_ascii=False,
                        ),
                        axis=1,
                    )
                    st.dataframe(
                        raw[["Timestamp (IST)", "source", "record_id", "raw_json"]],
                        width="stretch",
                        hide_index=True,
                    )


render_dashboard()
