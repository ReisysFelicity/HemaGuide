"""Builds a self-contained, offline-capable report.html for one group using Plotly (Plotly JS
embedded inline, so it renders on Spark without internet)."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio

# Custom palette (pink instead of Plotly's default orange as the second series color).
CHART_COLORS = ["#636EFA", "#FF69B4", "#00CC96", "#AB63FA"]


def _load_metrics_df(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for model_dir in sorted(raw_dir.glob("*")):
        if not model_dir.is_dir():
            continue
        for f in sorted(model_dir.glob("*.json")):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    rec = json.load(fh)
            except (json.JSONDecodeError, OSError) as e:
                print(f"WARNUNG: konnte {f} nicht lesen, wird übersprungen: {e}")
                continue
            metrics = rec.get("metrics") or {}
            memory_bytes = rec.get("memory_bytes")
            rows.append({
                "case_id": rec["case_id"],
                "model": rec["model"],
                "run_label": rec["run_label"],
                "tokens_per_second": metrics.get("tokens_per_second", 0.0),
                "wall_seconds": metrics.get("wall_seconds", 0.0),
                # None (not 0.0) when /api/ps didn't return a memory reading for this case, so it
                # can be excluded from memory averages instead of silently counting as "0 GB used".
                "memory_gb": (memory_bytes / 1e9) if memory_bytes is not None else None,
                "error": rec.get("error"),
            })
    return pd.DataFrame(rows)


def build_report_html(raw_dir: Path, group: str, output_path: Path):
    df = _load_metrics_df(raw_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        output_path.write_text(
            f"<h1>{group}</h1><p>Keine Ergebnisse gefunden in {raw_dir}.</p>", encoding="utf-8"
        )
        return

    n_errors = df["error"].notna().sum()
    ok_df = df[df["error"].isna()]  # failed cases are reported separately (n_errors), never
                                     # blended into the performance averages below

    main_df = ok_df[ok_df["run_label"].isin(["main", "plain"])]
    figs = []
    if not main_df.empty:
        fig_speed = px.bar(
            main_df.groupby(["model", "run_label"], as_index=False)["tokens_per_second"].mean(),
            x="model", y="tokens_per_second", color="run_label", barmode="group",
            title=f"{group}: Tokens/Sekunde pro Modell", color_discrete_sequence=CHART_COLORS,
        )
        fig_latency = px.box(
            main_df, x="model", y="wall_seconds", color="run_label",
            title=f"{group}: Laufzeit pro Fall (Sekunden)", color_discrete_sequence=CHART_COLORS,
        )
        figs = [fig_speed, fig_latency]

        # A missing memory reading (None) is excluded rather than treated as "0 GB used" — a
        # single failed /api/ps sample must not drag a model's reported footprint down. Both
        # mean and max are shown: for a hardware-purchase decision, the worst-case (max) context
        # a model will actually be asked to hold matters at least as much as the typical case.
        mem_df = main_df.dropna(subset=["memory_gb"])
        if not mem_df.empty:
            mem_stats = mem_df.groupby("model")["memory_gb"].agg(mean="mean", max="max").reset_index()
            mem_stats = mem_stats.melt(id_vars="model", value_vars=["mean", "max"],
                                        var_name="statistik", value_name="memory_gb")
            fig_memory = px.bar(
                mem_stats, x="model", y="memory_gb", color="statistik", barmode="group",
                title=f"{group}: Speicherverbrauch pro Modell (GB, Mittelwert vs. Maximum)",
                color_discrete_sequence=CHART_COLORS,
            )
            figs.append(fig_memory)

    ulm_df = ok_df[ok_df["run_label"] == "ulm"]
    if not ulm_df.empty:
        standard_subset = ok_df[(ok_df["run_label"] == "main") & (ok_df["case_id"].isin(ulm_df["case_id"]))]
        compare_df = pd.concat([standard_subset, ulm_df])
        fig_ulm = px.bar(
            compare_df.groupby(["model", "run_label"], as_index=False)["tokens_per_second"].mean(),
            x="model", y="tokens_per_second", color="run_label", barmode="group",
            title=f"{group}: Standard vs. Ulm-Flowchart (nur ulm_case_ids-Teilmenge)",
            color_discrete_sequence=CHART_COLORS,
        )
        figs.append(fig_ulm)

    html_parts = [f"<h1>Spark Benchmark — {group}</h1>",
                  f"<p>{len(df)} Läufe, {n_errors} Fehler.</p>"]

    # A model that fails every case in a group would otherwise just be silently absent from
    # every chart above — indistinguishable from "not part of this run" at a glance. Call it out
    # explicitly so a 100%-failed model can't be mistaken for an untested one.
    failed_models = []
    for model_name in sorted(df["model"].unique()):
        model_df = df[(df["model"] == model_name) & (df["run_label"] == "main")]
        if not model_df.empty and model_df["error"].notna().all():
            failed_models.append((model_name, len(model_df)))
    if failed_models:
        items = "".join(f"<li>{m}: alle {n} Fälle fehlgeschlagen — keine Diagramm-Daten</li>"
                         for m, n in failed_models)
        html_parts.append(f"<p><strong>Achtung:</strong></p><ul>{items}</ul>")

    if not figs:
        html_parts.append("<p>Keine erfolgreichen Läufe — keine Diagramme verfügbar.</p>")
    for i, fig in enumerate(figs):
        html_parts.append(pio.to_html(fig, full_html=False,
                                       include_plotlyjs=(i == 0)))
    output_path.write_text("\n".join(html_parts), encoding="utf-8")
