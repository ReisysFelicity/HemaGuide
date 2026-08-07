"""Builds a self-contained, offline-capable report.html for one group using Plotly (Plotly JS
embedded inline, so it renders on Spark without internet)."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio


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
            rows.append({
                "case_id": rec["case_id"],
                "model": rec["model"],
                "run_label": rec["run_label"],
                "tokens_per_second": metrics.get("tokens_per_second", 0.0),
                "wall_seconds": metrics.get("wall_seconds", 0.0),
                "memory_gb": (rec.get("memory_bytes") or 0) / 1e9,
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
            title=f"{group}: Tokens/Sekunde pro Modell",
        )
        fig_latency = px.box(
            main_df, x="model", y="wall_seconds", color="run_label",
            title=f"{group}: Laufzeit pro Fall (Sekunden)",
        )
        fig_memory = px.bar(
            main_df.groupby("model", as_index=False)["memory_gb"].mean(),
            x="model", y="memory_gb", title=f"{group}: Speicherverbrauch pro Modell (GB)",
        )
        figs = [fig_speed, fig_latency, fig_memory]

    ulm_df = ok_df[ok_df["run_label"] == "ulm"]
    if not ulm_df.empty:
        standard_subset = ok_df[(ok_df["run_label"] == "main") & (ok_df["case_id"].isin(ulm_df["case_id"]))]
        compare_df = pd.concat([standard_subset, ulm_df])
        fig_ulm = px.bar(
            compare_df.groupby(["model", "run_label"], as_index=False)["tokens_per_second"].mean(),
            x="model", y="tokens_per_second", color="run_label", barmode="group",
            title=f"{group}: Standard vs. Ulm-Flowchart (nur ulm_case_ids-Teilmenge)",
        )
        figs.append(fig_ulm)

    html_parts = [f"<h1>Spark Benchmark — {group}</h1>",
                  f"<p>{len(df)} Läufe, {n_errors} Fehler.</p>"]
    if not figs:
        html_parts.append("<p>Keine erfolgreichen Läufe — keine Diagramme verfügbar.</p>")
    for i, fig in enumerate(figs):
        html_parts.append(pio.to_html(fig, full_html=False,
                                       include_plotlyjs=(i == 0)))
    output_path.write_text("\n".join(html_parts), encoding="utf-8")
