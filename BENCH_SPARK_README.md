# Spark Model Benchmark — Anleitung

Benchmarkt die 5 lokalen Ollama-Modelle auf Spark gegen die 10 Heidelberg-Testfälle und eure
anonymisierten LYM/LEU-Tumorboard-Fälle, über die echte HemaGuide-Pipeline. Ergebnis pro Gruppe:
`review.xlsx` (Basis für den manuellen Korrektheits-Check) und `report.html` (Tokens/Sekunde,
Latenz, Speicherverbrauch pro Modell).

## 1. Fälle ablegen

```
query_input/heidelberg_test/                  10 Heidelberg-Testfälle (.docx)
query_input/heidelberg_test_ground_truth/     gleicher Dateiname, nur der echte Beschluss
query_input/lym_real/                         anonymisierte LYM-Fälle (.docx)
query_input/lym_real_ground_truth/            gleicher Dateiname, nur der echte Beschluss
query_input/leu_real/                         anonymisierte LEU-Fälle (.docx)
query_input/leu_real_ground_truth/            gleicher Dateiname, nur der echte Beschluss
```

Ground Truth ist pro Fall optional — fehlt sie, zeigt `review.xlsx` explizit
"kein Judge-Urteil möglich" statt einer leeren Zelle.

Alle diese Ordner sind bereits über `.gitignore` (`query_input/`) ausgeschlossen — die
Patientendaten landen nie im Git-Repo. Das gilt auch für `results/`, wo die generierten
Beschlüsse (abgeleitet aus den echten Fällen) landen — auch dieser Ordner ist per `.gitignore`
ausgeschlossen.

## 2. (Optional) Ulm-Flowchart-Vergleich

Nur nötig, wenn ihr Standard- vs. Ulm-Flowchart für eine Teilmenge LYM/LEU-Fälle vergleichen wollt:

1. Ulm-Flowchart-Dokument (deckt mehrere Entitäten ab) ablegen unter
   `data/flowchart_ulm/flowchart.txt`. Dieser Ordner ist per `.gitignore` ausgeschlossen.
2. In `bench_spark/config.py` bei `CASE_GROUPS["lym_real"]["ulm_case_ids"]` bzw.
   `CASE_GROUPS["leu_real"]["ulm_case_ids"]` die Case-IDs eintragen (Dateiname ohne `.docx`, z.B.
   `["fall_012", "fall_045"]`) — die ~5 Fälle, die zusätzlich mit dem Ulm-Flowchart laufen sollen.

Falls `ulm_case_ids` befüllt ist, aber `data/flowchart_ulm/flowchart.txt` fehlt, bricht der Lauf
nicht ab: es gibt eine deutliche Warnung im Log, und nur der Standard-vs-Ulm-Vergleich für die
betroffene Gruppe wird komplett übersprungen — die normalen Läufe dieser Gruppe laufen trotzdem
durch.

Diese Läufe verwenden deutlich mehr Prompt-Tokens (ein kombiniertes Mehr-Entitäten-Dokument statt
eines Einzel-Entity-Flowcharts) — `review.xlsx` weist das explizit in der Spalte
"kontext_anmerkung" aus, damit es beim Lesen nicht als "Modell ist langsamer" missverstanden
wird. (`report.html`s Ulm-Vergleichschart zeigt nur Tokens/Sekunde, also die reine
Generierungsgeschwindigkeit — nicht die Prompt-Größe; die Token-Anmerkung steht nur in
`review.xlsx`.)

## 3. Smoke-Test (immer zuerst!)

```bash
HemaGuide_venv/bin/python bench_spark.py --smoke-test
```

Läuft in wenigen Minuten durch: je 1 Fall aus jeder der drei Gruppen, mit `gpt-oss:20b` als
Entscheidungsmodell. Der Judge ("Maester Truesight") läuft aber auch im Smoke-Test mit dem
echten `gpt-oss:120b`, nicht mit dem schnellen Smoke-Test-Modell — ein kaputtes Judge-Setup soll
hier auffallen und nicht erst mitten im mehrstündigen vollen Lauf. Ergebnis liegt unter
`results/bench_spark_smoketest/<gruppe>/`. Erst wenn das ohne Fehler durchläuft, den vollen Lauf
starten.

## 4. Voller Lauf

Kann mehrere Stunden dauern (besonders `gpt-oss:120b`). Da Spark per SSH erreicht wird, das
Ganze in `tmux` starten, damit ein Verbindungsabbruch den Lauf nicht killt:

```bash
tmux new -s bench
HemaGuide_venv/bin/python bench_spark.py
# Trennen mit Strg+B, D — später wieder verbinden mit: tmux attach -t bench
```

Der Lauf ist resumable: egal ob er komplett abbricht (Absturz, Internet weg für einen
ADVANCED/MOLECULAR-Fall, manuell gestoppt) oder nur eine einzelne Fall×Modell-Kombination
fehlschlägt (z.B. kurzer Netzwerkaussetzer) — einfach denselben Befehl erneut ausführen. Nur
erfolgreich abgeschlossene Fall×Modell-Kombinationen werden übersprungen; jede fehlgeschlagene
wird beim nächsten Lauf automatisch neu versucht, auch mitten in einem ansonsten erfolgreichen
Durchlauf.

## 5. Ergebnisse

```
results/bench_spark/heidelberg_test/review.xlsx   ← manuell ausfüllen: Spalten "korrekt_manuell",
results/bench_spark/heidelberg_test/report.html      "anmerkung_manuell"
results/bench_spark/lym_real/review.xlsx
results/bench_spark/lym_real/report.html
results/bench_spark/leu_real/review.xlsx
results/bench_spark/leu_real/report.html
```

`report.html` einfach im Browser öffnen (funktioniert offline, Plotly ist eingebettet).
`review.xlsx` hat pro Fall×Modell eine Zeile (bzw. bis zu zwei bei Heidelberg-Fällen mit
Plain-Ablation, oder bei Ulm-Fällen: Standard- und Ulm-Lauf stehen als getrennte Zeilen
nebeneinander — beides gleichzeitig kommt pro Gruppe nicht vor), inkl. Kurzdiagnose (Spalte
"diagnose") zur Orientierung und Maester Truesights Grounding- und Korrektheits-Voreinschätzung (bei
fehlender Ground Truth: "kein Judge-Urteil möglich") — die beiden letzten Spalten
("korrekt_manuell", "anmerkung_manuell") sind für euren manuellen Check. Ungültige
Steuerzeichen in Modell-Ausgaben werden dabei automatisch entfernt, und eine einzelne
beschädigte Ergebnisdatei lässt `review.xlsx` nicht komplett scheitern (wird übersprungen, mit
Warnung im Log).

**Wichtig:** `review.xlsx` wird bei jedem Lauf aus den Rohdaten neu aufgebaut — eure Einträge in
"korrekt_manuell"/"anmerkung_manuell" gehen dabei aber **nicht** verloren, auch wenn ihr das
Skript erneut laufen lasst (z. B. um eine unterbrochene Gruppe fertigzustellen): das Skript liest
vor dem Neuschreiben die vorhandene Datei ein und übernimmt eure Notizen anhand von
Fall-ID/Modell/Modus wieder in die neue Version.
