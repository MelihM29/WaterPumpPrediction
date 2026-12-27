# Vier Modelle auf Galvani vergleichen

Die erste Trainingsrunde umfasst ausschließlich CatBoost, Random Forest, XGBoost und LightGBM. Ein Aufruf startet vier unabhängige CPU-Jobs und einen anschließenden Vergleich. Der Vergleich sortiert nach Accuracy und nutzt bei Gleichstand den kleineren Log-Loss. Die Auswahl für den Abschlusstest bleibt eine eigene Entscheidung.

## Auf dem Laptop testen

Im Projektordner in PowerShell mit Python 3.11 ausführen. Für jeden Lauf einen neuen Namen vergeben. Die vier CSV-Dateien können im Projektordner bleiben.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pump train --run runs/lokal01 --smoke --jobs 2
```

Der Kurztest verwendet etwa 2.000 Zeilen, zwei Folds und 8 bis 12 Bäume. Er prüft Datenfluss, paralleles Training und Vergleich. Die Reihenfolge im Kurztest sagt wenig über die Modellqualität im vollständigen Versuch aus. Ohne `--smoke` startet das reguläre Training. Lokal sind mit `--jobs 4` bis zu vier parallele Prozesse möglich. `--threads` gilt pro Prozess.

## Code und Daten per SSH übertragen

Die CSVs, lokale Python-Umgebungen, Modellgewichte und Ergebnisdateien sind durch [.gitignore](.gitignore) vom normalen Git-Import ausgeschlossen. Die [DrivenData-Regeln](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/rules/) beschränken Datenzugriff und private Codeweitergabe. Ein eigener zugriffsbeschränkter Clusterordner ist dafür vorgesehen. Kein externes Git-Hosting ist erforderlich.

Ein möglicher erster Transfer nach Wiederinbetriebnahme. Auf dem Login-Knoten einmalig die privaten Ordner anlegen.

```bash
umask 077
mkdir -p "$WORK/waterpump/data" "$HOME/waterpump-transfer"
printf '%s\n' "$WORK/waterpump/data"
```

In PowerShell den eigenen SSH-Benutzernamen und den ausgegebenen absoluten Datenpfad einsetzen. Die Git-Schritte beziehen sich auf ein neues lokales Repository. Vor dem Commit die vorgemerkten Dateien kontrollieren.

```powershell
$cluster = "BENUTZER@galvani-login.mlcloud.uni-tuebingen.de"
$datenpfad = "/ABSOLUTER/PFAD/waterpump/data"
git init -b main
git add .gitignore .gitattributes pump cluster tests requirements.txt README.md TRAINING.md EXPERIMENTE.md datencheck.py
git diff --cached --name-only
git commit -m "Train and compare four waterpoint classifiers"
git bundle create "$env:TEMP\waterpump.bundle" main
scp "$env:TEMP\waterpump.bundle" "${cluster}:waterpump-transfer/"
$dateien = @(
  "4910797b-ee55-40a7-8668-10efd5c1b960.csv",
  "0bf8bc6e-30d0-4c50-956a-603fc693d966.csv",
  "702ddfc5-68cd-4d1d-a0de-f5f566f76d91.csv",
  "SubmissionFormat.csv"
)
scp @dateien "${cluster}:$datenpfad/"
```

Auf Galvani im eigenen Konto aus dem Bundle auschecken. Bei späteren Änderungen kann ein neues Bundle per SSH übertragen und mit `git fetch "$HOME/waterpump-transfer/waterpump.bundle" main` und `git merge --ff-only FETCH_HEAD` eingespielt werden.

```bash
umask 077
git clone -b main "$HOME/waterpump-transfer/waterpump.bundle" "$HOME/WaterPumpPrediction"
cd "$HOME/WaterPumpPrediction"
sinfo -S+P -o "%18P %8a %20F"
```

## Einmalige Umgebung auf Galvani

Die [Galvani-Anleitung](https://portal.mlcloud.uni-tuebingen.de/user-guide/galvani/galvani_slurm/) listet `cpu-galvani` für CPU-Jobs. Partitionen und Kontingente können sich ändern. Die folgenden Befehle setzen ein eingerichtetes [Conda auf Galvani](https://portal.mlcloud.uni-tuebingen.de/user-guide/tutorials/conda/) voraus. Installation und Tests in einer interaktiven Slurm-Zuteilung ausführen.

```bash
srun --partition=cpu-galvani --ntasks=1 --cpus-per-task=2 --mem=8G --time=00:45:00 --pty bash
cd "$HOME/WaterPumpPrediction"
export CONDA_PKGS_DIRS="$WORK/.conda/pkgs"
conda create -y -p "$WORK/.conda/waterpump" python=3.11 pip
export PUMP_PYTHON="$WORK/.conda/waterpump/bin/python"
export PUMP_DATA="$WORK/waterpump/data"
"$PUMP_PYTHON" -m pip install --no-cache-dir -r requirements.txt
"$PUMP_PYTHON" -m unittest discover -s tests -v
exit
```

## Start auf dem Login-Knoten

```bash
cd "$HOME/WaterPumpPrediction"
bash cluster/submit.sh --smoke
squeue -u "$USER"
```

Nach erfolgreichem Kurztest den vollständigen Vergleich starten.

```bash
bash cluster/submit.sh
```

Das Skript verwendet standardmäßig die Python-Umgebung und den Datenordner aus der Anleitung. Bei anderen Pfaden vor dem Aufruf `PUMP_PYTHON` und `PUMP_DATA` als absolute Pfade exportieren. Das [Slurm-Array](https://slurm.schedmd.com/job_array.html) fordert pro Modell sechs CPU-Kerne, 16 GB RAM und maximal sechs Stunden an. Es reserviert keine GPUs. Die Werte sind Startwerte. Die tatsächliche Parallelität hängt von freien Ressourcen und dem Konto ab.

Jeder Aufruf legt unter `$WORK/waterpump/runs/` einen separaten Ordner mit Quellcodekopie und Logs an. Der Pfad und beide Job-IDs erscheinen beim Start. Der Vergleich wartet per `afterok` auf alle vier erfolgreichen Aufgaben. Die SSH-Verbindung kann nach dem Absenden geschlossen werden.

| Datei im Laufordner | Inhalt |
|---|---|
| `comparison.csv` | Accuracy, Macro-F1, Recall und Präzision der Reparaturklasse, Log-Loss, Streuung der Fold-Accuracy und Laufzeit in Sekunden |
| `<modell>/metrics.json` | Je Fold und insgesamt alle Klassenmetriken, Konfusionsmatrix, Konfiguration und Versionen |
| `<modell>/oof.csv` | Je Entwicklungs-ID der Fold, die wahre Klasse und drei aus der Validierung stammende Wahrscheinlichkeiten |
| `logs/` | Getrennte Standardausgabe und Fehler für die vier Trainingsjobs und den Vergleich |

Die Reihenfolge der Klassen ist `0 = functional`, `1 = functional needs repair`, `2 = non functional`. In der Konfusionsmatrix stehen die wahren Klassen in den Zeilen. Fehlt der Vergleich, zuerst die Fehlerdateien prüfen. Mit `sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS,ExitCode` lässt sich ein Abbruch untersuchen. Nach einem korrigierten Lauf einen neuen Laufordner verwenden.

## Was wird verglichen?

- Von den 59.400 Trainingszeilen bleiben bei Seed 42 zunächst 11.881 für den Abschlusstest reserviert. Auf den übrigen 47.519 Zeilen werden identische, nach Klassen geschichtete Folds verwendet. Exakte Duplikate bleiben zusammen. Jede Entwicklungszeile wird genau einmal als Validierungszeile vorhergesagt. Modellauswahl und Vergleich benötigen keine Testdaten.
- Alle Modelle erhalten technische und geografische Merkmale, Baualter, Nullindikatoren, Ortskombinationen, Kategoriehäufigkeiten und geglättete Klassenanteile. CatBoost bekommt außerdem die Kategorien direkt. Die drei anderen Modelle erhalten One-Hot-Spalten für kleinere Kategorien. Der Vergleich bewertet die kompletten Vorhersageverfahren einschließlich ihrer Kodierung.
- Für jede Trainingszeile stammen die zusätzlichen Statistiken aus vierfacher innerer Kreuzvalidierung. Damit gehen die eigenen Labels und die des äußeren Prüfteils nicht in die Eingaben ein. Die 5, 15 und 50 nächsten Standorte liefern Distanzen und Statusanteile. Ungültiges GPS wird separat markiert. Der geografische Bezug ist für den Wettbewerb nützlich, seine Übertragbarkeit prüfen wir separat.
- Die Modellparameter einschließlich der Baumzahl sind im [Modul für die vier Modelle](pump/models.py) fest vorgegeben. Kein äußerer Validierungsfold bestimmt die Trainingsdauer. Der Vergleich prüft Programmversion, Daten, Klassen, Fold-Zuordnung und IDs auf Übereinstimmung. Die fünf Fold-Werte sind keine unabhängigen Wiederholungen.

Zwei optionale Kontrollläufe nach der ersten Runde prüfen den Nutzen der Nachbarschaft und die Übertragbarkeit auf unbekannte Wards. Jeder Befehl erzeugt einen neuen Vergleich der vier Modelle.

```bash
bash cluster/submit.sh --no-neighbors
bash cluster/submit.sh --split ward
```

## Erst nach der Modellauswahl

Ein vollständiger geschichteter Lauf erlaubt einen separaten Abschlusstest. Dafür den ausgegebenen Laufpfad und den ausgewählten Modellnamen einsetzen. Mögliche Namen sind `catboost`, `random_forest`, `xgboost` und `lightgbm`. In diesem Beispiel steht CatBoost als Platzhalter.

```bash
RUN="$WORK/waterpump/runs/LAUFORDNER"
cd "$RUN"
srun --partition=cpu-galvani --ntasks=1 --cpus-per-task=6 --mem=16G --time=06:00:00 \
  "$WORK/.conda/waterpump/bin/python" -u -B -m pump finalize --model catboost \
  --run "$RUN" --data "$WORK/waterpump/data" --threads 6
```

Die SSH-Verbindung für diesen interaktiven Aufruf offen lassen. Das gewählte Verfahren wird auf allen Entwicklungszeilen trainiert und einmal auf den reservierten Zeilen bewertet. Anschließend erfolgt ein neues Training auf allen 59.400 Beispielen. In `final/` entstehen `holdout.json`, `predictor.joblib` mit Vorverarbeitung, `test_probabilities.csv` und die formatgeprüfte `submission.csv` mit 14.850 Zeilen. Die finale Auswahl nur einmal vornehmen. Es erfolgt kein automatischer Upload. Die Modellartefakte enthalten Informationen aus den Trainingsdaten und müssen privat bleiben.

Die Bewertung beschreibt den in den historischen Daten erfassten Zustand. Für reale Wartungsentscheidungen wären aktuelle lokale Prüfungen, Fehlkosten und eine unabhängige Validierung vor Ort erforderlich.
