# Versuchsplan für Pump it Up

[Zur Datenübersicht](README.md) · Planungsstand 28. Dezember 2026

**Umsetzungsstand.** Die [erste Trainingsrunde](TRAINING.md) vergleicht CatBoost, Random Forest, XGBoost und LightGBM mit festen Trainingsbudgets. Einige im Plan getrennt aufgeführte Merkmalsblöcke sind gemeinsam implementiert. Die weiteren Modellfamilien und die Hyperparametersuche bleiben spätere Versuche.

**Erste Entscheidung** – Verbessert der Zustand benachbarter Wasserstellen die Vorhersage, wenn das Modell bereits Standort, Technik und Wassermenge kennt? Dafür lassen sich zwei ansonsten identische Modelle vergleichen. Der zweite Vergleich prüft, wie gut sich der Gewinn auf bisher unbekannte Gebiete überträgt.

## 1. Wie wir die Modelle vergleichen

Die bisherigen Auswertungen beschreiben die gesamten Trainingsdaten. Vor dem ersten Training frieren wir die Aufteilung nach `id` ein. Die folgenden Anteile, Seeds und Suchbudgets sind Vorschläge.

1. **Abschlusstest reservieren.** Rund 20 % der gelabelten Daten geschichtet zurücklegen. Identische Merkmalszeilen ohne ID bleiben jeweils zusammen. Den Abschlusstest aus der Modellauswahl, der Merkmalsberechnung und dem vorzeitigen Trainingsabbruch heraushalten. Die schon durchgeführte explorative Analyse bei der Interpretation angeben.
2. **Entwicklung auf den übrigen 80 %.** Fünf Folds mit möglichst denselben Klassenanteilen wie im Original bilden. Seed 42 und dieselbe Duplikatregel verwenden. Pro Durchlauf auf vier Folds lernen und den fünften vorhersagen. Diese Out-of-Fold-Vorhersagen (OOF) enthalten je Zeile drei Wahrscheinlichkeiten. Alle Modelle sehen dieselben Aufteilungen und dieselbe Klassenreihenfolge. Für Early Stopping einen Teil des jeweiligen Trainingsfolds abtrennen.
3. **Räumliche Übertragbarkeit separat prüfen.** Für die Referenz und die stärksten Kandidaten ganze Wards, danach ganze LGAs zurückhalten. Den Anteil neuer Kategorien und die GPS-Abstände mitprotokollieren. Gebietsgrenzen lassen nahe Nachbarn auf der anderen Seite zu. Bei Bedarf zusätzlich einen räumlichen Puffer um die Validierungspunkte freihalten. [Methodischer Hintergrund zur räumlichen Validierung](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/ecog.02881)
4. **Auswahl absichern.** Die besten Varianten mit weiteren Aufteilungen und Trainings-Seeds wiederholen. Differenzen auf denselben Zeilen auswerten, nach Ward gruppiert bootstrappen und Schwankungen zwischen Seeds getrennt zeigen. Bei kleinen, instabilen Gewinnen die einfachere Variante wählen. Ein einmaliger Vergleich von Referenz und festgelegtem Finalmodell auf dem Abschlusstest schließt die Auswahl ab.

**Ergebnisblatt je Versuch.** Accuracy insgesamt und je Fold entscheidet über das Wettbewerbsmodell. Zusätzlich Macro-F1, Präzision und Recall je Klasse, Konfusionsmatrix, Log-Loss, Laufzeit und Speicherverbrauch erfassen. Fehler nach Region, Entfernung zum nächsten Trainingspunkt, fehlendem GPS und unbekannten Kategorien aufschlüsseln. Bei 0,1 Prozentpunkten Unterschied geht es auf 59.400 Zeilen um rund 59 richtige Zuordnungen.

## 2. Die ersten sechs Versuche

| Versuch | Vergleich und konkrete Änderung | Was wir daraus lernen |
|---|---|---|
| A0 | Immer `functional`, danach multinomiale logistische Regression mit One-Hot-Kodierung und regularisierten Gewichten | Wie viel bringt schon ein additives Modell? |
| A1 | [CatBoost](https://arxiv.org/abs/1706.09516) mit `MultiClass`, zunächst ohne Klassengewichte. 36 Ausgangsmerkmale nach den drei in der [Übersicht](README.md) beschriebenen Streichungen. Kategorien nativ, Kalenderdatum als fortlaufender Tag. | Starke Referenz mit wenig manueller Aufbereitung. |
| A2 | Parallel Random Forest und ExtraTrees, seltene Kategorien bündeln, Häufigkeiten ergänzen. LightGBM und XGBoost mit derselben Datenbasis sowie eigener Kategoriekodierung prüfen. | Welche Modellfamilien haben unterschiedliche Fehler? |
| A3 | Bei A1 Merkmalsblöcke für Alter, Nullwerte und Namen einzeln hinzufügen. Die Rohfassung der Namen gegen normalisierte Varianten vergleichen. | Wo hilft Aufbereitung, wo beseitigt sie Information? |
| A4 | Zum besten bisherigen Merkmalsstand nur räumliche Merkmale ohne Labels ergänzen. | Was erklären Dichte, Erfassungsort und technische Ähnlichkeit allein? |
| A5 | Gegenüber A4 nur lokal geschätzte Klassenanteile ergänzen. Danach getrennt Gebiet, Betreiber und Installateur testen. | Bleibt ein zusätzlicher Nutzen lokaler Zustandsdaten? Wie verändert sich der Reparatur-Recall? |

Jeden vielversprechenden Merkmalsblock auch mit dem besten zweiten Modell prüfen. Für jeden Lauf die Konfiguration, Daten- und Fold-Version, OOF-Wahrscheinlichkeiten und Messwerte speichern.

### Welche Informationen die Modelle bekommen

- **Zeit und Messwerte.** Alter als Erfassungsjahr minus Baujahr, sofern das Baujahr positiv und plausibel ist. Jahr, Monat und fehlendes oder widersprüchliches Baujahr gesondert kodieren. Für `population`, `amount_tsh` und `gps_height` jeweils Rohwert plus Nullindikator gegen eine Variante mit fehlendem Wert testen. Für Netze schiefe, nichtnegative Größen mit `log1p` transformieren und skalieren.
- **Namen und Verwaltung.** Leerzeichen und Großschreibung vereinheitlichen. Seltene Schreibweisen nicht pauschal zusammenführen. Ortsnamen mit ihren übergeordneten Gebieten kombinieren. Zeichenfolgen aus drei bis fünf Buchstaben mit TF-IDF und einem linearen Klassifikator testen, falls unbekannte Namen viele Fehler erzeugen. Das Vokabular entsteht ausschließlich aus den jeweiligen Trainingszeilen.
- **Nachbarschaft ohne Labels.** Koordinaten, mehrere Rastergrößen, Abstand zum ersten und zehnten Nachbarn, Anzahl im Umkreis von 250 m und 1 km, Anteil mit gleichem Wasserstellentyp und Höhendifferenz. Für fehlende Koordinaten einen eigenen Indikator und Verwaltungseinheiten verwenden.
- **Nachbarschaft mit Labels.** Für 5, 15 und 50 Nachbarn gleich oder nach Distanz gewichtete Anteile aller drei Klassen testen. Danach nur vergleichbare Anlagen oder dasselbe Versorgungssystem betrachten. Kleine Gruppen zum übergeordneten Gebiet oder zum Gesamtanteil im Trainingsfold glätten. Gruppengröße mitgeben. Bei fehlendem Standort auf die Gebietsschätzung zurückfallen.

### Schutz vor Informationsleckage

Für jeden Validierungsfold alle gelernten Transformationen und Nachbarschaftsindizes neu auf dessen Trainingsanteil erstellen. Zielabhängige Merkmale für die Trainingszeilen über **weitere innere Folds** berechnen. Dabei sehen weder die Zeile selbst noch ihre exakten Duplikate ihr Label. Für die äußere Validierung darf der komplette zugehörige Trainingsanteil als Referenz dienen. Dasselbe Trennprinzip gilt für Early Stopping, Stacking und die spätere Testvorhersage.

Zwei automatische Prüfungen vor größeren Läufen einbauen. Ein Vertauschen der äußeren Validierungslabels muss alle Eingabemerkmale und Vorhersagen unverändert lassen. Für jede Nachbarschaft muss die Menge der Referenz-IDs vollständig im erlaubten Trainingsanteil liegen.

## 3. Welche weiterführenden Ansätze sich lohnen

[TabArena](https://arxiv.org/abs/2506.16791) zeigt, wie stark Modellvergleiche von Validierung, Rechenbudget und der Kombination mehrerer Modelle abhängen. Die Reihenfolge unten richtet sich nach den Eigenschaften dieser Wasserstellen. Die verlinkten Arbeiten liefern Hypothesen für eigene Versuche.

| Priorität | Ansatz | Einsatz in diesem Projekt |
|---|---|---|
| Hoch | [TabM](https://arxiv.org/abs/2410.24210) und [RealMLP](https://arxiv.org/abs/2407.04491) | Erste GPU-Versuche mit zufälliger Initialisierung. Gelernte Kategorienvektoren, getrennte Kennzeichnung fehlender Werte und mehrere Seeds gegen die Baumverfahren testen. TabM teilt Parameter zwischen mehreren Vorhersageköpfen. |
| Hoch | [TabR](https://arxiv.org/abs/2307.14338) und [ModernNCA](https://arxiv.org/abs/2407.03257) | Ähnlichkeit aus Technik, Standort und Verwaltung lernen. Prüfen, ob ein technisch ähnlicher Nachbar hilfreicher ist als der geografisch nächste. |
| Hoch | Wahrscheinlichkeitsmittel, Bagging und Stacking | Die stärksten Einzelmodelle zuerst gleich gewichten. Nur ergänzen, wenn gemeinsame Fehler zurückgehen und die Accuracy auf zurückgehaltenen Daten steigt. |
| Mittel | [FT-Transformer](https://arxiv.org/abs/2106.11959), ResNet, TabNet oder SAINT | Aufmerksamkeit zwischen Merkmalen gegen TabM vergleichen. Bei Bedarf maskierte Merkmale ausschließlich auf den jeweiligen Trainingszeilen vortrainieren. |
| Mittel | [xRFM](https://arxiv.org/abs/2508.10053), räumliche k-NN-Verfahren, hierarchische logistische Modelle | Lokale Ähnlichkeit und unterschiedlich zuverlässige Gebietseffekte mit anderen Modellannahmen überprüfen. |
| Mittel | [AutoGluon-Tabular](https://arxiv.org/abs/2003.06505) | Unabhängiger AutoML-Vergleich mit festem Budget, kontrollierten Folds und expliziter Modellauswahl ohne extern vortrainierte Komponenten. |
| Forschungsfrage | [GraphSAGE](https://arxiv.org/abs/1706.02216) oder Graph Attention Networks | Falls A5 hilft, Verbindungen über räumliche Nähe und gemeinsames Versorgungssystem testen. Validierungspunkte nur an Trainingsknoten anbinden. Vorhersagen gegen die einfacheren Nachbarschaftsmerkmale vergleichen. |
| Erst nach Regel- und Lizenzprüfung | [TabICLv2](https://arxiv.org/abs/2602.11139), [TabPFN-3.5](https://arxiv.org/abs/2609.17895), [TabFM](https://arxiv.org/abs/2609.37959) und [TabDPT-Turbo](https://arxiv.org/abs/2608.01400) | Vortrainierte Tabellenmodelle nutzen gelabelte Beispiele als Kontext. Falls für diesen Wettbewerb zulässig, lokal vollständigen Trainingskontext gegen eine Auswahl ähnlicher Beispiele testen. Speicherbedarf und Kontextgrenzen je Modell messen. |

Ein großes Sprachmodell von Grund auf zu trainieren hat hier geringe Priorität. Die Textfelder enthalten überwiegend kurze Namen. Zeitreihen- und Ausfallzeitmodelle erfordern Beobachtungsverläufe oder Ausfallzeiten, die in den vier Dateien fehlen. Pseudo-Labels für das Testset und synthetisches Oversampling bleiben zunächst außen vor. Beide können Fehler bei seltenen Reparaturfällen verstärken.

### Eigener Versuch zur Reparaturklasse

Die direkte Dreiklassenprognose mit einem zweistufigen Ansatz vergleichen. Stufe eins schätzt die Wahrscheinlichkeit einer betriebsfähigen Anlage `p`. Stufe zwei lernt nur unter betriebsfähigen Anlagen, mit welcher Wahrscheinlichkeit `q` eine Reparatur nötig ist. Die drei Wahrscheinlichkeiten sind `p · (1 − q)`, `p · q` und `1 − p`. Eine harte Entscheidung nach Stufe eins würde Fehler nach unten weitergeben.

Zusätzlich moderate Klassengewichte oder Focal Loss testen. Für die Einreichung wählen wir pro Zeile die Klasse mit der höchsten geschätzten Wahrscheinlichkeit. Für eine mögliche Wartungsanwendung separat darstellen, wie viele zusätzliche Reparaturfälle bei wie vielen Fehlalarmen erkannt würden. Ohne vorgegebene Einsatzkosten gibt es dafür keinen eindeutigen optimalen Schwellenwert.

## 4. Cluster und abschließende Auswahl

| Etappe | Vorgeschlagenes Startbudget | Entscheidung |
|---|---|---|
| Funktionstest | Ein Fold je Pipeline, danach alle fünf Folds mit festen Parametern | Sind Trennung, Klassenreihenfolge, Laufzeiten und Speicher plausibel? |
| Suche | Je 30 bis 50 Optuna-Versuche für die zwei stärksten Baumverfahren. Tiefe bzw. Blattzahl, Lernrate, Mindestblattgröße, Regularisierung und Stichprobenanteile variieren. | Nur stabile Kandidaten weiter optimieren. |
| GPU-Vergleich | Je 10 bis 20 Konfigurationen für TabM und RealMLP. Lernrate, Breite, Dropout, Embeddings und Batchgröße variieren. Nachbarschaftsmodelle anschließend testen. | Einzelgüte und Mehrwert für das Ensemble messen. |
| Bestätigung | Zwei bis vier Finalisten mit drei Seeds, räumlichen Tests und einer festen Referenz | Beste einfache Lösung mit der besten Kombination vergleichen. |

Unabhängige Läufe nach Modell, Konfiguration, Fold und Seed verteilen. Pro Job die CPU-Threads begrenzen und zunächst höchstens eine GPU reservieren. Die Ressourcengrenzen nach einem Probelauf anpassen. Scheduler, Speichersystem, GPU-Typen und Zugangsweg sind offen. Die Daten bleiben im zugriffsbeschränkten Projektbereich.

**Ensemble fair bewerten.** Gewichte oder einen regularisierten logistischen Meta-Klassifikator auf inneren OOF-Prognosen lernen und auf separaten äußeren Folds bewerten. Die Accuracy auf denselben Zeilen, die zum Lernen der Gewichte dienten, wäre zu optimistisch. Bei Gleichstand das einfache Mittel bevorzugen.

**Abschluss.** Nach der einmaligen Kontrolle auf dem reservierten Teil die festgelegte Pipeline auf allen 59.400 Trainingszeilen neu aufbauen. Trainingsmerkmale mit Labelbezug weiter kreuzweise erzeugen. Finales Modell, Konfiguration, Abhängigkeiten und Klassenreihenfolge sichern. Vor einer Einreichung die 14.850 Vorhersagen über `id` in die Vorlage einfügen, auf Vollständigkeit und gültige Klassen prüfen und die CSV ohne Extra-Index erneut einlesen.
