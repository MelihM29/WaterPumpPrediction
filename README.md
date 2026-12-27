# Pump it Up – Zustand von Wasserstellen in Tansania

**Stand 28. Dezember 2026** · Vier Trainingsverfahren lokal im Kurztest geprüft · Vollständiger Clusterlauf und Einreichung stehen aus

## Erste Trainingsrunde

Die [Anleitung für Laptop, Git-Transfer und Galvani](TRAINING.md) beschreibt den startbereiten Vergleich von CatBoost, Random Forest, XGBoost und LightGBM. Nach Einrichtung der Umgebung startet `bash cluster/submit.sh` vier CPU-Aufträge und den anschließenden Vergleich. Der Standardlauf reserviert einen separaten Abschlusstest. Die Einreichungsdatei entsteht erst bei der ausdrücklichen Finalisierung eines ausgewählten Modells.

**Empfehlung.** Zuerst CatBoost mit den Orts-, Betreiber- und Technikangaben trainieren und mit Random Forest vergleichen. Danach gezielt prüfen, was die Zustände benachbarter Anlagen zusätzlich erklären. Der Uni-Cluster lohnt sich vor allem für wiederholte Modellvergleiche, neuronale Tabellenmodelle und Ensembles.

[Zum Versuchsplan mit Modellauswahl, Validierung und Cluster-Einsatz](EXPERIMENTE.md) · [Datencheck reproduzieren](datencheck.py)

## Aufgabe und Erfolgskriterium

Im [DrivenData-Übungswettbewerb](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/page/23/) soll jede Wasserstelle genau einer Zustandsklasse zugeordnet werden. Die Daten stammen aus dem tansanischen Wasserministerium und wurden über die Plattform [Taarifa](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/page/24/) zusammengeführt. Das Ziel ist, Wartungsbedarf besser einzuschätzen. Erfasst ist der Zustand zum Beobachtungszeitpunkt. Für die Zeit bis zum nächsten Ausfall fehlen Verlaufsdaten.

| Zielwert `status_group` | Bedeutung | Trainingszeilen | Anteil |
|---|---|---:|---:|
| `functional` | Betriebsfähig, keine Reparatur nötig | 32.259 | 54,31 % |
| `functional needs repair` | Betriebsfähig, Reparatur nötig | 4.317 | 7,27 % |
| `non functional` | Außer Betrieb | 22.824 | 38,42 % |

Die [Wettbewerbsmetrik](https://community.drivendata.org/t/what-to-code-the-classification-rate-and-what-does-it-mean/639) ist **Accuracy**, der Anteil exakt richtiger Zuordnungen. Immer `functional` zu wählen ergibt auf den Trainingsdaten 54,31 %. Um sichtbar zu machen, wie viele der 4.317 Reparaturfälle wir erkennen, berichten wir zusätzlich den Recall dieser Klasse sowie Präzision, Macro-F1 und die Konfusionsmatrix.

## Lokale Daten

| Datei | Inhalt | Zeilen |
|---|---|---:|
| `4910797b-ee55-40a7-8668-10efd5c1b960.csv` | Trainingsmerkmale | 59.400 |
| `0bf8bc6e-30d0-4c50-956a-603fc693d966.csv` | Trainingslabels | 59.400 |
| `702ddfc5-68cd-4d1d-a0de-f5f566f76d91.csv` | Testmerkmale | 14.850 |
| `SubmissionFormat.csv` | Abgabevorlage mit Platzhaltern | 14.850 |

Alle IDs sind je Datei eindeutig. Training und Labels passen vollständig zusammen. Trainings- und Test-IDs sind disjunkt. Beide Merkmalstabellen enthalten dieselben 39 Felder plus `id`. Die [vorgegebene Abgabe](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/page/25/) enthält nur `id,status_group` in der Reihenfolge der Vorlage. Die ID dient ausschließlich der Zuordnung.

Die Merkmale beschreiben Standort und Bevölkerung, Baujahr und Erfassungsdatum, Wassermenge und -qualität, Quelle, Entnahmetechnik, Finanzierung, Betreiber und Gebühren. `num_private` hat auf der Projektseite keine nähere Definition. Seine Bedeutung bleibt offen.

## Der wichtigste Befund für die Modellwahl

**Bei 86,13 % der Testwasserstellen mit nutzbaren Koordinaten liegt eine Trainingswasserstelle höchstens einen Kilometer entfernt.** Zudem teilen 14.838 von 14.850 Testzeilen einen Ward mit dem Training. Wir identifizieren einen Ward über `region`, `lga` und `ward`, weil 88 Ward-Namen in mehreren lokalen Verwaltungsgebieten (LGAs) vorkommen.

| Vergleich | Bekannter Ward | Median zum nächsten Trainingspunkt | Höchstens 1 km |
|---|---:|---:|---:|
| Offizieller Test gegen Training | 99,92 % | 318 m | 86,13 % |
| Geschichtete Kreuzvalidierung | 99,88 % | 353 m | 83,17 % |
| Ganze Wards zurückgehalten | 0 % | 4.670 m | 6,70 % |
| Ganze LGAs zurückgehalten | 0 % | 16.091 m | 0,77 % |

Für die Diagnose wurden die 59.400 gelabelten Zeilen in jeweils fünf Teile aufgeteilt. Die Distanzen beziehen sich nur auf verwertbare GPS-Paare, im Test auf 14.393 Punkte. Die geschichtete Aufteilung kommt der beobachteten Testgeografie am nächsten. Wie DrivenData die Daten tatsächlich aufgeteilt hat, bleibt offen. Die beiden räumlich getrennten Tests untersuchen die Übertragbarkeit auf neue Gebiete.

**Was ein Nachbar verrät.** Bei 18.584 von 27.391 Trainingspaaren mit mehr als 0 und höchstens 250 m Abstand stimmt der Status überein (67,85 %). Über alle Paare mit GPS sind es 45,13 %. Ein engerer Vergleich berücksichtigt die Zusammensetzung der Standorte.

- Für 16.479 nahe Paare stimmen Ward, Wasserstellentyp und Wassermengen-Kategorie überein. Trockene Anlagen sind hier ausgeschlossen. **76,42 %** dieser Paare haben denselben Status.
- Würde man die Labels nur innerhalb der jeweiligen Kombination dieser drei Merkmale zufällig vertauschen, wären im Mittel **69,35 %** zu erwarten. Der Wert ist analytisch berechnet. Die Differenz motiviert einen eigenen Versuch mit Nachbarschaftsmerkmalen. Sie misst keinen Gewinn an Modellgenauigkeit. Einzelne Anlagen können zu mehreren Paaren beitragen.

## Datenqualität und Konsequenzen

| Beobachtung im Training, soweit nicht anders angegeben | Konsequenz für die Modellierung |
|---|---|
| Von 6.246 als `dry` erfassten Wasserstellen sind 6.052 außer Betrieb (96,89 %). | `quantity` beibehalten. Die 194 Ausnahmen sprechen gegen eine feste Regel. |
| Bei 1.812 Trainings- und 457 Testzeilen steht das Koordinatenpaar bei Länge 0 und Breite −0,00000002. | Als fehlendes GPS markieren und aus Distanzberechnungen ausschließen. |
| 20.709 Baujahre sind 0, neun liegen nach dem Erfassungsjahr. Nur 31 Erfassungen liegen außerhalb 2011–2013. | Alter nur für plausible Baujahre berechnen. Erfassungsjahr kann auch regionale Erhebungsabläufe widerspiegeln. |
| `population`, `gps_height` und `amount_tsh` sind in 35,99 %, 34,41 % bzw. 70,10 % der Fälle 0. | Pro Feld prüfen, ob eine Null als Messwert oder als Platzhalter hilfreicher ist. |
| `scheme_name` fehlt 28.166-mal. `wpt_name` hat 37.400 verschiedene Werte. In 8.450 Testzeilen ist der Name im Training unbekannt. | Fehlende und unbekannte Namen getrennt behandeln. Den Nutzen der Namen gegen eine Variante ohne Namen testen. |
| `recorded_by` ist konstant. `quantity_group` ist identisch zu `quantity`. `payment` und `payment_type` entsprechen sich eindeutig. | Zu Beginn `recorded_by`, `quantity_group` und `payment_type` entfernen. Es bleiben 36 Ausgangsmerkmale. |
| 72 Trainingszeilen gehören ohne ID zu mehrfach vorhandenen Merkmalsmustern. 20 Testzeilen entsprechen einem Trainingsmuster. | Identische Trainingsmuster im selben Fold halten, jede Zeile erhalten. |

## Einordnung und Wettbewerbsregeln

[DrivenData dokumentiert historische Lösungen](https://github.com/drivendataorg/pump-it-up) mit bis zu 82,65 % in dieser Auswahl von 2017. Für 2026 berichten [Anthony Watts](https://anthonypwatts.co.uk/projects/pump-it-up/) 83,04 % mit CatBoost-Varianten und [Hassam Asghar](https://hassamasghar.com/projects/pump-it-up-water-pumps/) 83,08 % für ein Team-Ensemble. Die beiden Berichte bewerten den Nutzen räumlicher Zustandsmerkmale unterschiedlich. Das macht den direkten Vergleich besonders interessant. Die Zahlen sind historische öffentliche Ergebnisse. Unsere eigene Leistung ist noch offen.

Die [offiziellen Regeln](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/rules/) schließen zusätzliche Datenquellen ohne ausdrückliche Ausnahme aus. Damit entfallen etwa Wetterdaten, externe Karten und nachgeschlagene Wasserstellen. Wettbewerbsdaten nur für den erlaubten Zweck und Zeitraum verwenden, vor Zugriff Dritter schützen und keinen Code privat außerhalb des Teams teilen. Rohdaten gehören weder in ein öffentliches Repository noch in externe Modell-APIs. Für extern vortrainierte Gewichte ist auf den geprüften Projektseiten keine eindeutige Freigabe erkennbar. Ihr Einsatz bleibt von Regel- und Lizenzprüfung abhängig.

Die [Datenseite](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/data/) erfordert eine Anmeldung. Grundlage der Analyse sind die vier vorhandenen Dateien. Die Live-Platzierungen im [Leaderboard](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/leaderboard/) und das konkrete Tageslimit waren im öffentlichen Abruf nicht sichtbar. Vor der ersten Abgabe im eigenen Konto prüfen.

## Datencheck wiederholen

`python -X utf8 -B datencheck.py` liest die vier CSV-Dateien im Projektordner und gibt die Kennzahlen aus. Der Lauf verändert keine CSV-Datei und trainiert kein Modell. Getestet mit Python 3.11.3, pandas 2.2.3, NumPy 1.26.4, SciPy 1.14.1 und scikit-learn 1.5.2.
