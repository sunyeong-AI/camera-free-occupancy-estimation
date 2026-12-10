# Data card

## Source and licence

Singh, A., and Chaudhari, S. (2018). Room Occupancy Estimation. UCI Machine Learning Repository. DOI: `10.24432/C5P605`. Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). [UCI dataset and documentation](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

## Data preparation and fingerprint

Extract `Occupancy_Estimation.csv` from the official UCI archive or use the verified team copy. Place the unchanged file at `data/raw/Occupancy_Estimation.csv` relative to the repository root. Git excludes the raw CSV. `occupancy.data.load_data()` reads the file from this location.

- File size: 931,630 bytes.
- SHA-256: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`
- The official CSV and the team copy matched byte for byte.

## Structure and target

The raw CSV has 10,129 rows and 19 columns. The loader adds one `timestamp` column by combining `Date` and `Time` on the CSV clock, without a time zone. Types below are the pandas types after loading. Sensor descriptions and units follow UCI. [UCI variable information](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

| Columns | Loaded type | Meaning or unit |
|---|---|---|
| `Date` | `string` | Recorded date (YYYY/MM/DD) |
| `Time` | `string` | Recorded time (HH:MM:SS) |
| `S1_Temp`, `S2_Temp`, `S3_Temp`, `S4_Temp` | `float64` | Temperature in degrees Celsius |
| `S1_Light`, `S2_Light`, `S3_Light`, `S4_Light` | `int64` | Light level in lux |
| `S1_Sound`, `S2_Sound`, `S3_Sound`, `S4_Sound` | `float64` | Amplified sound sensor output in volts |
| `S5_CO2` | `int64` | CO₂ concentration in parts per million (ppm) |
| `S5_CO2_Slope` | `float64` | CO₂ slope over a sliding window. UCI does not specify its unit. |
| `S6_PIR`, `S7_PIR` | `int64` | Binary passive infrared motion readings |
| `Room_Occupancy_Count` | `int64` | Number of people in the room (0–3) |
| `timestamp` (added by loader) | `datetime64[ns]` | Combined recorded date and time |

UCI describes a controlled experiment with occupancy varying from zero to three people. The ground-truth count was recorded manually. The published description gives no further detail about the manual counting protocol. [UCI collection description](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

## Data quality

There are zero missing values, zero duplicate raw rows, and zero duplicate timestamps. All target values belong to the set 0, 1, 2, and 3. Empty rooms account for 81.23% of all rows, and one-person observations are the least common.

| Occupants | Rows | Share |
|---|---:|---:|
| 0 | 8,228 | 81.23% |
| 1 | 459 | 4.53% |
| 2 | 748 | 7.38% |
| 3 | 694 | 6.85% |

## Recording times

The CSV goes from 2017-12-22 10:49:41 to 2018-01-11 09:00:09. The rows are in chronological order.

| Date | First time | Last time | Rows | 0 | 1 | 2 | 3 |
|---|---|---|---:|---:|---:|---:|---:|
| 2017-12-22 | 10:49:41 | 23:59:33 | 1,462 | 637 | 205 | 257 | 363 |
| 2017-12-23 | 00:00:34 | 23:59:54 | 2,779 | 1,997 | 254 | 398 | 130 |
| 2017-12-24 | 00:00:56 | 09:10:50 | 1,064 | 1,064 | 0 | 0 | 0 |
| 2017-12-25 | 09:11:42 | 23:59:36 | 1,716 | 1,716 | 0 | 0 | 0 |
| 2017-12-26 | 00:00:37 | 09:10:01 | 1,063 | 1,063 | 0 | 0 | 0 |
| 2018-01-10 | 15:25:48 | 23:59:58 | 997 | 703 | 0 | 93 | 201 |
| 2018-01-11 | 00:00:28 | 09:00:09 | 1,048 | 1,048 | 0 | 0 | 0 |

Among 10,128 intervals, 3,614 were 30 seconds and 6,373 were 31 seconds (98.61% combined). The median was 31 seconds. Another 133 intervals were 61–62 seconds. Eight intervals exceeded 90 seconds.

| Last record before break | First record after break | Duration |
|---|---|---|
| 2017-12-22 12:42:31 | 2017-12-22 13:08:03 | 25 min 32 sec |
| 2017-12-24 09:10:50 | 2017-12-25 09:11:42 | 24 hr 52 sec |
| 2017-12-26 09:10:01 | 2018-01-10 15:25:48 | 15 days 6 hr 15 min 47 sec |

The other five intervals over 90 seconds ranged from 1 min 32 sec to 3 min 35 sec. UCI and the instructor describe four days of collection. The CSV spans seven calendar dates, and some records continue across midnight. The four-day description cannot be mapped to independent sessions from the CSV timestamps alone. [UCI collection description](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

## Privacy and limitations

The public CSV contains timestamps, sensor readings, and room counts. It contains no names, direct personal identifiers, images, or audio recordings. The sound columns contain voltage readings. The project uses no sponsor data.

The observations come from one room under controlled conditions. Adjacent readings may be dependent, and class coverage varies by date. The January records contain zero, two, and three occupants, so one-person recall cannot be assessed on the final test. The data do not establish performance in other rooms or buildings.

The experiment was conducted in a 6 m × 4.6 m room without HVAC systems in use. Model performance under active heating, ventilation, and air conditioning has not been validated. [UCI collection description](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

## Fixed chronological split

We verified the shared split on the CSV clock, with inclusive starts and exclusive ends. The protocol assigns the same rows to every model and sensor set.

| Block | Start | End | Rows | 0 | 1 | 2 | 3 |
|---|---|---|---:|---:|---:|---:|---:|
| Train | 2017-12-22 00:00:00 | 2017-12-23 00:00:00 | 1,462 | 637 | 205 | 257 | 363 |
| Validation | 2017-12-23 00:15:00 | 2017-12-27 00:00:00 | 6,593 | 5,811 | 254 | 398 | 130 |
| Test | 2018-01-10 00:00:00 | 2018-01-12 00:00:00 | 2,045 | 1,751 | 0 | 93 | 201 |

The first 15 minutes of December 23 exclude 29 rows, all with label 0. The actual observation gaps are 15 min 50 sec between Train and Validation and 15 days 6 hr 15 min 47 sec between Validation and Test. The January break removes no extra rows. All 10,129 rows are accounted for without overlap. The configured boundaries already include the gaps.

Candidate B put a continuous 1-person label run on both sides of the Train–Validation boundary. In the former Train block, the 15-minute lag correlations were 0.85–0.98 for temperature and 0.95 for raw CO₂. The new date boundary keeps that 1-person run in Train and uses the recording break before Test. Both records adjacent to the new Train–Validation gap have label 0. Nearby readings can still be related, and the old lag check does not establish independence or identify individual occupants.

## Prediction inputs and leakage controls

The feature selector uses 15 readings in YAML order across five groups: temperature, light, sound, raw CO₂, and PIR. The input check on Train and Validation confirmed that each feature matches the sensor value in the same source row. The selector adds no shifted values, rolling statistics, or values from future rows.

- `Date`, `Time`, and `timestamp` are used for ordering, splitting, and checks. They are excluded from model inputs.
- `Room_Occupancy_Count` is the target and is kept separate from the inputs.
- `S5_CO2_Slope` is excluded because UCI describes a sliding window without confirming that it uses only past readings. The project uses raw CO₂. [UCI variable information](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

The protocol fits preprocessing and models on Train and uses Validation for model and sensor selection. The final refit uses fixed settings and Train + Validation, excluding gap rows. Test is reserved for one final evaluation.

## Light and time of day

This check used Train and Validation only. For each row, we averaged the four lux readings for this summary and grouped rows by six-hour period and recorded occupancy. The table shows median row-average lux, with row counts in parentheses. A dash means no observations.

| CSV clock (end excluded) | 0 people | 1 person | 2 people | 3 people |
|---|---:|---:|---:|---:|
| 00:00–06:00 | 0.00 (2,056) | — | — | — |
| 06:00–12:00 | 15.75 (1,736) | 65.50 (99) | 129.50 (56) | — |
| 12:00–18:00 | 38.25 (978) | 57.75 (360) | 131.00 (462) | 173.50 (234) |
| 18:00–24:00 | 0.00 (1,678) | — | 80.00 (137) | 144.25 (259) |

At least one light sensor read above 0 lux in 133 of 637 empty Train rows and 2,264 of 5,811 empty Validation rows. At 2017-12-23 15:26:16, the room count was 0 and the four light readings were 91, 23, 49, and 36 lux.

Light readings vary with both time of day and occupancy in these data. A nonzero reading can come from daylight or artificial lighting. The CSV has no switch state or operating schedule, so it cannot confirm that lights were on, identify the light source, or establish a causal relationship or leakage. The Validation sensor comparison can check how much the model relies on light.
