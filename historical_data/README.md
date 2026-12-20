# XAUUSDm MT5 Historical Data (`2014-01-14` → `2026-12-18`)

Complete max-depth OHLCV + spread history exported from **Exness-MT5Trial17** (`XAUUSDm`, `digits=3`, `point=0.001`) across all timeframes from `M1` to `D1`.

* **Archive:** `XAUUSDm_MT5_M1_to_D1_MAX_2014_2026.zip` (`69.09 MB` compressed / `284.28 MB` raw CSV)
* **Total Bars:** `4,509,828`
* **Timezone:** `UTC` (MT5 bar-open timestamps)
* **CSV Columns:** `time,open,high,low,close,tick_volume,spread,real_volume`

| Timeframe | File Inside ZIP | Rows | Date Range (UTC) | Raw CSV Size |
| :--- | :--- | ---: | :--- | ---: |
| `M1` | `XAUUSDm_M1.csv` | `3,402,346` | `2014-01-14 00:00:00` → `2026-12-18 21:57:00` | `213.63 MB` |
| `M5` | `XAUUSDm_M5.csv` | `683,236` | `2014-01-14 00:00:00` → `2026-12-18 21:55:00` | `43.42 MB` |
| `M15` | `XAUUSDm_M15.csv` | `229,216` | `2014-01-14 00:00:00` → `2026-12-18 21:45:00` | `14.66 MB` |
| `M30` | `XAUUSDm_M30.csv` | `115,619` | `2014-01-14 00:00:00` → `2026-12-18 21:30:00` | `7.44 MB` |
| `H1` | `XAUUSDm_H1.csv` | `58,819` | `2014-01-14 00:00:00` → `2026-12-18 21:00:00` | `3.79 MB` |
| `H4` | `XAUUSDm_H4.csv` | `16,611` | `2014-01-14 00:00:00` → `2026-12-18 20:00:00` | `1.08 MB` |
| `D1` | `XAUUSDm_D1.csv` | `3,981` | `2014-01-14 00:00:00` → `2026-12-18 00:00:00` | `0.26 MB` |

Also includes `manifest.json` inside the archive.

> **Note on `spread`:** Stored in MT5 integer points (`point = 0.001`), so `spread = 240` means `$0.24` on Gold.

## Quick Load (Python)

```python
import zipfile, pandas as pd

with zipfile.ZipFile("historical_data/XAUUSDm_MT5_M1_to_D1_MAX_2014_2026.zip") as zf:
    with zf.open("XAUUSDm_M1.csv") as f:
        df_m1 = pd.read_csv(f, parse_dates=["time"], index_col="time")
print(df_m1.shape, df_m1.index.min(), "->", df_m1.index.max())
```
