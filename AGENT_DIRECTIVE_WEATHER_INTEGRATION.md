# AGENT DIRECTIVE: Integrasi Weather Strategy ke CrusaderBot
**Versi**: 1.0  
**Tanggal**: 2026-05-30  
**Source System**: Polybot_Weather (bot_v2.py)  
**Target System**: CrusaderBot  
**Prioritas**: HIGH  

---

## KONTEKS & TUJUAN

Dokumen ini adalah **instruksi teknis lengkap** untuk agent yang bertugas mengintegrasikan sistem trading cuaca dari `Polybot_Weather/bot_v2.py` ke dalam arsitektur **CrusaderBot**.

WeatherBet adalah sistem yang menemukan peluang mispricing di **Polymarket weather markets** — market prediksi suhu maksimum harian di 20 kota global. Bot ini menggunakan:
- Forecast dari 3 sumber (ECMWF, HRRR, METAR)
- Expected Value (EV) filtering
- Kelly Criterion position sizing
- Self-calibrating probability model (sigma learning)
- Multi-layer risk management (stop-loss, trailing stop, forecast-based exit)

**Tujuan integrasi**: Menambahkan `WeatherStrategy` sebagai modul strategy baru di CrusaderBot yang berjalan paralel dengan strategy lain yang sudah ada, menggunakan shared balance/state management dari CrusaderBot.

---

## PERINGATAN KEAMANAN (WAJIB DIBACA SEBELUM MULAI)

```
⚠️  SECURITY ISSUE DITEMUKAN DI SOURCE REPO:
    File: Polybot_Weather/config.json
    Key:  "vc_key": "WRMA8UUMVWY2K89KSZQJJLHT8"
    
    API key Visual Crossing terexpose di file konfigurasi yang 
    mungkin masuk ke version control.
    
    ACTION REQUIRED:
    1. JANGAN copy nilai ini ke crusaderbot
    2. Revoke key ini di dashboard Visual Crossing
    3. Generate key baru
    4. Simpan di environment variable: VISUALCROSSING_API_KEY
    5. Tambahkan config.json ke .gitignore jika belum ada
```

---

## BAGIAN 1: PEMAHAMAN SISTEM SOURCE (WAJIB DIBACA)

Sebelum menulis kode, agent WAJIB memahami komponen ini dari `bot_v2.py`:

### 1.1 Lokasi & Koordinat Airport

Bot menggunakan **koordinat airport METAR**, bukan pusat kota. Ini KRITIS karena Polymarket resolve berdasarkan stasiun airport spesifik. Perbedaan bisa 3-8°F pada bucket 1-2°F.

```python
# Data ini HARUS disalin persis ke modul baru
LOCATIONS = {
    "nyc":          {"lat": 40.7772,  "lon":  -73.8726, "name": "New York City", "station": "KLGA", "unit": "F", "region": "us"},
    "chicago":      {"lat": 41.9742,  "lon":  -87.9073, "name": "Chicago",       "station": "KORD", "unit": "F", "region": "us"},
    "miami":        {"lat": 25.7959,  "lon":  -80.2870, "name": "Miami",         "station": "KMIA", "unit": "F", "region": "us"},
    "dallas":       {"lat": 32.8471,  "lon":  -96.8518, "name": "Dallas",        "station": "KDAL", "unit": "F", "region": "us"},
    "seattle":      {"lat": 47.4502,  "lon": -122.3088, "name": "Seattle",       "station": "KSEA", "unit": "F", "region": "us"},
    "atlanta":      {"lat": 33.6407,  "lon":  -84.4277, "name": "Atlanta",       "station": "KATL", "unit": "F", "region": "us"},
    "london":       {"lat": 51.5048,  "lon":    0.0495, "name": "London",        "station": "EGLC", "unit": "C", "region": "eu"},
    "paris":        {"lat": 48.9962,  "lon":    2.5979, "name": "Paris",         "station": "LFPG", "unit": "C", "region": "eu"},
    "munich":       {"lat": 48.3537,  "lon":   11.7750, "name": "Munich",        "station": "EDDM", "unit": "C", "region": "eu"},
    "ankara":       {"lat": 40.1281,  "lon":   32.9951, "name": "Ankara",        "station": "LTAC", "unit": "C", "region": "eu"},
    "seoul":        {"lat": 37.4691,  "lon":  126.4505, "name": "Seoul",         "station": "RKSI", "unit": "C", "region": "asia"},
    "tokyo":        {"lat": 35.7647,  "lon":  140.3864, "name": "Tokyo",         "station": "RJTT", "unit": "C", "region": "asia"},
    "shanghai":     {"lat": 31.1443,  "lon":  121.8083, "name": "Shanghai",      "station": "ZSPD", "unit": "C", "region": "asia"},
    "singapore":    {"lat":  1.3502,  "lon":  103.9940, "name": "Singapore",     "station": "WSSS", "unit": "C", "region": "asia"},
    "lucknow":      {"lat": 26.7606,  "lon":   80.8893, "name": "Lucknow",       "station": "VILK", "unit": "C", "region": "asia"},
    "tel-aviv":     {"lat": 32.0114,  "lon":   34.8867, "name": "Tel Aviv",      "station": "LLBG", "unit": "C", "region": "asia"},
    "toronto":      {"lat": 43.6772,  "lon":  -79.6306, "name": "Toronto",       "station": "CYYZ", "unit": "C", "region": "ca"},
    "sao-paulo":    {"lat": -23.4356, "lon":  -46.4731, "name": "Sao Paulo",     "station": "SBGR", "unit": "C", "region": "sa"},
    "buenos-aires": {"lat": -34.8222, "lon":  -58.5358, "name": "Buenos Aires",  "station": "SAEZ", "unit": "C", "region": "sa"},
    "wellington":   {"lat": -41.3272, "lon":  174.8052, "name": "Wellington",    "station": "NZWN", "unit": "C", "region": "oc"},
}

TIMEZONES = {
    "nyc": "America/New_York", "chicago": "America/Chicago",
    "miami": "America/New_York", "dallas": "America/Chicago",
    "seattle": "America/Los_Angeles", "atlanta": "America/New_York",
    "london": "Europe/London", "paris": "Europe/Paris",
    "munich": "Europe/Berlin", "ankara": "Europe/Istanbul",
    "seoul": "Asia/Seoul", "tokyo": "Asia/Tokyo",
    "shanghai": "Asia/Shanghai", "singapore": "Asia/Singapore",
    "lucknow": "Asia/Kolkata", "tel-aviv": "Asia/Jerusalem",
    "toronto": "America/Toronto", "sao-paulo": "America/Sao_Paulo",
    "buenos-aires": "America/Argentina/Buenos_Aires", "wellington": "Pacific/Auckland",
}
```

### 1.2 Matematika Inti (Wajib Dipahami)

```python
import math

# Standard normal CDF — digunakan untuk edge bucket probability
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

# Probability bahwa forecast masuk ke bucket tertentu
# - Bucket biasa (range 1-2°F): deterministik (0 atau 1)
# - Edge bucket ("or below"/"or higher"): distribusi normal
def bucket_prob(forecast, t_low, t_high, sigma=2.0):
    if t_low == -999:      # "or below" bucket
        return norm_cdf((t_high - float(forecast)) / sigma)
    if t_high == 999:      # "or higher" bucket
        return 1.0 - norm_cdf((t_low - float(forecast)) / sigma)
    return 1.0 if (t_low <= float(forecast) <= t_high) else 0.0

# Expected Value: seberapa menguntungkan trade ini per $1
def calc_ev(p, price):
    if price <= 0 or price >= 1:
        return 0.0
    return round(p * (1.0 / price - 1.0) - (1.0 - p), 4)

# Kelly Criterion dengan fractional cap
def calc_kelly(p, price, kelly_fraction=0.25):
    if price <= 0 or price >= 1:
        return 0.0
    b = 1.0 / price - 1.0          # odds
    f = (p * b - (1.0 - p)) / b    # full Kelly
    return round(min(max(0.0, f) * kelly_fraction, 1.0), 4)

# Bet size dari Kelly fraction
def bet_size(kelly, balance, max_bet=20.0):
    raw = kelly * balance
    return round(min(raw, max_bet), 2)
```

### 1.3 Alur Forecast (Multi-Source)

```
Sumber data cuaca yang digunakan:

1. ECMWF (via Open-Meteo API)
   URL: https://api.open-meteo.com/v1/forecast
   Params: models=ecmwf_ifs025&bias_correction=true&daily=temperature_2m_max
   Coverage: Global, 7 hari ke depan
   Auth: Tidak diperlukan (gratis)

2. HRRR/GFS Seamless (via Open-Meteo API)
   URL: https://api.open-meteo.com/v1/forecast
   Params: models=gfs_seamless&daily=temperature_2m_max
   Coverage: US only, 0-3 hari ke depan
   Auth: Tidak diperlukan (gratis)
   Catatan: Lebih akurat untuk D+0 dan D+1 di US

3. METAR (Aviation Weather API)
   URL: https://aviationweather.gov/api/data/metar?ids={STATION}&format=json
   Coverage: Real-time observation, D+0 saja
   Auth: Tidak diperlukan (gratis)

4. Visual Crossing (Historical — untuk resolusi market)
   URL: https://weather.visualcrossing.com/.../timeline/{station}/{date}/{date}
   Params: unitGroup=us|metric&include=days&elements=tempmax
   Auth: API Key (set di env var VISUALCROSSING_API_KEY)

Pemilihan "best" forecast per city-date:
- US cities (region=="us") + horizon D+0/D+1 → gunakan HRRR
- Semua city lain + D+2 ke atas → gunakan ECMWF
```

### 1.4 Polymarket API Integration

```
Polymarket Gamma API (tidak perlu auth):

1. Fetch event by slug:
   GET https://gamma-api.polymarket.com/events?slug=highest-temperature-in-{city}-on-{month}-{day}-{year}
   
   Contoh slug: "highest-temperature-in-nyc-on-june-15-2026"
   
   Response: list of events, ambil data[0]
   Field penting:
   - event["markets"]: list of outcome buckets
   - event["endDate"]: tanggal resolusi (UTC ISO8601)

2. Fetch market detail:
   GET https://gamma-api.polymarket.com/markets/{market_id}
   
   Field penting:
   - "outcomePrices": JSON string array [yes_price, no_price]
   - "bestBid": harga bid terbaik saat ini
   - "bestAsk": harga ask terbaik saat ini
   - "volume": total volume market
   - "closed": boolean status market

3. Parse temperature range dari market question:
   Format yang ada:
   - "between 72-74°F"  → (72.0, 74.0)
   - "80°F or higher"   → (80.0, 999.0)
   - "32°F or below"    → (-999.0, 32.0)
   
   Regex patterns:
   - Edge high: r'(-?\d+(?:\.\d+)?)[°]?[FC] or higher'
   - Edge low:  r'(-?\d+(?:\.\d+)?)[°]?[FC] or below'
   - Range:     r'between (-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)[°]?[FC]'

4. Cek market resolved:
   - Ambil outcomePrices dari market/{id}
   - YES price >= 0.95 → WIN
   - YES price <= 0.05 → LOSS
   - Selain itu → masih open / undetermined
```

### 1.5 Filter Entry & Exit Rules

```
ENTRY FILTERS (semua harus pass untuk buka posisi):
┌─────────────────────┬────────────┬─────────────────────────────────────┐
│ Filter              │ Nilai      │ Penjelasan                          │
├─────────────────────┼────────────┼─────────────────────────────────────┤
│ MIN_EV              │ >= 0.10    │ Expected value minimum              │
│ MIN_VOLUME          │ >= 500     │ Minimum market liquidity            │
│ MAX_SLIPPAGE        │ <= 0.03    │ Max bid-ask spread yang diterima    │
│ MAX_PRICE           │ <= 0.45    │ Tidak beli market yang terlalu mahal│
│ MIN_HOURS           │ >= 2.0     │ Minimum jam sebelum resolusi        │
│ MAX_HOURS           │ <= 72.0    │ Maksimum jam sebelum resolusi       │
│ MIN_SIZE            │ >= $0.50   │ Minimum bet size layak              │
│ KELLY               │ > 0        │ Harus menguntungkan secara kelly    │
└─────────────────────┴────────────┴─────────────────────────────────────┘

EXIT MECHANISMS (dieksekusi secara independen):
1. STOP-LOSS:        current_price <= entry_price * 0.80
2. TRAILING STOP:    Aktif saat price >= entry * 1.20
                     Setelah aktif: close jika price <= entry
3. TAKE-PROFIT:      
   - <24h to expiry: HOLD (tidak TP, biarkan expire)
   - 24-48h:         TP jika price >= 0.85
   - 48h+:           TP jika price >= 0.75
4. FORECAST CHANGE:  Close jika forecast bergeser 2°F dari bucket asli
                     (untuk °C: buffer 1.0 derajat)
5. AUTO-RESOLUTION:  Market closed di Polymarket → record WIN/LOSS
```

### 1.6 Self-Calibration System

```
Sistem belajar dari resolved markets untuk update sigma (standar deviasi forecast error):

1. Kumpulkan resolved markets yang punya actual_temp
2. Per kombinasi city + source (ecmwf/hrrr/metar):
   - Hitung forecast error = |predicted_temp - actual_temp|
   - MAE = mean(forecast_errors)
3. Simpan sigma baru = MAE
4. Butuh minimal CALIBRATION_MIN (30) markets per kombinasi

Default sigma:
- Fahrenheit cities: sigma = 2.0°F
- Celsius cities:    sigma = 1.2°C

Storage: data/calibration.json
Format:
{
  "nyc_ecmwf": {"sigma": 2.15, "n": 45, "updated_at": "2026-05-30T..."},
  "chicago_hrrr": {"sigma": 1.89, "n": 52, "updated_at": "2026-05-30T..."}
}
```

---

## BAGIAN 2: STRUKTUR FILE YANG HARUS DIBUAT

Agent harus membuat file-file berikut di dalam struktur direktori CrusaderBot:

```
crusaderbot/
├── strategies/
│   └── weather/
│       ├── __init__.py              # Export WeatherStrategy class
│       ├── strategy.py             # WeatherStrategy — main class (CORE)
│       ├── forecast.py             # Semua fungsi fetch forecast
│       ├── market.py               # Polymarket API integration
│       ├── math_utils.py           # EV, Kelly, norm_cdf, bucket_prob
│       ├── calibration.py          # Self-calibration system
│       ├── locations.py            # LOCATIONS & TIMEZONES data
│       └── storage.py              # File I/O untuk market records
├── data/
│   └── weather/
│       ├── state.json              # Weather-specific balance/trades state
│       ├── calibration.json        # Sigma per city/source
│       └── markets/                # Satu JSON per city-date
│           └── .gitkeep
└── config/
    └── weather_config.json         # Konfigurasi weather strategy
```

---

## BAGIAN 3: IMPLEMENTASI DETAIL PER FILE

### 3.1 `locations.py` — Data Kota & Timezone

**Instruksi**: Buat file ini dengan menyalin data LOCATIONS dan TIMEZONES dari bot_v2.py baris 54-88 persis. Tambahkan MONTHS list.

```python
# crusaderbot/strategies/weather/locations.py

LOCATIONS = {
    # ... salin persis dari bot_v2.py baris 54-75
}

TIMEZONES = {
    # ... salin persis dari bot_v2.py baris 77-88
}

MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december"
]
```

### 3.2 `math_utils.py` — Fungsi Matematika

**Instruksi**: Implementasikan 6 fungsi ini persis seperti di bot_v2.py baris 97-121. Semua fungsi harus pure (tidak ada side effects).

```python
# crusaderbot/strategies/weather/math_utils.py
import math

def norm_cdf(x: float) -> float:
    """Standard normal CDF menggunakan math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def in_bucket(forecast: float, t_low: float, t_high: float) -> bool:
    """Cek apakah forecast masuk ke dalam bucket temperature."""
    if t_low == t_high:
        return round(float(forecast)) == round(t_low)
    return t_low <= float(forecast) <= t_high

def bucket_prob(forecast: float, t_low: float, t_high: float, sigma: float = 2.0) -> float:
    """
    Kalkulasi probabilitas bahwa temp sebenarnya masuk ke bucket.
    - Bucket reguler (range kecil): deterministik 0/1
    - Edge bucket (or below / or higher): gunakan normal distribution tail
    """
    s = sigma or 2.0
    if t_low == -999:
        return norm_cdf((t_high - float(forecast)) / s)
    if t_high == 999:
        return 1.0 - norm_cdf((t_low - float(forecast)) / s)
    return 1.0 if in_bucket(forecast, t_low, t_high) else 0.0

def calc_ev(p: float, price: float) -> float:
    """
    Expected Value = p * (1/price - 1) - (1 - p)
    Positif EV = trade menguntungkan secara matematis.
    """
    if price <= 0 or price >= 1:
        return 0.0
    return round(p * (1.0 / price - 1.0) - (1.0 - p), 4)

def calc_kelly(p: float, price: float, kelly_fraction: float = 0.25) -> float:
    """
    Fractional Kelly Criterion.
    f* = (p*b - (1-p)) / b
    Applied dengan kelly_fraction (default 25%) untuk reduce variance.
    """
    if price <= 0 or price >= 1:
        return 0.0
    b = 1.0 / price - 1.0
    f = (p * b - (1.0 - p)) / b
    return round(min(max(0.0, f) * kelly_fraction, 1.0), 4)

def bet_size(kelly: float, balance: float, max_bet: float = 20.0) -> float:
    """Konversi Kelly fraction ke dollar amount, di-cap MAX_BET."""
    raw = kelly * balance
    return round(min(raw, max_bet), 2)
```

### 3.3 `forecast.py` — Fetch Forecast dari Semua Sumber

**Instruksi**: Implementasikan 4 fungsi fetch berikut. Semua harus punya retry logic 3x dengan sleep 3 detik antar attempt. Gunakan timeout (5, 10) untuk forecast requests dan (5, 8) untuk data weather.

```python
# crusaderbot/strategies/weather/forecast.py
import os
import time
import requests
from datetime import datetime, timezone, timedelta
from .locations import LOCATIONS, TIMEZONES

def get_ecmwf(city_slug: str, dates: list[str]) -> dict[str, float]:
    """
    Fetch forecast ECMWF via Open-Meteo API dengan bias correction.
    Global coverage, 7 hari ke depan.
    Returns: {date_str: temp_max}
    """
    loc = LOCATIONS[city_slug]
    unit = loc["unit"]
    temp_unit = "fahrenheit" if unit == "F" else "celsius"
    result = {}
    
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={loc['lat']}&longitude={loc['lon']}"
        f"&daily=temperature_2m_max&temperature_unit={temp_unit}"
        f"&forecast_days=7&timezone={TIMEZONES.get(city_slug, 'UTC')}"
        f"&models=ecmwf_ifs025&bias_correction=true"
    )
    
    for attempt in range(3):
        try:
            data = requests.get(url, timeout=(5, 10)).json()
            if "error" not in data:
                for date, temp in zip(
                    data["daily"]["time"],
                    data["daily"]["temperature_2m_max"]
                ):
                    if date in dates and temp is not None:
                        result[date] = round(temp, 1) if unit == "C" else round(temp)
            break
        except Exception as e:
            if attempt < 2:
                time.sleep(3)
            else:
                print(f"  [ECMWF] {city_slug}: {e}")
    
    return result


def get_hrrr(city_slug: str, dates: list[str]) -> dict[str, float]:
    """
    Fetch forecast HRRR/GFS Seamless via Open-Meteo.
    US cities ONLY, up to 48h (3 hari) horizon.
    Returns: {date_str: temp_max} or {} jika bukan US city
    """
    loc = LOCATIONS[city_slug]
    if loc["region"] != "us":
        return {}
    
    result = {}
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={loc['lat']}&longitude={loc['lon']}"
        f"&daily=temperature_2m_max&temperature_unit=fahrenheit"
        f"&forecast_days=3&timezone={TIMEZONES.get(city_slug, 'UTC')}"
        f"&models=gfs_seamless"
    )
    
    for attempt in range(3):
        try:
            data = requests.get(url, timeout=(5, 10)).json()
            if "error" not in data:
                for date, temp in zip(
                    data["daily"]["time"],
                    data["daily"]["temperature_2m_max"]
                ):
                    if date in dates and temp is not None:
                        result[date] = round(temp)
            break
        except Exception as e:
            if attempt < 2:
                time.sleep(3)
            else:
                print(f"  [HRRR] {city_slug}: {e}")
    
    return result


def get_metar(city_slug: str) -> float | None:
    """
    Fetch real-time observation dari METAR airport station.
    D+0 ONLY. Returns current temperature dalam unit city (F atau C).
    """
    loc = LOCATIONS[city_slug]
    station = loc["station"]
    unit = loc["unit"]
    
    try:
        url = f"https://aviationweather.gov/api/data/metar?ids={station}&format=json"
        data = requests.get(url, timeout=(5, 8)).json()
        if data and isinstance(data, list):
            temp_c = data[0].get("temp")
            if temp_c is not None:
                if unit == "F":
                    return round(float(temp_c) * 9 / 5 + 32)
                return round(float(temp_c), 1)
    except Exception as e:
        print(f"  [METAR] {city_slug}: {e}")
    
    return None


def get_actual_temp(city_slug: str, date_str: str) -> float | None:
    """
    Fetch actual historical temperature via Visual Crossing API.
    Digunakan untuk market resolution dan calibration.
    API key dari env var VISUALCROSSING_API_KEY.
    """
    vc_key = os.environ.get("VISUALCROSSING_API_KEY", "")
    if not vc_key:
        print("  [VC] VISUALCROSSING_API_KEY not set")
        return None
    
    loc = LOCATIONS[city_slug]
    station = loc["station"]
    unit = loc["unit"]
    vc_unit = "us" if unit == "F" else "metric"
    
    url = (
        f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"
        f"/{station}/{date_str}/{date_str}"
        f"?unitGroup={vc_unit}&key={vc_key}&include=days&elements=tempmax"
    )
    
    try:
        data = requests.get(url, timeout=(5, 8)).json()
        days = data.get("days", [])
        if days and days[0].get("tempmax") is not None:
            return round(float(days[0]["tempmax"]), 1)
    except Exception as e:
        print(f"  [VC] {city_slug} {date_str}: {e}")
    
    return None


def take_forecast_snapshot(city_slug: str, dates: list[str]) -> dict[str, dict]:
    """
    Ambil snapshot forecast dari semua sumber untuk semua dates.
    Returns: {date_str: {"ts", "ecmwf", "hrrr", "metar", "best", "best_source"}}
    
    Logika pemilihan "best":
    - US city + HRRR available → best = HRRR
    - Semua lain → best = ECMWF
    """
    now_str = datetime.now(timezone.utc).isoformat()
    ecmwf = get_ecmwf(city_slug, dates)
    hrrr = get_hrrr(city_slug, dates)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    d2_limit = (datetime.now(timezone.utc) + timedelta(days=2)).strftime("%Y-%m-%d")
    
    snapshots = {}
    for date in dates:
        snap = {
            "ts": now_str,
            "ecmwf": ecmwf.get(date),
            "hrrr": hrrr.get(date) if date <= d2_limit else None,
            "metar": get_metar(city_slug) if date == today else None,
        }
        loc = LOCATIONS[city_slug]
        if loc["region"] == "us" and snap["hrrr"] is not None:
            snap["best"] = snap["hrrr"]
            snap["best_source"] = "hrrr"
        elif snap["ecmwf"] is not None:
            snap["best"] = snap["ecmwf"]
            snap["best_source"] = "ecmwf"
        else:
            snap["best"] = None
            snap["best_source"] = None
        snapshots[date] = snap
    
    return snapshots
```

### 3.4 `market.py` — Polymarket API Integration

**Instruksi**: Implementasikan semua fungsi interaksi dengan Polymarket Gamma API. Perhatikan parsing regex yang harus akurat.

```python
# crusaderbot/strategies/weather/market.py
import re
import json
import time
import requests
from datetime import datetime, timezone
from .locations import MONTHS


def get_polymarket_event(city_slug: str, month: str, day: int, year: int) -> dict | None:
    """
    Fetch Polymarket event by slug pattern.
    Slug format: "highest-temperature-in-{city}-on-{month}-{day}-{year}"
    """
    slug = f"highest-temperature-in-{city_slug}-on-{month}-{day}-{year}"
    try:
        r = requests.get(
            f"https://gamma-api.polymarket.com/events?slug={slug}",
            timeout=(5, 8)
        )
        data = r.json()
        if data and isinstance(data, list) and len(data) > 0:
            return data[0]
    except Exception:
        pass
    return None


def get_market_price(market_id: str) -> float | None:
    """Fetch current YES price dari market."""
    try:
        r = requests.get(
            f"https://gamma-api.polymarket.com/markets/{market_id}",
            timeout=(3, 5)
        )
        prices = json.loads(r.json().get("outcomePrices", "[0.5,0.5]"))
        return float(prices[0])
    except Exception:
        return None


def get_market_detail(market_id: str) -> dict | None:
    """Fetch full market detail termasuk bestBid dan bestAsk."""
    try:
        r = requests.get(
            f"https://gamma-api.polymarket.com/markets/{market_id}",
            timeout=(3, 5)
        )
        return r.json()
    except Exception:
        return None


def check_market_resolved(market_id: str) -> bool | None:
    """
    Cek apakah market sudah closed dan siapa yang menang.
    Returns:
    - None  → market masih open atau belum bisa ditentukan
    - True  → YES menang (WIN)
    - False → NO menang (LOSS)
    """
    try:
        r = requests.get(
            f"https://gamma-api.polymarket.com/markets/{market_id}",
            timeout=(5, 8)
        )
        data = r.json()
        if not data.get("closed", False):
            return None
        prices = json.loads(data.get("outcomePrices", "[0.5,0.5]"))
        yes_price = float(prices[0])
        if yes_price >= 0.95:
            return True
        elif yes_price <= 0.05:
            return False
        return None
    except Exception as e:
        print(f"  [RESOLVE] {market_id}: {e}")
    return None


def parse_temp_range(question: str) -> tuple[float, float] | None:
    """
    Parse temperature range dari market question string.
    
    Formats yang di-handle:
    - "between 72-74°F"   → (72.0, 74.0)
    - "80°F or higher"    → (80.0, 999.0)
    - "32°F or below"     → (-999.0, 32.0)
    - "be 73°F on"        → (73.0, 73.0)   ← exact match
    
    Returns None jika format tidak dikenali.
    """
    if not question:
        return None
    
    num = r'(-?\d+(?:\.\d+)?)'
    
    if re.search(r'or below', question, re.IGNORECASE):
        m = re.search(num + r'[°]?[FC] or below', question, re.IGNORECASE)
        if m:
            return (-999.0, float(m.group(1)))
    
    if re.search(r'or higher', question, re.IGNORECASE):
        m = re.search(num + r'[°]?[FC] or higher', question, re.IGNORECASE)
        if m:
            return (float(m.group(1)), 999.0)
    
    m = re.search(r'between ' + num + r'-' + num + r'[°]?[FC]', question, re.IGNORECASE)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    
    m = re.search(r'be ' + num + r'[°]?[FC] on', question, re.IGNORECASE)
    if m:
        v = float(m.group(1))
        return (v, v)
    
    return None


def hours_to_resolution(end_date_str: str) -> float:
    """Hitung jam yang tersisa hingga market resolve."""
    try:
        end = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
        return max(0.0, (end - datetime.now(timezone.utc)).total_seconds() / 3600)
    except Exception:
        return 999.0


def parse_event_outcomes(event: dict) -> list[dict]:
    """
    Parse semua outcome buckets dari Polymarket event object.
    Returns list of dicts dengan: question, market_id, range, bid, ask, spread, volume
    """
    outcomes = []
    for market in event.get("markets", []):
        question = market.get("question", "")
        mid = str(market.get("id", ""))
        volume = float(market.get("volume", 0))
        rng = parse_temp_range(question)
        if not rng:
            continue
        try:
            prices = json.loads(market.get("outcomePrices", "[0.5,0.5]"))
            bid = float(prices[0])
            ask = float(prices[1]) if len(prices) > 1 else bid
        except Exception:
            continue
        outcomes.append({
            "question": question,
            "market_id": mid,
            "range": rng,
            "bid": round(bid, 4),
            "ask": round(ask, 4),
            "price": round(bid, 4),
            "spread": round(ask - bid, 4),
            "volume": round(volume, 0),
        })
    outcomes.sort(key=lambda x: x["range"][0])
    return outcomes
```

### 3.5 `storage.py` — Market Data Persistence

**Instruksi**: Implementasikan sistem penyimpanan file-based JSON. Setiap market disimpan sebagai file terpisah `{city}_{date}.json`.

```python
# crusaderbot/strategies/weather/storage.py
import json
from datetime import datetime, timezone
from pathlib import Path
from .locations import LOCATIONS

# Path relatif ke direktori CrusaderBot — sesuaikan dengan struktur project
WEATHER_DATA_DIR = Path("data/weather")
WEATHER_DATA_DIR.mkdir(parents=True, exist_ok=True)
MARKETS_DIR = WEATHER_DATA_DIR / "markets"
MARKETS_DIR.mkdir(exist_ok=True)
STATE_FILE = WEATHER_DATA_DIR / "state.json"
CALIBRATION_FILE = WEATHER_DATA_DIR / "calibration.json"


def market_path(city_slug: str, date_str: str) -> Path:
    return MARKETS_DIR / f"{city_slug}_{date_str}.json"


def load_market(city_slug: str, date_str: str) -> dict | None:
    p = market_path(city_slug, date_str)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def save_market(market: dict) -> None:
    p = market_path(market["city"], market["date"])
    p.write_text(json.dumps(market, indent=2, ensure_ascii=False), encoding="utf-8")


def load_all_markets() -> list[dict]:
    markets = []
    for f in MARKETS_DIR.glob("*.json"):
        try:
            markets.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    return markets


def new_market(city_slug: str, date_str: str, event: dict, hours: float) -> dict:
    """Buat market record baru."""
    loc = LOCATIONS[city_slug]
    return {
        "city":               city_slug,
        "city_name":          loc["name"],
        "date":               date_str,
        "unit":               loc["unit"],
        "station":            loc["station"],
        "event_end_date":     event.get("endDate", ""),
        "hours_at_discovery": round(hours, 1),
        "status":             "open",
        "position":           None,
        "actual_temp":        None,
        "resolved_outcome":   None,
        "pnl":                None,
        "forecast_snapshots": [],
        "market_snapshots":   [],
        "all_outcomes":       [],
        "created_at":         datetime.now(timezone.utc).isoformat(),
    }


def load_weather_state(starting_balance: float = 10000.0) -> dict:
    """Load balance dan trade stats untuk weather strategy."""
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {
        "balance":          starting_balance,
        "starting_balance": starting_balance,
        "total_trades":     0,
        "wins":             0,
        "losses":           0,
        "peak_balance":     starting_balance,
    }


def save_weather_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def load_calibration() -> dict:
    if CALIBRATION_FILE.exists():
        return json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    return {}


def save_calibration(cal: dict) -> None:
    CALIBRATION_FILE.write_text(json.dumps(cal, indent=2), encoding="utf-8")
```

### 3.6 `calibration.py` — Self-Learning Sigma System

**Instruksi**: Implementasikan sistem kalibrasi yang membaca dari resolved markets dan update sigma secara otomatis.

```python
# crusaderbot/strategies/weather/calibration.py
from datetime import datetime, timezone
from .locations import LOCATIONS
from .storage import load_calibration, save_calibration

SIGMA_F = 2.0   # Default sigma untuk Fahrenheit cities
SIGMA_C = 1.2   # Default sigma untuk Celsius cities


def get_sigma(city_slug: str, source: str = "ecmwf", calibration: dict = None) -> float:
    """
    Ambil sigma (forecast error std dev) untuk city + source combination.
    Gunakan calibrated value jika tersedia, fallback ke default.
    """
    cal = calibration or load_calibration()
    key = f"{city_slug}_{source}"
    if key in cal:
        return cal[key]["sigma"]
    return SIGMA_F if LOCATIONS[city_slug]["unit"] == "F" else SIGMA_C


def run_calibration(markets: list[dict], calibration_min: int = 30) -> dict:
    """
    Recalculate sigma dari resolved markets.
    Hanya update jika ada minimal calibration_min data points per city/source.
    
    Args:
        markets: list of all market records
        calibration_min: minimum resolved markets needed per combination
    
    Returns: updated calibration dict
    """
    resolved = [
        m for m in markets
        if m.get("status") == "resolved" and m.get("actual_temp") is not None
    ]
    
    cal = load_calibration()
    updated = []
    
    for source in ["ecmwf", "hrrr", "metar"]:
        city_set = set(m["city"] for m in resolved)
        for city in city_set:
            group = [m for m in resolved if m["city"] == city]
            errors = []
            
            for m in group:
                snap = next(
                    (s for s in reversed(m.get("forecast_snapshots", []))
                     if s.get("best_source") == source and s.get("best") is not None),
                    None
                )
                if snap:
                    errors.append(abs(snap["best"] - m["actual_temp"]))
            
            if len(errors) < calibration_min:
                continue
            
            mae = sum(errors) / len(errors)
            key = f"{city}_{source}"
            old = cal.get(key, {}).get(
                "sigma",
                SIGMA_F if LOCATIONS[city]["unit"] == "F" else SIGMA_C
            )
            new = round(mae, 3)
            cal[key] = {
                "sigma": new,
                "n": len(errors),
                "updated_at": datetime.now(timezone.utc).isoformat()
            }
            if abs(new - old) > 0.05:
                updated.append(f"{LOCATIONS[city]['name']} {source}: {old:.2f}->{new:.2f}")
    
    save_calibration(cal)
    if updated:
        print(f"  [CAL] Updated: {', '.join(updated)}")
    
    return cal
```

### 3.7 `strategy.py` — WeatherStrategy Main Class (CORE)

**Instruksi**: Ini adalah file utama. Implementasikan `WeatherStrategy` class yang mengintegrasikan semua komponen. Class ini harus bisa di-instantiate dan dipanggil secara independen dari strategy lain di CrusaderBot.

**PENTING**: Sesuaikan method `__init__` dengan cara CrusaderBot melakukan dependency injection (shared state, logger, config manager, dll). Baca kode CrusaderBot terlebih dahulu sebelum implementasi.

```python
# crusaderbot/strategies/weather/strategy.py
import time
import json
import requests
from datetime import datetime, timezone, timedelta
from pathlib import Path

from .locations import LOCATIONS, TIMEZONES, MONTHS
from .math_utils import bucket_prob, calc_ev, calc_kelly, bet_size, in_bucket
from .forecast import take_forecast_snapshot
from .market import (
    get_polymarket_event, get_market_detail, check_market_resolved,
    hours_to_resolution, parse_event_outcomes
)
from .storage import (
    load_market, save_market, load_all_markets, new_market,
    load_weather_state, save_weather_state, MARKETS_DIR
)
from .calibration import get_sigma, run_calibration
from .forecast import get_actual_temp


class WeatherStrategy:
    """
    Polymarket Weather Trading Strategy.
    
    Menemukan peluang mispricing di temperature outcome markets dengan
    membandingkan forecast cuaca multi-source vs harga pasar Polymarket.
    
    Cara integrasi ke CrusaderBot:
    - Instantiate satu kali saat bot startup
    - Panggil scan_cycle() setiap SCAN_INTERVAL (1 jam)
    - Panggil monitor_cycle() setiap MONITOR_INTERVAL (10 menit)
    """

    # ─── Konfigurasi default — override via config file atau constructor ───
    DEFAULT_CONFIG = {
        "balance":          10000.0,
        "max_bet":          20.0,
        "min_ev":           0.10,
        "max_price":        0.45,
        "min_volume":       500,
        "min_hours":        2.0,
        "max_hours":        72.0,
        "kelly_fraction":   0.25,
        "max_slippage":     0.03,
        "scan_interval":    3600,
        "monitor_interval": 600,
        "calibration_min":  30,
        "forecast_days":    4,
        "stop_loss_pct":    0.20,
        "trailing_trigger": 0.20,
        "tp_24h":           0.85,
        "tp_48h":           0.75,
        "forecast_buffer_f": 2.0,
        "forecast_buffer_c": 1.0,
    }

    def __init__(self, config: dict = None, logger=None):
        """
        Args:
            config: Override config values (merge dengan DEFAULT_CONFIG)
            logger: Logger instance dari CrusaderBot (opsional)
                    Jika None, gunakan print() sebagai fallback
        """
        cfg = {**self.DEFAULT_CONFIG, **(config or {})}

        self.balance          = cfg["balance"]
        self.max_bet          = cfg["max_bet"]
        self.min_ev           = cfg["min_ev"]
        self.max_price        = cfg["max_price"]
        self.min_volume       = cfg["min_volume"]
        self.min_hours        = cfg["min_hours"]
        self.max_hours        = cfg["max_hours"]
        self.kelly_fraction   = cfg["kelly_fraction"]
        self.max_slippage     = cfg["max_slippage"]
        self.scan_interval    = cfg["scan_interval"]
        self.monitor_interval = cfg["monitor_interval"]
        self.calibration_min  = cfg["calibration_min"]
        self.forecast_days    = cfg["forecast_days"]
        self.stop_loss_pct    = cfg["stop_loss_pct"]
        self.trailing_trigger = cfg["trailing_trigger"]
        self.tp_24h           = cfg["tp_24h"]
        self.tp_48h           = cfg["tp_48h"]
        self.fc_buffer_f      = cfg["forecast_buffer_f"]
        self.fc_buffer_c      = cfg["forecast_buffer_c"]

        self.log = logger.info if logger else print
        self._calibration: dict = {}

        # Load state
        state = load_weather_state(self.balance)
        self.balance = state["balance"]
        self._state = state

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────────────────────────────────────────────────

    def scan_cycle(self) -> tuple[int, int, int]:
        """
        Full scan: fetch forecasts, update markets, open/close positions.
        Dipanggil setiap SCAN_INTERVAL (1 jam).
        
        Returns: (new_positions, closed_positions, resolved_positions)
        """
        now     = datetime.now(timezone.utc)
        new_pos = 0
        closed  = 0
        resolved = 0

        for city_slug, loc in LOCATIONS.items():
            unit_sym = "F" if loc["unit"] == "F" else "C"
            self.log(f"  -> {loc['name']}... ", end="", flush=True)

            try:
                dates = [
                    (now + timedelta(days=i)).strftime("%Y-%m-%d")
                    for i in range(self.forecast_days)
                ]
                snapshots = take_forecast_snapshot(city_slug, dates)
                time.sleep(0.3)
            except Exception as e:
                self.log(f"skipped ({e})")
                continue

            for i, date in enumerate(dates):
                dt    = datetime.strptime(date, "%Y-%m-%d")
                event = get_polymarket_event(
                    city_slug, MONTHS[dt.month - 1], dt.day, dt.year
                )
                if not event:
                    continue

                end_date = event.get("endDate", "")
                hours    = hours_to_resolution(end_date) if end_date else 0
                horizon  = f"D+{i}"

                mkt = load_market(city_slug, date)
                if mkt is None:
                    if hours < self.min_hours or hours > self.max_hours:
                        continue
                    mkt = new_market(city_slug, date, event, hours)

                if mkt["status"] == "resolved":
                    continue

                # Update outcomes dan snapshots
                outcomes = parse_event_outcomes(event)
                mkt["all_outcomes"] = outcomes

                snap = snapshots.get(date, {})
                mkt["forecast_snapshots"].append({
                    "ts": snap.get("ts"),
                    "horizon": horizon,
                    "hours_left": round(hours, 1),
                    "ecmwf": snap.get("ecmwf"),
                    "hrrr": snap.get("hrrr"),
                    "metar": snap.get("metar"),
                    "best": snap.get("best"),
                    "best_source": snap.get("best_source"),
                })

                top = max(outcomes, key=lambda x: x["price"]) if outcomes else None
                mkt["market_snapshots"].append({
                    "ts": snap.get("ts"),
                    "top_bucket": f"{top['range'][0]}-{top['range'][1]}{unit_sym}" if top else None,
                    "top_price": top["price"] if top else None,
                })

                forecast_temp = snap.get("best")
                best_source   = snap.get("best_source")

                # --- EXIT: Stop-loss dan trailing stop ---
                n_closed = self._check_stops(mkt, outcomes, snap, loc)
                closed += n_closed

                # --- EXIT: Forecast change ---
                if n_closed == 0:
                    n_fc = self._check_forecast_change(mkt, forecast_temp, outcomes, snap, loc)
                    closed += n_fc

                # --- ENTRY: Buka posisi baru ---
                if not mkt.get("position") and forecast_temp is not None and hours >= self.min_hours:
                    n_new = self._try_open_position(
                        mkt, outcomes, snap, forecast_temp, best_source,
                        city_slug, loc, horizon, date, unit_sym
                    )
                    new_pos += n_new

                # Market closed by time
                if hours < 0.5 and mkt["status"] == "open":
                    mkt["status"] = "closed"

                save_market(mkt)
                time.sleep(0.1)

            self.log("ok")

        # --- AUTO-RESOLUTION ---
        resolved = self._auto_resolve()

        # Save state
        self._state["balance"] = round(self.balance, 2)
        self._state["peak_balance"] = max(
            self._state.get("peak_balance", self.balance), self.balance
        )
        save_weather_state(self._state)

        # Run calibration jika cukup data
        all_mkts = load_all_markets()
        resolved_count = len([m for m in all_mkts if m["status"] == "resolved"])
        if resolved_count >= self.calibration_min:
            self._calibration = run_calibration(all_mkts, self.calibration_min)

        return new_pos, closed, resolved

    def monitor_cycle(self) -> int:
        """
        Quick monitor: hanya cek open positions untuk TP.
        Dipanggil setiap MONITOR_INTERVAL (10 menit).
        
        Returns: jumlah posisi yang ditutup
        """
        closed = 0
        all_mkts = load_all_markets()
        open_mkts = [
            m for m in all_mkts
            if m.get("position") and m["position"].get("status") == "open"
        ]

        for mkt in open_mkts:
            pos = mkt["position"]
            market_id = pos.get("market_id")
            if not market_id:
                continue

            end_date = mkt.get("event_end_date", "")
            hours = hours_to_resolution(end_date)

            # Tentukan TP threshold berdasarkan waktu tersisa
            if hours < 24:
                tp_threshold = None  # Hold to expiry
            elif hours < 48:
                tp_threshold = self.tp_24h
            else:
                tp_threshold = self.tp_48h

            # Fetch real bestBid
            mdata = get_market_detail(market_id)
            if not mdata:
                continue

            current_bid = float(mdata.get("bestBid", pos["entry_price"]))
            entry = pos["entry_price"]

            # Update trailing stop
            stop = pos.get("stop_price", entry * (1 - self.stop_loss_pct))
            if current_bid >= entry * (1 + self.trailing_trigger) and stop < entry:
                pos["stop_price"] = entry
                pos["trailing_activated"] = True

            # Check TP
            take_profit = tp_threshold and current_bid >= tp_threshold
            # Check SL
            stop_hit = current_bid <= pos.get("stop_price", entry * (1 - self.stop_loss_pct))

            if take_profit or stop_hit:
                pnl = round((current_bid - entry) * pos["shares"], 2)
                self.balance += pos["cost"] + pnl
                pos["exit_price"]   = current_bid
                pos["pnl"]          = pnl
                pos["status"]       = "closed"
                pos["close_reason"] = "take_profit" if take_profit else "stop_loss"
                pos["closed_at"]    = datetime.now(timezone.utc).isoformat()
                mkt["pnl"]          = pnl

                reason = "TP" if take_profit else "SL"
                self.log(
                    f"  [{reason}] {mkt['city_name']} {mkt['date']} | "
                    f"${entry:.3f} → ${current_bid:.3f} | PnL: {'+' if pnl >= 0 else ''}{pnl:.2f}"
                )
                save_market(mkt)
                closed += 1

            time.sleep(0.2)

        self._state["balance"] = round(self.balance, 2)
        save_weather_state(self._state)
        return closed

    def get_status(self) -> dict:
        """Ambil snapshot status saat ini untuk reporting."""
        state = load_weather_state()
        markets = load_all_markets()
        open_pos = [
            m for m in markets
            if m.get("position") and m["position"].get("status") == "open"
        ]
        resolved = [
            m for m in markets
            if m["status"] == "resolved" and m.get("pnl") is not None
        ]
        bal = state["balance"]
        start = state["starting_balance"]
        wins = state["wins"]
        losses = state["losses"]
        total = wins + losses
        return {
            "balance":       bal,
            "starting":      start,
            "return_pct":    round((bal - start) / start * 100, 2),
            "open":          len(open_pos),
            "resolved":      len(resolved),
            "wins":          wins,
            "losses":        losses,
            "win_rate":      round(wins / total * 100, 1) if total else 0,
            "total_trades":  total,
            "peak_balance":  state.get("peak_balance", bal),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # INTERNAL METHODS
    # ─────────────────────────────────────────────────────────────────────────

    def _check_stops(self, mkt, outcomes, snap, loc) -> int:
        """Cek dan eksekusi stop-loss / trailing stop."""
        if not (mkt.get("position") and mkt["position"].get("status") == "open"):
            return 0

        pos = mkt["position"]
        current_price = None
        for o in outcomes:
            if o["market_id"] == pos["market_id"]:
                current_price = o.get("bid", o["price"])
                break

        if current_price is None:
            return 0

        entry = pos["entry_price"]
        stop  = pos.get("stop_price", entry * (1 - self.stop_loss_pct))

        # Trailing: aktifkan jika naik TRAILING_TRIGGER
        if current_price >= entry * (1 + self.trailing_trigger) and stop < entry:
            pos["stop_price"] = entry
            pos["trailing_activated"] = True

        if current_price <= stop:
            pnl = round((current_price - entry) * pos["shares"], 2)
            self.balance += pos["cost"] + pnl
            reason = "stop_loss" if current_price < entry else "trailing_stop"
            pos.update({
                "closed_at": snap.get("ts"),
                "close_reason": reason,
                "exit_price": current_price,
                "pnl": pnl,
                "status": "closed",
            })
            label = "STOP" if current_price < entry else "TRAILING BE"
            self.log(
                f"  [{label}] {loc['name']} {mkt['date']} | "
                f"${entry:.3f} → ${current_price:.3f} | PnL: {'+' if pnl >= 0 else ''}{pnl:.2f}"
            )
            return 1
        return 0

    def _check_forecast_change(self, mkt, forecast_temp, outcomes, snap, loc) -> int:
        """Close posisi jika forecast bergeser signifikan dari bucket asli."""
        if not (mkt.get("position") and forecast_temp is not None):
            return 0
        pos = mkt["position"]
        if pos.get("status") != "open":
            return 0

        t_low  = pos["bucket_low"]
        t_high = pos["bucket_high"]
        buffer = self.fc_buffer_f if loc["unit"] == "F" else self.fc_buffer_c

        if t_low == -999 or t_high == 999:
            return 0  # Edge buckets tidak di-close berdasarkan forecast change

        mid_bucket = (t_low + t_high) / 2
        half_range = abs(mid_bucket - t_low)
        forecast_far = (
            not in_bucket(forecast_temp, t_low, t_high)
            and abs(forecast_temp - mid_bucket) > (half_range + buffer)
        )

        if forecast_far:
            current_price = None
            for o in outcomes:
                if o["market_id"] == pos["market_id"]:
                    current_price = o["price"]
                    break
            if current_price is not None:
                pnl = round((current_price - pos["entry_price"]) * pos["shares"], 2)
                self.balance += pos["cost"] + pnl
                pos.update({
                    "closed_at": snap.get("ts"),
                    "close_reason": "forecast_changed",
                    "exit_price": current_price,
                    "pnl": pnl,
                    "status": "closed",
                })
                self.log(
                    f"  [CLOSE] {loc['name']} {mkt['date']} — forecast changed "
                    f"({forecast_temp}{loc['unit']} vs bucket {t_low}-{t_high}) | "
                    f"PnL: {'+' if pnl >= 0 else ''}{pnl:.2f}"
                )
                return 1
        return 0

    def _try_open_position(
        self, mkt, outcomes, snap, forecast_temp, best_source,
        city_slug, loc, horizon, date, unit_sym
    ) -> int:
        """Evaluasi dan buka posisi baru jika semua filter pass."""
        sigma = get_sigma(city_slug, best_source or "ecmwf", self._calibration)

        matched = None
        for o in outcomes:
            t_low, t_high = o["range"]
            if in_bucket(forecast_temp, t_low, t_high):
                matched = o
                break

        if not matched:
            return 0

        t_low, t_high = matched["range"]
        volume = matched["volume"]
        ask    = matched.get("ask", matched["price"])
        bid    = matched.get("bid", matched["price"])
        spread = matched.get("spread", 0)

        if volume < self.min_volume:
            return 0

        p  = bucket_prob(forecast_temp, t_low, t_high, sigma)
        ev = calc_ev(p, ask)
        if ev < self.min_ev:
            return 0

        kelly = calc_kelly(p, ask, self.kelly_fraction)
        size  = bet_size(kelly, self.balance, self.max_bet)
        if size < 0.50:
            return 0

        # Fetch real ask dari Polymarket untuk re-validasi
        try:
            mdata = get_market_detail(matched["market_id"])
            if mdata:
                real_ask    = float(mdata.get("bestAsk", ask))
                real_bid    = float(mdata.get("bestBid", bid))
                real_spread = round(real_ask - real_bid, 4)
                if real_spread > self.max_slippage or real_ask >= self.max_price:
                    return 0
                ask    = real_ask
                bid    = real_bid
                spread = real_spread
        except Exception as e:
            self.log(f"  [WARN] Could not fetch real ask: {e}")

        if ask >= self.max_price:
            return 0

        self.balance -= size
        shares = round(size / ask, 2)
        mkt["position"] = {
            "market_id":       matched["market_id"],
            "question":        matched["question"],
            "bucket_low":      t_low,
            "bucket_high":     t_high,
            "entry_price":     ask,
            "bid_at_entry":    bid,
            "spread":          spread,
            "shares":          shares,
            "cost":            size,
            "p":               round(p, 4),
            "ev":              round(calc_ev(p, ask), 4),
            "kelly":           round(kelly, 4),
            "forecast_temp":   forecast_temp,
            "forecast_src":    best_source,
            "sigma":           sigma,
            "stop_price":      round(ask * (1 - self.stop_loss_pct), 4),
            "trailing_activated": False,
            "opened_at":       snap.get("ts"),
            "status":          "open",
            "pnl":             None,
            "exit_price":      None,
            "close_reason":    None,
            "closed_at":       None,
        }
        self._state["total_trades"] += 1
        bucket_label = f"{t_low}-{t_high}{unit_sym}"
        self.log(
            f"  [BUY]  {loc['name']} {horizon} {date} | {bucket_label} | "
            f"${ask:.3f} | EV {calc_ev(p, ask):+.2f} | ${size:.2f} ({best_source.upper() if best_source else 'N/A'})"
        )
        return 1

    def _auto_resolve(self) -> int:
        """Periksa semua open positions apakah sudah resolved di Polymarket."""
        resolved_count = 0
        for mkt in load_all_markets():
            if mkt["status"] == "resolved":
                continue
            pos = mkt.get("position")
            if not pos or pos.get("status") != "open":
                continue
            market_id = pos.get("market_id")
            if not market_id:
                continue

            won = check_market_resolved(market_id)
            if won is None:
                continue

            # Fetch actual temperature untuk calibration
            actual = get_actual_temp(mkt["city"], mkt["date"])
            if actual is not None:
                mkt["actual_temp"] = actual

            price  = pos["entry_price"]
            size   = pos["cost"]
            shares = pos["shares"]
            pnl    = round(shares * (1 - price), 2) if won else round(-size, 2)

            self.balance += size + pnl
            pos.update({
                "exit_price":   1.0 if won else 0.0,
                "pnl":          pnl,
                "close_reason": "resolved",
                "closed_at":    datetime.now(timezone.utc).isoformat(),
                "status":       "closed",
            })
            mkt.update({
                "pnl":              pnl,
                "status":           "resolved",
                "resolved_outcome": "win" if won else "loss",
            })

            if won:
                self._state["wins"] += 1
            else:
                self._state["losses"] += 1

            result = "WIN" if won else "LOSS"
            self.log(
                f"  [{result}] {mkt['city_name']} {mkt['date']} | "
                f"PnL: {'+' if pnl >= 0 else ''}{pnl:.2f}"
            )
            resolved_count += 1
            save_market(mkt)
            time.sleep(0.3)

        return resolved_count
```

### 3.8 `__init__.py` — Module Export

```python
# crusaderbot/strategies/weather/__init__.py
from .strategy import WeatherStrategy

__all__ = ["WeatherStrategy"]
```

### 3.9 `weather_config.json` — File Konfigurasi

**Instruksi**: Buat file ini di `crusaderbot/config/weather_config.json`. API key TIDAK boleh ada di sini — gunakan environment variables.

```json
{
  "balance": 10000.0,
  "max_bet": 20.0,
  "min_ev": 0.10,
  "max_price": 0.45,
  "min_volume": 500,
  "min_hours": 2.0,
  "max_hours": 72.0,
  "kelly_fraction": 0.25,
  "max_slippage": 0.03,
  "scan_interval": 3600,
  "monitor_interval": 600,
  "calibration_min": 30,
  "forecast_days": 4,
  "stop_loss_pct": 0.20,
  "trailing_trigger": 0.20,
  "tp_24h": 0.85,
  "tp_48h": 0.75,
  "forecast_buffer_f": 2.0,
  "forecast_buffer_c": 1.0
}
```

---

## BAGIAN 4: INTEGRASI KE CRUSADERBOT MAIN LOOP

**Instruksi**: Setelah semua file dibuat, agent harus memodifikasi entry point utama CrusaderBot untuk mengintegrasikan WeatherStrategy. Baca arsitektur CrusaderBot terlebih dahulu dan sesuaikan pendekatan ini.

### Pola Integrasi (Minimal — sesuaikan dengan arsitektur CrusaderBot)

```python
# Di main bot runner / strategy manager CrusaderBot

import json
import time
from pathlib import Path
from strategies.weather import WeatherStrategy

# Load config
with open("config/weather_config.json") as f:
    weather_cfg = json.load(f)

# Instantiate — gunakan logger CrusaderBot jika tersedia
weather = WeatherStrategy(
    config=weather_cfg,
    logger=bot.logger  # atau None jika tidak ada
)

# Integrasi ke scheduler / event loop CrusaderBot:
# Panggil ini setiap jam (scan)
def on_weather_scan_tick():
    new_pos, closed, resolved = weather.scan_cycle()
    bot.logger.info(
        f"[WeatherStrategy] +{new_pos} opened, {closed} closed, {resolved} resolved"
    )

# Panggil ini setiap 10 menit (monitor)  
def on_weather_monitor_tick():
    closed = weather.monitor_cycle()
    if closed > 0:
        bot.logger.info(f"[WeatherStrategy] {closed} positions closed via monitor")

# Status untuk reporting
def get_weather_status():
    return weather.get_status()
```

### Jika CrusaderBot Pakai Async (asyncio)

```python
import asyncio
from strategies.weather import WeatherStrategy

class WeatherStrategyAsync:
    """Wrapper async untuk WeatherStrategy yang synchronous."""
    
    def __init__(self, config=None, logger=None):
        self._strategy = WeatherStrategy(config=config, logger=logger)
    
    async def scan_cycle(self):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._strategy.scan_cycle)
    
    async def monitor_cycle(self):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._strategy.monitor_cycle)
```

---

## BAGIAN 5: DEPENDENCIES

**Instruksi**: Tambahkan ke `requirements.txt` CrusaderBot jika belum ada:

```
requests>=2.28.0
```

Tidak ada dependencies lain yang diperlukan. Semua library yang digunakan adalah standard Python:
- `re`, `json`, `math`, `time`, `os` — stdlib
- `datetime`, `pathlib` — stdlib
- `requests` — satu-satunya external library

---

## BAGIAN 6: CHECKLIST IMPLEMENTASI

Agent wajib menyelesaikan semua item di bawah secara berurutan:

### Phase 1: Setup
- [ ] Baca struktur direktori CrusaderBot (cari entry point, base classes, config manager)
- [ ] Buat direktori `strategies/weather/` 
- [ ] Buat direktori `data/weather/markets/`
- [ ] Tambahkan `requests` ke requirements.txt jika belum ada
- [ ] Set environment variable `VISUALCROSSING_API_KEY` di `.env` atau config manager CrusaderBot

### Phase 2: Implementasi File (urutan harus diikuti)
- [ ] `locations.py` — salin data persis, tidak ada logic
- [ ] `math_utils.py` — 6 fungsi pure math
- [ ] `storage.py` — file I/O, sesuaikan path dengan struktur CrusaderBot
- [ ] `calibration.py` — sigma management
- [ ] `forecast.py` — 5 fungsi fetch (ecmwf, hrrr, metar, actual, take_snapshot)
- [ ] `market.py` — 6 fungsi Polymarket API
- [ ] `strategy.py` — WeatherStrategy class
- [ ] `__init__.py` — export
- [ ] `weather_config.json` — tanpa API key

### Phase 3: Integrasi
- [ ] Baca main loop / scheduler CrusaderBot
- [ ] Instantiate WeatherStrategy di startup
- [ ] Register `scan_cycle()` ke scheduler hourly
- [ ] Register `monitor_cycle()` ke scheduler 10-minutely
- [ ] Expose `get_status()` ke dashboard/reporting CrusaderBot jika ada

### Phase 4: Validasi
- [ ] Import test: `python -c "from strategies.weather import WeatherStrategy; w = WeatherStrategy(); print('OK')`
- [ ] Unit test math functions: verifikasi EV dan Kelly calculations
- [ ] Dry run: panggil `scan_cycle()` sekali, pastikan tidak ada error
- [ ] Pastikan `data/weather/` directory terbuat dengan benar
- [ ] Pastikan `data/weather/state.json` terisi setelah scan pertama

---

## BAGIAN 7: TROUBLESHOOTING & EDGE CASES

### Common Issues

**1. Open-Meteo API error "No data"**
- Pastikan lat/lon benar dan timezone valid
- Beberapa kota mungkin tidak punya data HRRR (non-US) — normal
- Cek apakah `models=ecmwf_ifs025` tersedia, gunakan `models=ecmwf_aifs025` sebagai fallback

**2. Polymarket event tidak ditemukan**
- Slug harus exact: `highest-temperature-in-{city}-on-{month}-{day}-{year}`
- Month dalam lowercase English: "june", "july", dst
- Bot akan skip jika event tidak ada — ini normal

**3. calibration.json kosong / tidak terupdate**
- Normal di awal — butuh 30+ resolved markets per city/source
- Pastikan Visual Crossing API key valid agar `actual_temp` bisa diisi
- Sigma default akan digunakan hingga calibration cukup

**4. Balance terus berkurang**
- Cek apakah stop_loss_pct terlalu sempit (20% cukup konservatif)
- Review min_ev — naikkan ke 0.15 jika terlalu banyak false signals
- Review min_volume — naikkan ke 1000 untuk market lebih liquid

**5. State tidak tersimpan antara restart**
- Pastikan `data/weather/state.json` di-persist (tidak di-gitignore)
- Jika CrusaderBot pakai database, pertimbangkan migrate `load_weather_state` ke DB

### Edge Cases yang Harus Di-handle

- **Market resolve tidak terduga**: `check_market_resolved()` bisa return None terus jika Polymarket API down — ini aman, posisi tetap open
- **Forecast API rate limit**: Sudah ada 0.3s sleep antar city. Jika kena rate limit, naikkan ke 1.0s
- **City tidak punya market di Polymarket**: `get_polymarket_event()` return None — scan di-skip, bukan error
- **Negative EV di semua bucket**: Sangat mungkin terjadi, berarti pasar sudah fairly priced — biarkan, tidak buka posisi
- **Forecast shift di edge bucket**: `_check_forecast_change()` skip edge buckets secara eksplisit untuk menghindari false exits

---

## BAGIAN 8: PARAMETER TUNING GUIDE

### Conservative (Recommended untuk live trading baru)
```json
{
  "min_ev": 0.15,
  "min_volume": 1000,
  "max_price": 0.40,
  "max_slippage": 0.02,
  "kelly_fraction": 0.15,
  "max_bet": 10.0,
  "stop_loss_pct": 0.25
}
```

### Default (Balanced)
```json
{
  "min_ev": 0.10,
  "min_volume": 500,
  "max_price": 0.45,
  "max_slippage": 0.03,
  "kelly_fraction": 0.25,
  "max_bet": 20.0,
  "stop_loss_pct": 0.20
}
```

### Aggressive (Untuk backtest / simulation)
```json
{
  "min_ev": 0.05,
  "min_volume": 200,
  "max_price": 0.49,
  "max_slippage": 0.05,
  "kelly_fraction": 0.35,
  "max_bet": 50.0,
  "stop_loss_pct": 0.15
}
```

---

## BAGIAN 9: NOTES UNTUK AGENT

1. **Jangan copy-paste bot_v2.py langsung** — struktur yang diminta adalah refactor yang modular, bukan monolith
2. **Path `data/weather/`** mungkin perlu disesuaikan dengan BASE_DIR CrusaderBot
3. **Logger** — prioritaskan menggunakan logger CrusaderBot yang ada, bukan print()
4. **Config loading** — jika CrusaderBot punya config manager terpusat, integrasikan ke sana daripada buat `weather_config.json` terpisah
5. **Jangan hardcode API key** — gunakan `os.environ.get()` atau config manager CrusaderBot
6. **Testing dulu** — sebelum integrasi ke main loop, test `WeatherStrategy` secara isolated
7. **Backup state** — sebelum menjalankan, pastikan ada backup `data/weather/` jika sudah ada data sebelumnya

---

## REFERENSI

- **Source code utama**: `Polybot_Weather/bot_v2.py` (1029 lines)
- **Konfigurasi source**: `Polybot_Weather/config.json`
- **Polymarket Gamma API**: `https://gamma-api.polymarket.com/`
- **Open-Meteo API**: `https://api.open-meteo.com/`
- **Aviation Weather (METAR)**: `https://aviationweather.gov/api/data/metar`
- **Visual Crossing**: `https://www.visualcrossing.com/`

---

*Dokumen ini dibuat berdasarkan audit menyeluruh terhadap Polybot_Weather/bot_v2.py. Semua implementasi mereferensikan baris kode spesifik di file tersebut.*
