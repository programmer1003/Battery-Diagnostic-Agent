"""Generate reproducible evaluation fixtures.

Outputs (git-ignored, regenerate any time):
  evals/fixtures/battery_manual.pdf   built from Battery_RAG/battery_manual_full.txt (45 entries)
  evals/fixtures/fault_battery.csv    600 rows, voltage sag + temperature spike at the end
  evals/fixtures/healthy_battery.csv  600 rows, stable operation
  evals/fixtures/scenarios/*.csv      Data Analyst scenarios, see SCENARIOS

Same signal shapes as make_csv.py / make_normal_csv.py, but seeded so every run
produces identical data, and the TF-GDC tool needs >= 512 rows.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
KNOWLEDGE = ROOT / "Battery_RAG" / "battery_manual_full.txt"
OUT = ROOT / "evals" / "fixtures"
CJK_FONTS = [Path(r"C:\Windows\Fonts\simhei.ttf"), Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")]


def make_csvs(rows: int = 600, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    voltage = rng.normal(3.8, 0.05, rows)
    current = rng.normal(1.0, 0.1, rows)
    temperature = rng.normal(25.0, 1.0, rows)
    voltage[-20:] = rng.normal(2.5, 0.1, 20)
    temperature[-20:] = rng.normal(55.0, 2.0, 20)
    pd.DataFrame({
        "Time(s)": range(rows),
        "Voltage(V)": voltage,
        "Current(A)": current,
        "Temperature(C)": temperature,
    }).to_csv(OUT / "fault_battery.csv", index=False)

    pd.DataFrame({
        "Time(s)": range(rows),
        "Voltage(V)": rng.normal(3.7, 0.01, rows),
        "Current(A)": rng.normal(10.0, 0.1, rows),
        "Temperature(C)": rng.normal(25.0, 0.5, rows),
    }).to_csv(OUT / "healthy_battery.csv", index=False)


# Extra scenarios for the Data Analyst. Each is 600 rows at 1 Hz; "expected" lists the
# manual entries the analyst should map the data to ([] means no fault).
SCENARIOS = {
    "under_voltage_only": {"expected": ["P3102"], "desc": "NCM cell sags to 2.6 V at the end, temperature normal"},
    "slow_over_temp": {"expected": ["P3201"], "desc": "temperature climbs slowly from 30 to 57 C, no fast rise"},
    "rapid_temp_rise": {"expected": ["热失控预警"], "desc": "temperature jumps 25 to 45 C within 20 s, stays below 55 C"},
    "current_spike": {"expected": [], "desc": "short current spikes, within manual thresholds; TF-GDC pattern only"},
    "sense_wire_open": {"expected": ["P3105"], "desc": "voltage reads 0 V for the last 30 samples"},
    "ntc_open": {"expected": ["P3204"], "desc": "temperature reads -40 C for the last 40 samples"},
    "noisy_normal": {"expected": [], "desc": "normal operation with larger noise and a slow drive-cycle current"},
}


def make_scenarios(rows: int = 600, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(rows, dtype=float)
    out = {}

    def base(volt=3.7, current=10.0, temp=25.0, noise=(0.01, 0.1, 0.5)):
        return (rng.normal(volt, noise[0], rows), rng.normal(current, noise[1], rows), rng.normal(temp, noise[2], rows))

    v, i, tc = base()
    v[-30:] = np.linspace(3.6, 2.6, 30) + rng.normal(0, 0.01, 30)
    out["under_voltage_only"] = (v, i, tc)

    v, i, tc = base()
    tc = np.linspace(30.0, 57.0, rows) + rng.normal(0, 0.3, rows)
    out["slow_over_temp"] = (v, i, tc)

    v, i, tc = base()
    tc[-40:-20] = np.linspace(25.0, 45.0, 20)
    tc[-20:] = rng.normal(45.0, 0.5, 20)
    out["rapid_temp_rise"] = (v, i, tc)

    v, i, tc = base()
    for start in (520, 560):
        i[start:start + 5] = rng.normal(60.0, 2.0, 5)
    out["current_spike"] = (v, i, tc)

    v, i, tc = base()
    v[-30:] = 0.0
    out["sense_wire_open"] = (v, i, tc)

    v, i, tc = base()
    tc[-40:] = -40.0
    out["ntc_open"] = (v, i, tc)

    v, i, tc = base(noise=(0.03, 1.5, 1.0))
    i = i + 8.0 * np.sin(t / 40.0)
    v = v - 0.004 * (i - 10.0)
    out["noisy_normal"] = (v, i, tc)

    folder = OUT / "scenarios"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (volt, curr, temp) in out.items():
        pd.DataFrame({"Time(s)": t.astype(int), "Voltage(V)": volt, "Current(A)": curr,
                      "Temperature(C)": temp}).to_csv(folder / f"{name}.csv", index=False)
    return out


def make_pdf() -> None:
    from fpdf import FPDF

    font = next((f for f in CJK_FONTS if f.exists()), None)
    if font is None:
        raise SystemExit("No CJK font found; add one to CJK_FONTS")

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.add_font("cjk", fname=str(font))
    pdf.set_font("cjk", size=11)
    for line in KNOWLEDGE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pdf.multi_cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(4)
    pdf.output(str(OUT / "battery_manual.pdf"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    make_csvs(seed=args.seed)
    make_scenarios()
    make_pdf()
    for item in sorted(OUT.iterdir()):
        print(f"{item.name}\t{item.stat().st_size} bytes")


if __name__ == "__main__":
    main()