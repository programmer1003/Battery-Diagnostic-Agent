"""Data Analyst: turn an uploaded battery time series into structured fault evidence.

Two layers, no LLM:
  1. TF-GDC localisation. The model reconstructs the last 512 samples. Instead of
     one window-wide MSE (which lets a short fault drown in normal samples), the
     per-step error is smoothed over 16 samples and compared with the channel's
     median error. A short fault gives a peak hundreds of times the median; normal
     noise stays within a few times.
  2. Physical rules. Thresholds come from the demo manual entries, so every rule
     finding maps to an entry id that the Retrieval Agent can pin.

The voltage column is treated as a single-cell voltage. Chemistry (NCM / LFP)
can be passed in; otherwise it is inferred from the median voltage at the start of
the record. When the start and the whole record point to different chemistries,
voltage findings are marked suspected and the user is asked to specify it.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

WINDOW = 512
ROLL = 16
LEGACY_MSE_THRESHOLD = 0.65

# Demo manual thresholds (entry in brackets).
CELL_LIMITS = {"NCM": {"under": 2.8, "over": 4.25}, "LFP": {"under": 2.5, "over": 3.65}}  # P3102 / P3101
TEMP_DERATE = 55.0  # P3201: power limited at 55 C
TEMP_STOP = 60.0  # P3201: charging stopped at 60 C
TEMP_LOW = 0.0  # P3202: charge current limited below 0 C
TEMP_RISE = 10.0  # thermal runaway warning: > 10 C within 30 s
TEMP_RISE_SECONDS = 30.0
NTC_OPEN, NTC_SHORT = -39.5, 124.5  # P3204: open reads about -40 C, short reads 125 C or more
SENSE_LOW, SENSE_HIGH = 0.5, 4.9  # P3105: a broken sense wire reads about 0 V or 5 V
# LFP sits on a 3.2-3.3 V plateau, NCM around 3.6-3.8 V.
CHEMISTRY_SPLIT = 3.45
# Chemistry is inferred from the start of the record (first fifth, at least this many samples).
CHEMISTRY_HEAD_MIN = 30

CHANNEL_NAMES = {"voltage": "\u7535\u538b", "current": "\u7535\u6d41", "temperature": "\u6e29\u5ea6"}


@dataclass
class Finding:
    rule: str
    channel: str
    entry_id: str | None
    value: float | None
    threshold: float | None
    at_time: float | None
    certainty: str  # "rule" (manual threshold crossed), "suspected", or "pattern" (TF-GDC only)
    text: str


@dataclass
class DataEvidence:
    status: str  # normal / abnormal / no_data / invalid
    rows: int = 0
    chemistry: str | None = None
    chemistry_source: str | None = None
    window: dict = field(default_factory=dict)
    tfgdc: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def candidate_entries(self) -> list[str]:
        seen = []
        for finding in self.findings:
            if finding.entry_id and finding.entry_id not in seen:
                seen.append(finding.entry_id)
        return seen

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["candidate_entries"] = self.candidate_entries
        return payload

    def to_text(self) -> str:
        if self.status == "no_data":
            return "\u3010\u6570\u636e\u5206\u6790\u62a5\u544a\u3011\u672a\u627e\u5230\u672c\u4f1a\u8bdd\u4e0a\u4f20\u7684\u65f6\u5e8f\u6570\u636e\uff08\u53ef\u80fd\u5df2\u8fc7\u671f\uff09\u3002"
        if self.status == "invalid":
            return "\u3010\u6570\u636e\u5206\u6790\u62a5\u544a\u3011\u6570\u636e\u65e0\u6cd5\u5206\u6790\uff1a" + "\uff1b".join(self.notes)
        lines = [f"\u3010\u6570\u636e\u5206\u6790\u62a5\u544a\u3011\u5224\u5b9a\uff1a{'\u5f02\u5e38' if self.status == 'abnormal' else '\u672a\u53d1\u73b0\u5f02\u5e38'}\uff0c\u5171 {self.rows} \u70b9\u3002"]
        if self.chemistry:
            source = {"inferred": "\u6309\u8bb0\u5f55\u5f00\u5934\u7535\u538b\u63a8\u65ad",
                      "inferred_ambiguous": "\u6309\u8bb0\u5f55\u5f00\u5934\u7535\u538b\u63a8\u65ad\uff0c\u5b58\u7591"}.get(
                self.chemistry_source, "\u7528\u6237\u6307\u5b9a")
            lines.append(f"\u7535\u82af\u4f53\u7cfb\uff1a{self.chemistry}\uff08{source}\uff0c\u4e2d\u4f4d\u7535\u538b {self.stats.get('voltage_median')} V\uff09\u3002")
        s = self.stats
        lines.append(
            f"\u6570\u636e\u8303\u56f4\uff1a\u7535\u538b {s.get('voltage_min')}~{s.get('voltage_max')} V\uff0c"
            f"\u7535\u6d41 {s.get('current_min')}~{s.get('current_max')} A\uff0c"
            f"\u6e29\u5ea6 {s.get('temperature_min')}~{s.get('temperature_max')} \u00b0C\uff0c"
            f"30 \u79d2\u5185\u6700\u5927\u6e29\u5347 {s.get('max_temp_rise_30s')} \u00b0C\u3002"
        )
        if self.tfgdc.get("scores"):
            scores = "\uff0c".join(f"{CHANNEL_NAMES[c]} {v}" for c, v in self.tfgdc["scores"].items())
            lines.append(f"TF-GDC \u5c40\u90e8\u5f02\u5e38\u5206\u6570\uff1a{scores}\uff08\u9608\u503c {self.tfgdc['threshold']}\uff09\u3002")
        for finding in self.findings:
            source = f" \u2192 \u5bf9\u5e94\u6761\u76ee {finding.entry_id}" if finding.entry_id else ""
            lines.append(f"- {finding.text}{source}")
        lines.extend(f"\u6ce8\uff1a{note}" for note in self.notes)
        return "\n".join(lines)


def pick_columns(df: pd.DataFrame) -> dict[str, str]:
    def find(keys, fallback):
        for column in df.columns:
            if any(key in str(column).lower() for key in keys):
                return column
        return fallback

    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    time_col = find(("time", "\u65f6\u95f4"), None)
    rest = [c for c in numeric if c != time_col]
    return {
        "time": time_col,
        "voltage": find(("volt", "\u7535\u538b"), rest[0] if len(rest) > 0 else None),
        "current": find(("current", "\u7535\u6d41"), rest[1] if len(rest) > 1 else None),
        "temperature": find(("temp", "\u6e29\u5ea6"), rest[2] if len(rest) > 2 else None),
    }


def tfgdc_scores(window: np.ndarray, model, device) -> tuple[dict, np.ndarray]:
    """Per-channel peak-to-median ratio of the smoothed reconstruction error."""
    import torch

    mean = window.mean(axis=0)
    std = window.std(axis=0) + 1e-8
    tensor = torch.tensor((window - mean) / std, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        reconstructed = model(tensor)[0]
    error = ((reconstructed - tensor) ** 2)[0].cpu().numpy()
    rolling = pd.DataFrame(error).rolling(ROLL).mean().to_numpy()[ROLL - 1 :]
    median = np.median(error, axis=0) + 1e-6
    ratio = rolling / median
    names = ("voltage", "current", "temperature")
    scores = {name: round(float(ratio[:, i].max()), 1) for i, name in enumerate(names)}
    return {"scores": scores, "window_mse": round(float(error.mean()), 4)}, ratio


def max_rise(times: np.ndarray, values: np.ndarray, seconds: float) -> tuple[float, float | None]:
    best, at = 0.0, None
    for i in range(len(values)):
        start = np.searchsorted(times, times[i] - seconds, side="left")
        rise = values[i] - values[start : i + 1].min()
        if rise > best:
            best, at = float(rise), float(times[i])
    return best, at


def first_time(times: np.ndarray, mask: np.ndarray) -> float | None:
    index = np.flatnonzero(mask)
    return float(times[index[0]]) if len(index) else None


def analyze(df: pd.DataFrame, model=None, device="cpu", chemistry: str | None = None,
            score_threshold: float | None = None) -> DataEvidence:
    threshold = score_threshold if score_threshold is not None else float(os.getenv("TFGDC_SCORE_THRESHOLD", "20"))
    cols = pick_columns(df)
    if not all(cols[c] for c in ("voltage", "current", "temperature")):
        return DataEvidence(status="invalid", rows=len(df), notes=["\u9700\u8981\u7535\u538b\u3001\u7535\u6d41\u3001\u6e29\u5ea6\u4e09\u5217\u6570\u503c\u6570\u636e"])

    frame = df[[cols["voltage"], cols["current"], cols["temperature"]]].astype(float)
    if frame.isna().any().any():
        frame = frame.interpolate(limit_direction="both")
    times = df[cols["time"]].to_numpy(dtype=float) if cols["time"] else np.arange(len(df), dtype=float)
    volt, curr, temp = (frame.iloc[:, i].to_numpy() for i in range(3))
    evidence = DataEvidence(status="normal", rows=len(df))
    findings = evidence.findings

    # Sensor faults first, so a 0 V or -40 C reading is not mistaken for a real fault.
    sense_bad = (volt <= SENSE_LOW) | (volt >= SENSE_HIGH)
    ntc_bad = (temp <= NTC_OPEN) | (temp >= NTC_SHORT)
    if sense_bad.any():
        findings.append(Finding("sense_wire", "voltage", "P3105", round(float(volt[sense_bad][0]), 3), None,
                                first_time(times, sense_bad), "rule",
                                f"\u7535\u538b\u8bfb\u6570\u51fa\u73b0 {np.round(volt[sense_bad][0], 2)} V \u7684\u4e0d\u5408\u7406\u503c\uff08{int(sense_bad.sum())} \u70b9\uff09\uff0c\u7b26\u5408\u91c7\u6837\u7ebf\u65ad\u7ebf\u7279\u5f81"))
    if ntc_bad.any():
        findings.append(Finding("ntc_fault", "temperature", "P3204", round(float(temp[ntc_bad][0]), 1), None,
                                first_time(times, ntc_bad), "rule",
                                f"\u6e29\u5ea6\u8bfb\u6570\u51fa\u73b0 {np.round(temp[ntc_bad][0], 1)} \u00b0C \u7684\u9650\u503c\uff08{int(ntc_bad.sum())} \u70b9\uff09\uff0c\u7b26\u5408 NTC \u4f20\u611f\u5668\u5f00\u8def/\u77ed\u8def\u7279\u5f81"))
    v_ok, t_ok = volt[~sense_bad], temp[~ntc_bad]
    t_times = times[~ntc_bad]

    median_v = float(np.median(v_ok)) if len(v_ok) else float("nan")
    if chemistry:
        evidence.chemistry, evidence.chemistry_source = chemistry.upper(), "given"
    elif len(v_ok):
        # A fault usually comes later in the record. Using the whole-record median, a long
        # under-voltage stretch turned an NCM cell into LFP, and its normal 3.7 V then
        # read as over-voltage (P3101 instead of P3102).
        head_median = float(np.median(v_ok[: max(CHEMISTRY_HEAD_MIN, len(v_ok) // 5)]))
        evidence.chemistry = "LFP" if head_median < CHEMISTRY_SPLIT else "NCM"
        evidence.chemistry_source = "inferred"
        if (median_v < CHEMISTRY_SPLIT) != (head_median < CHEMISTRY_SPLIT):
            evidence.chemistry_source = "inferred_ambiguous"
            evidence.notes.append(
                f"\u8bb0\u5f55\u5f00\u5934\u4e2d\u4f4d\u7535\u538b {head_median:.2f} V\uff0c\u6574\u4f53\u4e2d\u4f4d\u7535\u538b {median_v:.2f} V\uff0c"
                f"\u5206\u5c5e\u4e0d\u540c\u7535\u82af\u4f53\u7cfb\u533a\u95f4\uff1b\u7535\u538b\u7ed3\u8bba\u6309 {evidence.chemistry} \u5224\u5b9a\uff0c\u53ea\u80fd\u4f5c\u4e3a\u7591\u4f3c\uff0c"
                "\u8bf7\u5728\u4e0a\u4f20\u6570\u636e\u65f6\u6307\u5b9a\u7535\u82af\u4f53\u7cfb\uff08NCM/LFP\uff09"
            )
    voltage_certainty = "suspected" if evidence.chemistry_source == "inferred_ambiguous" else "rule"
    rise, rise_at = max_rise(t_times, t_ok, TEMP_RISE_SECONDS) if len(t_ok) else (0.0, None)
    r = lambda value, digits=2: None if value is None or value != value else round(float(value), digits)
    evidence.stats = {
        "voltage_median": r(median_v), "voltage_min": r(v_ok.min() if len(v_ok) else None),
        "voltage_max": r(v_ok.max() if len(v_ok) else None),
        "current_min": r(curr.min()), "current_max": r(curr.max()),
        "temperature_min": r(t_ok.min() if len(t_ok) else None, 1),
        "temperature_max": r(t_ok.max() if len(t_ok) else None, 1),
        "max_temp_rise_30s": r(rise, 1),
    }

    if len(v_ok) and evidence.chemistry in CELL_LIMITS:
        limits = CELL_LIMITS[evidence.chemistry]
        low = volt < limits["under"]
        low &= ~sense_bad
        if low.any():
            findings.append(Finding("cell_under_voltage", "voltage", "P3102", r(v_ok.min(), 3), limits["under"],
                                    first_time(times, low), voltage_certainty,
                                    f"\u7535\u538b\u6700\u4f4e {r(v_ok.min())} V\uff0c\u4f4e\u4e8e {evidence.chemistry} \u5355\u4f53\u6b20\u538b\u4e0b\u9650 {limits['under']} V"))
        high = (volt > limits["over"]) & ~sense_bad
        if high.any():
            findings.append(Finding("cell_over_voltage", "voltage", "P3101", r(v_ok.max(), 3), limits["over"],
                                    first_time(times, high), voltage_certainty,
                                    f"\u7535\u538b\u6700\u9ad8 {r(v_ok.max())} V\uff0c\u9ad8\u4e8e {evidence.chemistry} \u5355\u4f53\u8fc7\u538b\u4e0a\u9650 {limits['over']} V"))
    if len(t_ok):
        hot = (temp >= TEMP_DERATE) & ~ntc_bad
        if hot.any():
            stop = "\uff0c\u5df2\u8fbe\u5230 60 \u00b0C \u505c\u6b62\u5145\u7535\u9608\u503c" if t_ok.max() >= TEMP_STOP else ""
            findings.append(Finding("over_temperature", "temperature", "P3201", r(t_ok.max(), 1), TEMP_DERATE,
                                    first_time(times, hot), "rule",
                                    f"\u6e29\u5ea6\u6700\u9ad8 {r(t_ok.max(), 1)} \u00b0C\uff0c\u8fbe\u5230 {TEMP_DERATE:g} \u00b0C \u9650\u529f\u7387\u9608\u503c{stop}"))
        cold = (temp < TEMP_LOW) & ~ntc_bad
        if cold.any():
            findings.append(Finding("under_temperature", "temperature", "P3202", r(t_ok.min(), 1), TEMP_LOW,
                                    first_time(times, cold), "rule",
                                    f"\u6e29\u5ea6\u6700\u4f4e {r(t_ok.min(), 1)} \u00b0C\uff0c\u4f4e\u4e8e {TEMP_LOW:g} \u00b0C\uff0c\u5145\u7535\u7535\u6d41\u5e94\u53d7\u9650"))
        if rise > TEMP_RISE:
            findings.append(Finding("rapid_temperature_rise", "temperature", "\u70ed\u5931\u63a7\u9884\u8b66", r(rise, 1), TEMP_RISE,
                                    rise_at, "suspected",
                                    f"30 \u79d2\u5185\u6e29\u5347 {r(rise, 1)} \u00b0C\uff0c\u8d85\u8fc7 {TEMP_RISE:g} \u00b0C\uff1b\u6570\u636e\u4e2d\u6ca1\u6709\u70df\u96fe\u4fe1\u53f7\uff0c\u53ea\u80fd\u5224\u4e3a\u7591\u4f3c\u70ed\u5931\u63a7"))

    if model is not None and len(df) >= WINDOW:
        window = frame.tail(WINDOW).to_numpy()
        window_times = times[-WINDOW:]
        tf, ratio = tfgdc_scores(window, model, device)
        tf["threshold"] = threshold
        tf["legacy_mse_abnormal"] = tf["window_mse"] >= LEGACY_MSE_THRESHOLD
        evidence.window = {"start": float(window_times[0]), "end": float(window_times[-1]), "samples": WINDOW}
        flagged = []
        for i, name in enumerate(("voltage", "current", "temperature")):
            if tf["scores"][name] < threshold:
                continue
            hits = np.flatnonzero(ratio[:, i] >= threshold)
            span = (float(window_times[hits[0]]), float(window_times[min(hits[-1] + ROLL - 1, WINDOW - 1)]))
            flagged.append({"channel": name, "score": tf["scores"][name], "start": span[0], "end": span[1]})
            if not any(f.channel == name for f in findings):
                findings.append(Finding("tfgdc_pattern", name, None, tf["scores"][name], threshold, span[0], "pattern",
                                        f"TF-GDC \u5728{CHANNEL_NAMES[name]}\u901a\u9053\u68c0\u6d4b\u5230\u5c40\u90e8\u5f02\u5e38\uff08t={span[0]:g}~{span[1]:g} s\uff0c\u5206\u6570 {tf['scores'][name]}\uff09\uff0c"
                                        "\u672a\u8d8a\u8fc7\u624b\u518c\u9608\u503c\uff0c\u65e0\u6cd5\u5bf9\u5e94\u5230\u5177\u4f53\u6545\u969c\u7801\uff0c\u5efa\u8bae\u4eba\u5de5\u590d\u6838\u539f\u59cb\u6570\u636e"))
        tf["flagged"] = flagged
        evidence.tfgdc = tf
    elif model is not None:
        evidence.notes.append(f"\u6570\u636e\u4e0d\u8db3 {WINDOW} \u70b9\uff0c\u672a\u8fd0\u884c TF-GDC\uff0c\u53ea\u505a\u4e86\u89c4\u5219\u68c0\u67e5")

    evidence.status = "abnormal" if findings else "normal"
    return evidence