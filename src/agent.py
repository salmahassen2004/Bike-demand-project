"""
agent.py
========
GenAI agent for Oslo City Bike demand planning.

The agent is an LLM with *tools*. The LLM never invents numbers: every
number in an answer comes from a tool that uses our trained model or our
processed data. The LLM's job is to understand the question, pick the right
tools, and explain the result in plain language.

Tools
-----
predict_hourly_demand   model prediction for one date and hour (+ what-if weather)
predict_day_profile     24 predictions for a date, with peak hours
historical_demand       averages from the historical data
station_recommendations stations that run empty / full -> rebalancing advice
model_info              model accuracy, important features and limitations

LLM providers (OpenAI-compatible chat API, selected with environment variables)
-------------------------------------------------------------------------------
  LLM_PROVIDER=gemini  GEMINI_API_KEY=...        (free key from Google AI Studio)
  LLM_PROVIDER=ollama                            (local model, e.g. `ollama pull llama3.1`)
  LLM_PROVIDER=openai  OPENAI_API_KEY=...
  LLM_MODEL=...        optional, overrides the default model name
If no provider is available the agent runs in OFFLINE mode: a simple
rule-based router calls the same tools, so the demo still works.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date as date_cls

import joblib
import numpy as np
import pandas as pd

import bike_pipeline as bp

# ---------------------------------------------------------------------------
# Load model and data once
# ---------------------------------------------------------------------------
_ARTIFACT_FILE = bp.MODELS_DIR / "agent_model.joblib"



class DemandTools:
    """All tool functions. Each returns a JSON-serialisable dict."""

    def __init__(self):
        art = joblib.load(_ARTIFACT_FILE)
        self.model = art["model"]
        self.features = art["features"]
        self.uses_weather = art["uses_weather"]
        self.low_thr, self.peak_thr = art["thresholds"]
        self.metrics = art["metrics"]
        self.importance = art["importance"]
        self.hourly = pd.read_csv(bp.PROCESSED_DIR / "hourly_features.csv", parse_dates=["date", "timestamp"])
        self.stations = pd.read_csv(bp.PROCESSED_DIR / "station_profile.csv")
        self.weather = bp.load_weather() if self.uses_weather else None
        if self.weather is not None:
            w = self.weather.copy()
            w["month"] = w["date"].dt.month
            self.weather_clim = w.groupby(["month", "hour"])[bp.WEATHER_FEATURES].mean()

    # ---------------- helpers ----------------
    def _feature_row(self, day: pd.Timestamp, hour: int, weather: dict) -> pd.DataFrame:
        row = pd.DataFrame({"date": [day], "hour": [hour]})
        row = bp.add_calendar_features(row)
        weather_source = None
        if self.uses_weather:
            known = None
            if self.weather is not None:
                m = self.weather[(self.weather["date"] == day) & (self.weather["hour"] == hour)]
                known = m.iloc[0] if len(m) else None
            for col in bp.WEATHER_FEATURES:
                if weather.get(col) is not None:
                    row[col] = float(weather[col]); weather_source = "user what-if"
                elif known is not None:
                    row[col] = float(known[col]); weather_source = weather_source or "observed"
                else:
                    row[col] = float(self.weather_clim.loc[(day.month, hour), col])
                    weather_source = weather_source or "typical for month (climatology)"
        return row, weather_source

    def _level(self, value: float) -> str:
        return str(bp.demand_level([value], self.low_thr, self.peak_thr)[0])

    @staticmethod
    def _parse_date(d: str) -> pd.Timestamp:
        return pd.Timestamp(pd.to_datetime(d).date())

    
    # ---------------- tools ----------------
    def predict_hourly_demand(self, date: str, hour: int, temperature=None,
                              precipitation=None, wind_speed=None) -> dict:
        day, hour = self._parse_date(date), int(hour)
        weather = {"temperature": temperature, "precipitation": precipitation, "wind_speed": wind_speed}
        row, wsrc = self._feature_row(day, hour, weather)
        pred = max(0.0, float(self.model.predict(row[self.features])[0]))

        h = self.hourly
        same = h[(h["hour"] == hour) & (h["month"] == day.month) & (h["is_workday"] == int(row["is_workday"].iloc[0]))]
        actual = h[(h["date"] == day) & (h["hour"] == hour)]
        out = {
            "date": str(day.date()), "weekday": day.day_name(), "hour": hour,
            "predicted_trip_starts": round(pred),
            "demand_level": self._level(pred),
            "typical_uncertainty_MAE": round(self.metrics["MAE"]),
            "historical_average_same_hour_month_daytype": round(float(same["trip_count_clean"].mean()), 1) if len(same) else None,
            "is_public_holiday": bool(row["is_holiday"].iloc[0]),
            "day_type": "workday" if row["is_workday"].iloc[0] else "weekend/holiday",
        }
        if self.uses_weather:
            out["weather_used"] = {c: round(float(row[c].iloc[0]), 1) for c in bp.WEATHER_FEATURES}
            out["weather_source"] = wsrc
        if len(actual):
            out["actual_recorded_trip_starts"] = int(actual["trip_count"].iloc[0])
            out["note"] = ("This date is inside the data the agent model was trained on, so the prediction is "
                           "in-sample; the test MAE is the honest measure of accuracy for new dates.")
        return out

    def predict_day_profile(self, date: str, temperature=None, precipitation=None, wind_speed=None) -> dict:
        preds = [self.predict_hourly_demand(date, h, temperature, precipitation, wind_speed) for h in range(24)]
        values = [p["predicted_trip_starts"] for p in preds]
        order = np.argsort(values)[::-1]
        return {
            "date": preds[0]["date"], "weekday": preds[0]["weekday"], "day_type": preds[0]["day_type"],
            "predicted_total_trips": int(sum(values)),
            "peak_hours": [{"hour": int(h), "predicted": values[h]} for h in order[:3]],
            "quietest_hours": [{"hour": int(h), "predicted": values[h]} for h in order[-3:]],
            "hourly_predictions": values,
            "peak_threshold_trips_per_hour": round(self.peak_thr),
            "weather_source": preds[0].get("weather_source"),
        }

    def historical_demand(self, month: int | None = None, day_type: str | None = None,
                          hour: int | None = None) -> dict:
        h = self.hourly
        if month:
            h = h[h["month"] == int(month)]
        if day_type:
            h = h[h["is_workday"] == (1 if day_type.startswith("work") else 0)]
        if hour is not None:
            h = h[h["hour"] == int(hour)]
        if h.empty:
            return {"error": "no data for that selection"}
        by_hour = h.groupby("hour")["trip_count_clean"].mean().round(1)
        return {
            "filter": {"month": month, "day_type": day_type, "hour": hour},
            "n_hours_in_data": int(len(h)),
            "average_trip_starts_per_hour": round(float(h["trip_count_clean"].mean()), 1),
            "busiest_hour": int(by_hour.idxmax()), "busiest_hour_average": float(by_hour.max()),
            "average_by_hour": {int(k): float(v) for k, v in by_hour.items()} if hour is None else None,
        }

    def station_recommendations(self, day_type: str = "workday", hour_from: int = 7,
                                hour_to: int = 9, n: int = 5) -> dict:
        s = self.stations
        dt = "workday" if day_type.startswith("work") else "weekend/holiday"
        s = s[(s["day_type"] == dt) & (s["hour"] >= int(hour_from)) & (s["hour"] <= int(hour_to))]
        agg = s.groupby("station")[["avg_starts", "avg_ends", "net_flow"]].sum().round(1)
        n = int(n)
        return {
            "day_type": dt, "hours": f"{int(hour_from):02d}:00-{int(hour_to):02d}:59",
            "explanation": "net_flow = average bikes arriving minus leaving in the window. "
                           "Negative -> station runs empty (bring bikes). Positive -> station fills up (remove bikes).",
            "stations_running_empty_bring_bikes": agg.nsmallest(n, "net_flow").reset_index().to_dict("records"),
            "stations_filling_up_remove_bikes": agg.nlargest(n, "net_flow").reset_index().to_dict("records"),
            "busiest_start_stations": agg.nlargest(n, "avg_starts").reset_index()[["station", "avg_starts"]].to_dict("records"),
        }

    def model_info(self) -> dict:
        return {
            "model": type(self.model).__name__,
            "features": self.features,
            "test_period": f"{bp.TEST_START} to end of data (summer/early autumn 2026)",
            "test_metrics": {k: round(v, 3) for k, v in self.metrics.items()},
            "most_important_features": self.importance,
            "demand_levels": {"Low": f"< {self.low_thr:.0f} trips/h", "Peak": f">= {self.peak_thr:.0f} trips/h"},
            "limitations": [
                "Recorded trips measure used bikes, not unmet demand when stations are empty.",
                "Only 13 months of data: each calendar month is seen at most twice.",
                "Weather what-ifs use observed or typical weather, not a real forecast." if self.uses_weather
                else "The model has no weather information.",
                "Special events (concerts, sports, 17 May parades) are not modelled.",
            ],
        }

    

# ---------------------------------------------------------------------------
# Tool schemas for the LLM (OpenAI function-calling format)
# ---------------------------------------------------------------------------
_WEATHER_PROPS = {
    "temperature": {"type": "number", "description": "What-if air temperature in °C (optional)"},
    "precipitation": {"type": "number", "description": "What-if precipitation in mm per hour (optional)"},
    "wind_speed": {"type": "number", "description": "What-if wind speed in m/s (optional)"},
}
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "predict_hourly_demand",
        "description": "Predict the number of Oslo City Bike trip starts for one date and hour. "
                       "Also returns historical average and the recorded value if the date is in the data.",
        "parameters": {"type": "object", "properties": {
            "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
            "hour": {"type": "integer", "description": "Hour of day 0-23 (local Oslo time)"},
            **_WEATHER_PROPS}, "required": ["date", "hour"]}}},
    {"type": "function", "function": {
        "name": "predict_day_profile",
        "description": "Predict trip starts for all 24 hours of a date and return peak and quiet hours.",
        "parameters": {"type": "object", "properties": {
            "date": {"type": "string", "description": "Date as YYYY-MM-DD"}, **_WEATHER_PROPS},
            "required": ["date"]}}},
    {"type": "function", "function": {
        "name": "historical_demand",
        "description": "Average historical hourly trip starts, optionally filtered by month, day type and hour.",
        "parameters": {"type": "object", "properties": {
            "month": {"type": "integer", "description": "Month 1-12"},
            "day_type": {"type": "string", "enum": ["workday", "weekend"]},
            "hour": {"type": "integer", "description": "Hour 0-23"}}}}},
    {"type": "function", "function": {
        "name": "station_recommendations",
        "description": "Rebalancing advice: stations that run empty or fill up in a time window, and the busiest start stations.",
        "parameters": {"type": "object", "properties": {
            "day_type": {"type": "string", "enum": ["workday", "weekend"]},
            "hour_from": {"type": "integer"}, "hour_to": {"type": "integer"},
            "n": {"type": "integer", "description": "Number of stations to return (default 5)"}}}}},
    {"type": "function", "function": {
        "name": "model_info",
        "description": "Accuracy of the prediction model, most important features and known limitations.",
        "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM_PROMPT = f"""You are a planning assistant for Oslo City Bike (Oslo Bysykkel) operations staff.
You help them understand and plan for hourly bike demand.

Rules:
- ALWAYS use the tools to get numbers. Never guess or invent numbers.
- When you give a prediction, also give the typical error (MAE) so the user knows the uncertainty,
  and compare with the historical average when it helps.
- Explain *why* in plain language (time of day, workday vs weekend, season, weather).
- When useful, give a concrete operational recommendation (e.g. which stations to refill before the peak).
- Be honest about limitations; call model_info if the user asks how reliable the model is.
- Answer in the same language as the user (Norwegian or English). Keep answers short.
The data covers 1 September 2025 to 30 September 2026. Today's date is {date_cls.today().isoformat()}."""



# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------
class BikeDemandAgent:
    def __init__(self, provider: str | None = None, model: str | None = None, verbose: bool = True):
        self.tools = DemandTools()
        self.verbose = verbose
        self.provider = (provider or os.getenv("LLM_PROVIDER", "")).lower()
        self.client, self.model_name = self._make_client(model)
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _make_client(self, model):
        try:
            from openai import OpenAI
        except ImportError:
            return None, None
        p = self.provider
        if p == "gemini" and os.getenv("GEMINI_API_KEY"):
            return OpenAI(api_key=os.environ["GEMINI_API_KEY"],
                          base_url="https://generativelanguage.googleapis.com/v1beta/openai/"), \
                model or os.getenv("LLM_MODEL", "gemini-flash-latest")
        if p == "ollama":
            return OpenAI(api_key="ollama", base_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1")), \
                model or os.getenv("LLM_MODEL", "llama3.1")
        if p == "openai" and os.getenv("OPENAI_API_KEY"):
            return OpenAI(), model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        return None, None

    @property
    def mode(self) -> str:
        return f"LLM ({self.provider}: {self.model_name})" if self.client else "OFFLINE (rule-based fallback)"

    def _call_tool(self, name: str, args: dict) -> dict:
        if self.verbose:
            print(f"  [tool call] {name}({json.dumps(args, ensure_ascii=False)})")
        try:
            return getattr(self.tools, name)(**args)
        except Exception as e:  # the LLM can send bad arguments; report back instead of crashing
            return {"error": f"{type(e).__name__}: {e}"}

    def ask(self, question: str, max_steps: int = 6) -> str:
        if self.client is None:
            return self._offline_answer(question)
        self.history.append({"role": "user", "content": question})
        for _ in range(max_steps):
            resp = self.client.chat.completions.create(
                model=self.model_name, messages=self.history, tools=TOOL_SCHEMAS, tool_choice="auto")
            msg = resp.choices[0].message
            if not msg.tool_calls:
                self.history.append({"role": "assistant", "content": msg.content})
                return msg.content
            self.history.append(msg.model_dump(exclude_none=True))
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = self._call_tool(tc.function.name, args)
                self.history.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": json.dumps(result, ensure_ascii=False, default=str)})
        return "Sorry, I could not finish that request within the step limit."

    
    # ---------------- offline fallback ----------------
    def _offline_answer(self, q: str) -> str:
        """Very small rule-based router so the demo works without an LLM.
        It recognises a date (YYYY-MM-DD), an hour (e.g. 'kl 8' / '08:00'),
        and keywords for stations / reliability / rain."""
        ql = q.lower()
        date_m = re.search(r"\d{4}-\d{2}-\d{2}", q)
        hour_m = re.search(r"(?:kl\.?\s*|at\s+)(\d{1,2})|(\d{1,2}):00", ql)
        hour = int(next(g for g in hour_m.groups() if g)) if hour_m else None
        rain = 3.0 if any(w in ql for w in ["regn", "rain", "nedbør"]) else None

        if any(w in ql for w in ["stasjon", "station", "rebalanc", "flytte", "tom"]):
            r = self._call_tool("station_recommendations", {
                "day_type": "weekend" if "helg" in ql or "weekend" in ql else "workday",
                "hour_from": hour if hour is not None else 7, "hour_to": (hour if hour is not None else 7) + 2})
            empty = ", ".join(f"{x['station']} ({x['net_flow']:+.1f})" for x in r["stations_running_empty_bring_bikes"])
            full = ", ".join(f"{x['station']} ({x['net_flow']:+.1f})" for x in r["stations_filling_up_remove_bikes"])
            return (f"[offline] {r['day_type']} {r['hours']}:\n- Bring bikes to (runs empty): {empty}\n"
                    f"- Remove bikes from (fills up): {full}")
        if any(w in ql for w in ["pålitelig", "reliable", "accurate", "nøyaktig", "modell", "model"]):
            r = self._call_tool("model_info", {})
            return (f"[offline] {r['model']} — test MAE {r['test_metrics']['MAE']:.0f} trips/h, "
                    f"R² {r['test_metrics']['R2']:.2f}. Most important: "
                    f"{', '.join(list(r['most_important_features'])[:3])}. Limitations: {r['limitations'][0]}")
        if date_m and hour is not None:
            r = self._call_tool("predict_hourly_demand", {"date": date_m.group(), "hour": hour, "precipitation": rain})
            txt = (f"[offline] {r['weekday']} {r['date']} kl {hour:02d}: predicted {r['predicted_trip_starts']} "
                   f"trip starts (±{r['typical_uncertainty_MAE']}), level {r['demand_level']}. "
                   f"Historical average for comparable hours: {r['historical_average_same_hour_month_daytype']}.")
            if "actual_recorded_trip_starts" in r:
                txt += f" Recorded: {r['actual_recorded_trip_starts']}."
            return txt
        if date_m:
            r = self._call_tool("predict_day_profile", {"date": date_m.group(), "precipitation": rain})
            peaks = ", ".join(f"{p['hour']:02d}:00 ({p['predicted']})" for p in r["peak_hours"])
            return f"[offline] {r['weekday']} {r['date']}: about {r['predicted_total_trips']} trips. Peak hours: {peaks}."
        return ("[offline] I can answer questions with a date (YYYY-MM-DD) and optionally an hour, "
                "about stations/rebalancing, or about how reliable the model is.")

    