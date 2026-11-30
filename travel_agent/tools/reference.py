"""Offline keyword retrieval over OurAirports rows and dated BTS route samples."""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timezone
from heapq import nsmallest

from google.adk.tools.tool_context import ToolContext

from travel_agent.core.reference import airports, bts
from travel_agent.schemas import Evidence, ToolResult
from travel_agent.tools import replay


SOURCE = "airport_route_reference"
_ARROW = r"(?:->|→|–|-|/)"
_ROUTE = re.compile(rf"\b([a-z]{{3}})\s*(?:{_ARROW}|\bto\b)\s*([a-z]{{3}})\b", re.I)
_CODE_PAIR = re.compile(r"^\s*([a-z]{3})\s+([a-z]{3})\b", re.I)
_STOP = {"the", "for", "of", "in", "at", "and", "on", "reference"}
_ROUTE_WORDS = set("bts route routes historical history flights sample on time performance "
                   "departure departures arrival arrivals delay delays delayed cancellation cancellations "
                   "cancelled rate rates".split())
_MONTHS = {name.casefold() for name in (*calendar.month_name, *calendar.month_abbr) if name}
_NEED_ENDPOINTS = "BTS route history requires both an origin and a destination (e.g. JFK to SFO)."
_DATE_HINT = "Unsupported BTS date. Use YYYY-MM (e.g. 2025-09)."
_RELATIVE_DATE = re.compile(r"\b(?:last|previous|next|this|past|ago|today|tomorrow|yesterday|year to date)\b", re.I)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold())) - _STOP


def _validate_route_date(query: str) -> None:
    """Reject relative dates and malformed numeric periods before treating them as keywords."""
    if _RELATIVE_DATE.search(query):
        raise ValueError(_DATE_HINT)
    for period in re.findall(r"\b\d+(?:[-/]\d+)+\b", query):
        if not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", period):
            raise ValueError(_DATE_HINT)


def _airport_hits(terms: set[str], fetched: str) -> list[Evidence]:
    matches = []
    rows = airports.all_airports()
    if not rows:
        raise ValueError("The local OurAirports table is unavailable.")
    for row in rows:
        code = row["iata"]
        names = _words(f"{row['icao']} {row['name']} {row['municipality']}")
        fields = names | _words(f"{row['timezone']} airport timezone time zone municipality city ICAO IATA")
        if not terms <= fields | {code.casefold()}:
            continue
        # Exact codes and named places precede matches only in the time-zone field.
        matches.append((code.casefold() not in terms, -len(terms & names), code, row))
    hits = []
    for _, _, code, row in nsmallest(3, matches, key=lambda item: item[:3]):
        hits.append(Evidence(
            id=f"ref:airport:{code}", source=SOURCE, subject=code, fetched_at=fetched,
            observation=(f"{code} ({row['icao']}): {row['name']}, {row['municipality']}. "
                         f"Local time zone: {row['timezone']}."),
            data={**row, "dataset": "OurAirports", "source_file": "travel_agent/data/processed/airports.csv",
                  "temporal_scope": "reference"},
        ))
    return hits


def _route_hits(terms: set[str], route: tuple[str, str], fetched: str) -> list[Evidence]:
    # Filter keys before formatting evidence. Each row is exactly one direction and month.
    origin, destination = route
    subject = f"{origin}-{destination}"
    keywords = terms - _ROUTE_WORDS - {origin.casefold(), destination.casefold()}
    unknown = sorted(word for word in keywords - _MONTHS
                     if not re.fullmatch(r"[0-9]{4}|0[1-9]|1[0-2]", word))
    if unknown:
        raise ValueError(f"Unsupported BTS keyword: {', '.join(unknown)}.")
    records = bts.monthly_route_samples(origin, destination)
    matches = []
    for period in records:
        year, month = period.split("-")
        month_name = calendar.month_name[int(month)].casefold()
        fields = {year, month, month_name, month_name[:3]}
        if keywords <= fields:
            matches.append(period)
    hits = []
    for period in sorted(matches, reverse=True)[:3]:
        row = records[period]
        stats = ", ".join(f"{row[field]:.1%} {label}" for field, label in (
            ("dep_del15", "departures delayed at least 15 minutes"),
            ("arr_del15", "arrivals delayed at least 15 minutes"),
            ("cancel_rate", "cancelled"),
        ) if row.get(field) is not None)
        hits.append(Evidence(
            id=f"ref:bts:{subject}-{period}", source=SOURCE, subject=subject, fetched_at=fetched,
            observation=f"{subject} historical BTS sample ({period}, {row['flights']} flights): {stats}.",
            data={"dataset": "BTS", "source_file": "travel_agent/data/processed/bts_routes.json",
                  "temporal_scope": "historical", "origin": origin, "destination": destination,
                  "basis": period, "flights": row["flights"], "dep_del15": row.get("dep_del15"),
                  "arr_del15": row.get("arr_del15"), "cancel_rate": row.get("cancel_rate")},
        ))
    return hits


def _itinerary_route(query: str, terms: set[str], goal: dict) -> tuple[str, str]:
    origin = (goal.get("origin_airport") or "").strip().upper()
    destination = (goal.get("destination_airport") or "").strip().upper()
    if not all(re.fullmatch("[A-Z]{3}", code) for code in (origin, destination)) or origin == destination:
        raise ValueError(_NEED_ENDPOINTS)
    # A partial request can identify either endpoint, but cannot reverse the trip,
    # introduce a different airport, or leave two unordered endpoints to guess at.
    hints = {word for word in terms - _ROUTE_WORDS - _MONTHS - {"from", "to"} if not word.isdigit()}
    if len(hints) > 1 or not hints <= {origin.lower(), destination.lower()}:
        raise ValueError(_NEED_ENDPOINTS)
    # A role marker disambiguates airport codes that also name months ("from JAN").
    for code in terms - _ROUTE_WORDS:
        if not re.fullmatch("[a-z]{3}", code):
            continue
        as_origin = rf"\bfrom\s+{code}\b|\b{code}\s*(?:{_ARROW}|\bto\b)"
        as_destination = rf"(?:{_ARROW}|\bto\s+)\s*{code}\b"
        if ((code.upper() != origin and re.search(as_origin, query, re.I))
                or (code.upper() != destination and re.search(as_destination, query, re.I))):
            raise ValueError(_NEED_ENDPOINTS)
    return origin, destination


def search_airport_route_reference(query: str, tool_context: ToolContext | None = None) -> dict:
    """Look up an airport profile or an exact BTS year-month missing from get_route_ontime_history.

    For routine itinerary statistics, use get_route_ontime_history first. If both tools returned
    the same monthly sample, cite only its existing bts: ID. Examples: 'EWR timezone', 'JFK to SFO 2022-12'.
    Returns up to three cited airport profiles or monthly BTS samples (newest matching month first).
    Incomplete BTS queries may use the current trip's direction. If it is ambiguous,
    the tool requests both endpoints. A successful empty result means no matching local record.
    """
    fetched = (replay.demo_now() or datetime.now(timezone.utc)).isoformat()
    try:
        query = re.sub(r"\bto\s+([a-z]{3})\s+from\s+([a-z]{3})\b", r"from \2 to \1", query, flags=re.I)
        match = _ROUTE.search(query)
        if match and any(code.casefold() in _STOP | _ROUTE_WORDS for code in match.groups()):
            match = None
        if not match:
            pair = _CODE_PAIR.match(query)
            if pair and all(airports.get(code) for code in pair.groups()):
                match = pair
        terms = _words(query)
        hits = []
        if match:
            origin, destination = (code.upper() for code in match.groups())
            for code in (origin, destination):
                if airports.get(code) is None:
                    raise ValueError(f"Unknown airport code {code}. Use a known IATA code for each endpoint.")
            _validate_route_date(query)
            hits = _route_hits(_words(query[:match.start()] + " " + query[match.end():]) - {"from", "to"},
                               (origin, destination), fetched)
        elif terms:
            hits = _airport_hits(terms, fetched)
            if not hits and terms & _ROUTE_WORDS:
                _validate_route_date(query)
                goal = tool_context.state.get("trip_goal") if tool_context is not None else None
                route = _itinerary_route(query, terms, goal or {})
                hits = _route_hits(terms - {"from", "to"}, route, fetched)
    except (OSError, ValueError) as exc:
        return ToolResult(source=SOURCE, ok=False, error=str(exc)).to_dict()
    return ToolResult(source=SOURCE, ok=True, evidence=hits).to_dict()
