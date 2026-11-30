"""Flight & Airport specialist for observed status, forecasts and route history."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models import BaseLlm
from google.adk.tools.tool_context import ToolContext

from travel_agent.agents.perceive import filter_tool_result
from travel_agent.agents.specialists import guarded_callbacks, parse_agent_result
from travel_agent.schemas import ToolResult
from travel_agent.tools import live
from travel_agent.tools.reference import search_airport_route_reference


_NYC_DEPARTURES = {"JFK", "EWR", "LGA"}
_GAP_PREFIX = "temp:flight_airport_gap:"


def _departure_goal(goal: dict, airport: str) -> dict | None:
    origin = goal["origin_airport"]
    if airport == origin:
        return goal
    if origin in _NYC_DEPARTURES and airport in _NYC_DEPARTURES and airport != goal["destination_airport"]:
        return {**goal, "origin_airport": airport}
    return None


def _airport_result(provider: Callable[[str], dict], source: str, airport: str, ctx: ToolContext) -> dict:
    goal = ctx.state["trip_goal"]
    code = airport.strip().upper()
    candidate = goal if code == goal["destination_airport"] else _departure_goal(goal, code)
    if candidate is None:
        return ToolResult(source, ok=False, error=f"{code} is outside the planned route and departure options").to_dict()
    result = filter_tool_result(provider(code), candidate)
    if result["ok"]:
        evidence = result["evidence"]
        if source == "faa_nas" and not any(
            item["subject"] == code and item["data"].get("affects_commercial") is not False
            for item in evidence
        ):
            result["coverage_gap"] = f"{code} FAA: no status evidence for trip window"
        if source == "aviation_wx" and not any(item["id"].endswith(":metar") for item in evidence):
            result["coverage_gap"] = f"{code} METAR: no observation for trip window"
    # Separate keys survive parallel calls. A successful retry replaces its own gap.
    if result["ok"] or result.get("coverage_gap"):
        ctx.state[f"{_GAP_PREFIX}{code}:{source}"] = result.get("coverage_gap")
    return result


def _duplicate_bts_citations(store: dict) -> dict[str, str]:
    """Map a returned reference ID to its primary ID only for the same recorded sample."""
    duplicates = {}
    for eid, record in store.items():
        if not eid.startswith("bts:") or not record.get("tool_ok"):
            continue
        evidence = record["evidence"]
        data = evidence["data"]
        ref_id = f"ref:bts:{evidence['subject']}-{data.get('basis')}"
        reference = store.get(ref_id)
        if reference and reference.get("tool_ok"):
            ref_data = reference["evidence"]["data"]
            if all(data.get(k) == ref_data.get(k) for k in
                   ("origin", "destination", "basis", "flights", "dep_del15", "arr_del15", "cancel_rate")):
                duplicates[ref_id] = eid
    return duplicates


def _finalize_result(callback_context: CallbackContext) -> None:
    """Preserve tool gaps and cite the primary ID for a duplicated BTS sample."""
    state = callback_context.state
    gaps = [state[key] for key in state if key.startswith(_GAP_PREFIX) and state[key]]
    duplicates = _duplicate_bts_citations(state.get("evidence_store", {}))
    if not gaps and not duplicates:
        return
    result = parse_agent_result(state.get("result_flight_airport"), "flight_airport")
    if not gaps and not any(eid in duplicates for claim in result["claims"] for eid in claim["evidence_ids"]):
        return
    for claim in result["claims"]:
        claim.pop("agent")  # M2 adds this grouping field when it reads the Claim contract.
        ids = claim["evidence_ids"]
        if any(eid in duplicates for eid in ids):
            claim["evidence_ids"] = list(dict.fromkeys(duplicates.get(eid, eid) for eid in ids))
    gaps.extend(result.get("unavailable", []))
    if "error" in result:
        gaps.append(result["error"])  # Keep the parser diagnostic visible with the tool gaps.
    result["unavailable"] = list(dict.fromkeys(gaps))
    state["result_flight_airport"] = json.dumps(result)


def _instruction(ctx: ReadonlyContext) -> str:
    trip = ctx.state["trip_goal"]
    task = next(task for task in ctx.state["plan"] if task["agent"] == "flight_airport")
    return (
        f"You are the Flight & Airport specialist for {trip['origin_airport']} to "
        f"{trip['destination_airport']} on {trip['departure_date']} ({trip.get('departure_window', 'whole_day')}). "
        f"Your assigned task is: {task['goal']}\n"
        "Use get_airport_delays and get_aviation_weather at both endpoints and "
        "get_route_ontime_history for the departure airport. Quote snapshot status as of "
        "as_of_local. FAA averages describe the program at that time; its continued operation "
        "at departure or arrival is unknown without a validity interval. For METAR use the "
        "station observation time. Use TAF only for its stated forecast period. "
        "Report any tool coverage_gap in unavailable. An empty FAA result means the "
        "status for the trip window is unknown. Only report no active FAA program when "
        "an applicable FAA record explicitly says so. "
        "For BTS report the directional route, actual basis (year-month or annual average), "
        "sample size and observed rates as historical context. Do not predict a flight's outcome. "
        "For a requested NYC departure comparison, check JFK, EWR and LGA separately to "
        "the same destination and for the same month. Cite each airport's own FAA or aviation "
        "record and each directional route's own BTS record. Distinguish annual from monthly "
        "samples. Report any missing BTS route and month explicitly under unavailable; "
        "do not assign it a zero rate, assume no flights or rank it using another route's data. "
        "Use get_route_ontime_history first for routine itinerary BTS statistics. Use "
        "search_airport_route_reference for airport profiles and for a specific YYYY-MM "
        "sample the primary tool does not cover. If both return the same directional "
        "year-month sample, cite only the existing bts: ID. For a reference-only sample "
        "cite its ref:bts: ID. Identify the dataset; include the sample "
        "month and size for BTS. If nothing matches, disclose the reference gap. Reference "
        "and historical records cannot establish current delays or the absence of delays. "
        "Return AgentResult JSON with agent=flight_airport, claims, and boolean needs_human. "
        "Each claim is a JSON object with exactly these keys: \"text\", \"evidence_ids\" (a list of "
        "evidence ids copied exactly from the tool results), \"confidence\" (\"low\", \"medium\" or "
        "\"high\") and \"risk\" (\"low\", \"moderate\", \"high\", or null for factual observations). "
        "Example claim: {\"text\": \"LGA has a ground delay program averaging 50 min.\", "
        "\"evidence_ids\": [\"faa_nas:LGA:GDP:0\"], \"confidence\": \"high\", \"risk\": \"moderate\"}. "
        "Label simulated results as mock. If a source "
        "is unavailable, name the tool, route or airport and reason in the optional unavailable "
        "list. Preserve supported claims and set needs_human if the decision lacks essential evidence."
    )


def build_flight_airport_agent(
    model: str | BaseLlm = "gemini-3.5-flash-lite",
    *,
    faa_tool: Callable[[str], dict] = live.get_faa_airport_status,
    aviation_tool: Callable[[str], dict] = live.get_aviation_weather,
    history_tool: Callable[[str, str, int], dict] = live.get_route_ontime_history,
) -> LlmAgent:
    """Inject data providers below the same Perceive and M1 callbacks used in production."""
    def get_airport_delays(airport: str, tool_context: ToolContext) -> dict:
        """Check FAA status at an itinerary airport."""
        return _airport_result(faa_tool, "faa_nas", airport, tool_context)

    def get_aviation_weather(airport: str, tool_context: ToolContext) -> dict:
        """Check observed METAR and applicable TAF periods at an itinerary airport."""
        return _airport_result(aviation_tool, "aviation_wx", airport, tool_context)

    def get_route_ontime_history(origin_airport: str, tool_context: ToolContext) -> dict:
        """Primary tool for routine BTS history to the trip destination in the departure month.

        Cite its bts: ID if reference search also returned the same sample. Use reference
        search for airport profiles or a requested YYYY-MM outside the returned basis.
        """
        origin = origin_airport.strip().upper()
        goal = _departure_goal(tool_context.state["trip_goal"], origin)
        if goal is None:
            return ToolResult("bts", ok=False, error=f"{origin} is outside the planned departure options").to_dict()
        month = date.fromisoformat(goal["departure_date"]).month
        result = history_tool(origin, goal["destination_airport"], month)
        return filter_tool_result(result, goal)

    return LlmAgent(
        name="flight_airport",
        model=model,
        instruction=_instruction,
        tools=[get_airport_delays, get_aviation_weather, get_route_ontime_history,
               search_airport_route_reference],
        output_key="result_flight_airport",
        after_agent_callback=_finalize_result,
        **guarded_callbacks(),
    )
