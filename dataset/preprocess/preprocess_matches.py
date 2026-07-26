
#!/usr/bin/env python3
"""Convert the League of Legends participant-level XLSX into one row per complete match.

The script uses only information available before a match begins:
- player rank and ranked record
- summoner level
- champion selection
- champion mastery
- assigned team and role

It deliberately excludes kills, deaths, assists, gold, damage, vision, objectives,
items, duration, and all final_* columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import zipfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import xml.etree.ElementTree as ET

XML_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REQUIRED_ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
ROLE_OUTPUT_NAMES = {
    "TOP": "top",
    "JUNGLE": "jungle",
    "MIDDLE": "middle",
    "BOTTOM": "bottom",
    "UTILITY": "support",
}
TEAM_OUTPUT_NAMES = {100: "team1", 200: "team2"}

TIER_BASE = {
    "IRON": 0,
    "BRONZE": 4,
    "SILVER": 8,
    "GOLD": 12,
    "PLATINUM": 16,
    "EMERALD": 20,
    "DIAMOND": 24,
    "MASTER": 28,
    "GRANDMASTER": 29,
    "CHALLENGER": 30,
}
DIVISION_OFFSET = {"IV": 0, "III": 1, "II": 2, "I": 3}

PLAYER_NUMERIC_FEATURES = (
    "summoner_level",
    "solo_lp",
    "solo_wins",
    "solo_losses",
    "win_rate",
    "rank_score",
    "champion_mastery_level",
    "champion_mastery_points",
)


def column_index(cell_reference: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_reference)
    if not letters:
        raise ValueError(f"Invalid cell reference: {cell_reference}")
    value = 0
    for character in letters.group(1):
        value = value * 26 + ord(character) - 64
    return value - 1


def normalize_game_id(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        number = Decimal(text)
        if number == number.to_integral_value():
            return format(number.to_integral_value(), "f")
    except InvalidOperation:
        pass
    return text


def to_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def to_int(value: object) -> int | None:
    number = to_float(value)
    if number is None:
        return None
    return int(number)


def to_bool_int(value: object) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "win"}:
        return 1
    if text in {"0", "false", "no", "loss"}:
        return 0
    return None


def rank_score(tier: object, division: object) -> float | None:
    tier_text = "" if tier is None else str(tier).strip().upper()
    division_text = "" if division is None else str(division).strip().upper()

    if not tier_text or tier_text in {"UNRANKED", "NONE", "NAN"}:
        return None
    if tier_text not in TIER_BASE:
        return None

    base = TIER_BASE[tier_text]
    if tier_text in {"MASTER", "GRANDMASTER", "CHALLENGER"}:
        return float(base)
    offset = DIVISION_OFFSET.get(division_text)
    return None if offset is None else float(base + offset)


def safe_win_rate(wins: float | None, losses: float | None) -> float | None:
    if wins is None or losses is None:
        return None
    games = wins + losses
    return None if games <= 0 else wins / games


def load_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    values: list[str] = []
    with archive.open("xl/sharedStrings.xml") as stream:
        for _, element in ET.iterparse(stream, events=("end",)):
            if element.tag == XML_NS + "si":
                values.append("".join((node.text or "") for node in element.iter(XML_NS + "t")))
                element.clear()
    return values


def iter_xlsx_rows(path: Path):
    with zipfile.ZipFile(path) as archive:
        shared_strings = load_shared_strings(archive)

        with archive.open("xl/worksheets/sheet1.xml") as stream:
            headers: list[str] | None = None

            for _, row_element in ET.iterparse(stream, events=("end",)):
                if row_element.tag != XML_NS + "row":
                    continue

                cells: dict[int, object] = {}
                for cell in row_element.findall(XML_NS + "c"):
                    index = column_index(cell.attrib.get("r", "A1"))
                    cell_type = cell.attrib.get("t")
                    value_node = cell.find(XML_NS + "v")
                    value: object = None if value_node is None else value_node.text

                    if cell_type == "s" and value is not None:
                        value = shared_strings[int(value)]
                    elif cell_type == "inlineStr":
                        text_node = cell.find(".//" + XML_NS + "t")
                        value = "" if text_node is None else text_node.text

                    cells[index] = value

                if cells:
                    width = max(cells) + 1
                    row = [cells.get(index) for index in range(width)]

                    if headers is None:
                        headers = ["" if value is None else str(value) for value in row]
                    else:
                        if len(row) < len(headers):
                            row.extend([None] * (len(headers) - len(row)))
                        yield dict(zip(headers, row))

                row_element.clear()


def player_record(row: dict[str, object]) -> dict[str, object]:
    wins = to_float(row.get("solo_wins"))
    losses = to_float(row.get("solo_losses"))

    return {
        "champion_id": to_int(row.get("champion_id")),
        "champion_name": None if row.get("champion_name") is None else str(row.get("champion_name")).strip(),
        "summoner_level": to_float(row.get("summoner_level")),
        "solo_tier": None if row.get("solo_tier") is None else str(row.get("solo_tier")).strip().upper(),
        "solo_rank": None if row.get("solo_rank") is None else str(row.get("solo_rank")).strip().upper(),
        "solo_lp": to_float(row.get("solo_lp")),
        "solo_wins": wins,
        "solo_losses": losses,
        "win_rate": safe_win_rate(wins, losses),
        "rank_score": rank_score(row.get("solo_tier"), row.get("solo_rank")),
        "champion_mastery_level": to_float(row.get("champion_mastery_level")),
        "champion_mastery_points": to_float(row.get("champion_mastery_points")),
        "win": to_bool_int(row.get("win")),
    }


def mean(values: list[float | None]) -> float | None:
    cleaned = [value for value in values if value is not None]
    return None if not cleaned else statistics.fmean(cleaned)


def minimum(values: list[float | None]) -> float | None:
    cleaned = [value for value in values if value is not None]
    return None if not cleaned else min(cleaned)


def maximum(values: list[float | None]) -> float | None:
    cleaned = [value for value in values if value is not None]
    return None if not cleaned else max(cleaned)


def standard_deviation(values: list[float | None]) -> float | None:
    cleaned = [value for value in values if value is not None]
    return None if len(cleaned) < 2 else statistics.pstdev(cleaned)


def subtract(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def build_match_row(game_id: str, grouped_rows: list[dict[str, object]]) -> dict[str, object]:
    teams: dict[int, dict[str, dict[str, object]]] = {100: {}, 200: {}}

    for source_row in grouped_rows:
        team_id = to_int(source_row.get("team_id"))
        role = "" if source_row.get("team_position") is None else str(source_row.get("team_position")).strip().upper()
        teams[team_id][role] = player_record(source_row)

    output: dict[str, object] = {"game_id": game_id}

    for team_id, team_label in TEAM_OUTPUT_NAMES.items():
        for role in REQUIRED_ROLES:
            role_label = ROLE_OUTPUT_NAMES[role]
            player = teams[team_id][role]
            prefix = f"{team_label}_{role_label}"

            output[f"{prefix}_champion_id"] = player["champion_id"]
            output[f"{prefix}_champion_name"] = player["champion_name"]
            output[f"{prefix}_summoner_level"] = player["summoner_level"]
            output[f"{prefix}_solo_tier"] = player["solo_tier"]
            output[f"{prefix}_solo_rank"] = player["solo_rank"]
            output[f"{prefix}_solo_lp"] = player["solo_lp"]
            output[f"{prefix}_solo_wins"] = player["solo_wins"]
            output[f"{prefix}_solo_losses"] = player["solo_losses"]
            output[f"{prefix}_win_rate"] = player["win_rate"]
            output[f"{prefix}_rank_score"] = player["rank_score"]
            output[f"{prefix}_champion_mastery_level"] = player["champion_mastery_level"]
            output[f"{prefix}_champion_mastery_points"] = player["champion_mastery_points"]

    # Role-to-role comparison features: Team 1 minus Team 2.
    for role in REQUIRED_ROLES:
        role_label = ROLE_OUTPUT_NAMES[role]
        team1_player = teams[100][role]
        team2_player = teams[200][role]
        for feature in PLAYER_NUMERIC_FEATURES:
            output[f"{role_label}_{feature}_difference"] = subtract(
                team1_player[feature], team2_player[feature]
            )

    # Team summary and team-average difference features.
    for feature in PLAYER_NUMERIC_FEATURES:
        team_summaries: dict[int, dict[str, float | None]] = {}
        for team_id, team_label in TEAM_OUTPUT_NAMES.items():
            values = [teams[team_id][role][feature] for role in REQUIRED_ROLES]
            summaries = {
                "mean": mean(values),
                "min": minimum(values),
                "max": maximum(values),
                "std": standard_deviation(values),
            }
            team_summaries[team_id] = summaries
            for summary_name, summary_value in summaries.items():
                output[f"{team_label}_{feature}_{summary_name}"] = summary_value

        output[f"team_{feature}_mean_difference"] = subtract(
            team_summaries[100]["mean"], team_summaries[200]["mean"]
        )

    output["team1_win"] = teams[100]["TOP"]["win"]
    return output


def preprocess(input_path: Path, output_path: Path, audit_path: Path) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = {}
    participant_rows = 0

    for row in iter_xlsx_rows(input_path):
        participant_rows += 1
        game_id = normalize_game_id(row.get("game_id"))
        if not game_id:
            continue
        grouped.setdefault(game_id, []).append(row)

    audit = Counter()
    valid_rows: list[dict[str, object]] = []

    for game_id, rows in grouped.items():
        if len(rows) != 10:
            audit["removed_not_exactly_10_players"] += 1
            continue

        team_counts = Counter(to_int(row.get("team_id")) for row in rows)
        if team_counts != Counter({100: 5, 200: 5}):
            audit["removed_invalid_team_counts"] += 1
            continue

        role_problem = False
        for team_id in (100, 200):
            roles = [
                "" if row.get("team_position") is None else str(row.get("team_position")).strip().upper()
                for row in rows
                if to_int(row.get("team_id")) == team_id
            ]
            if Counter(roles) != Counter(REQUIRED_ROLES):
                role_problem = True
                break
        if role_problem:
            audit["removed_invalid_or_missing_roles"] += 1
            continue

        team1_outcomes = {to_bool_int(row.get("win")) for row in rows if to_int(row.get("team_id")) == 100}
        team2_outcomes = {to_bool_int(row.get("win")) for row in rows if to_int(row.get("team_id")) == 200}
        if (
            len(team1_outcomes) != 1
            or len(team2_outcomes) != 1
            or None in team1_outcomes
            or None in team2_outcomes
            or next(iter(team1_outcomes)) == next(iter(team2_outcomes))
        ):
            audit["removed_inconsistent_outcomes"] += 1
            continue

        valid_rows.append(build_match_row(game_id, rows))

    if not valid_rows:
        raise RuntimeError("No valid complete matches remained after preprocessing.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(valid_rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(valid_rows)

    total_matches = len(grouped)
    result = {
        "input_file": str(input_path),
        "participant_rows": participant_rows,
        "unique_game_ids": total_matches,
        "valid_complete_matches": len(valid_rows),
        "removed_matches": total_matches - len(valid_rows),
        "removal_reasons": dict(audit),
        "output_columns": len(fieldnames),
        "output_file": str(output_path),
        "notes": [
            "Each output row represents one complete match.",
            "Team 1 is team_id 100 and Team 2 is team_id 200.",
            "Only pre-match features are included.",
            "champion_mastery_tokensEarned is excluded.",
            "Missing optional player statistics remain blank for later model imputation.",
        ],
    }

    with audit_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_xlsx", type=Path)
    parser.add_argument("--output", type=Path, default=Path("processed_matches.csv"))
    parser.add_argument("--audit", type=Path, default=Path("preprocessing_audit.json"))
    args = parser.parse_args()

    result = preprocess(args.input_xlsx, args.output, args.audit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
