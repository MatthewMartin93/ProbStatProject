"""Create graphs of NHL skaters' rookie-season statistics."""

from datetime import date
import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "nhldraft.csv"
OUTPUT_DIR = PROJECT_DIR / "results" / "rookie_years"
GRAPH_DIR = OUTPUT_DIR / "graphs"
TABLE_DIR = OUTPUT_DIR / "tables"
NHL_STATS_URL = "https://api.nhle.com/stats/rest/en/skater/summary"
FIRST_NHL_SEASON = 1917
MIN_GAMES_PLAYED = 10
STAT_COLUMNS = ["goals", "assists", "plus_minus", "points"]


def normalize_name(name: str) -> str:
	ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
	return re.sub(r"[^a-z0-9]", "", ascii_name.casefold())


def current_season_start_year() -> int:
	today = date.today()
	return today.year if today.month >= 10 else today.year - 1


def fetch_season_stats(session: requests.Session, season_id: int) -> list[dict]:
	response = session.get(
		NHL_STATS_URL,
		params={
			"isAggregate": "false",
			"isGame": "false",
			"limit": -1,
			"cayenneExp": f"seasonId={season_id}",
		},
		timeout=30,
	)
	response.raise_for_status()
	payload = response.json()
	records = payload["data"]
	if payload["total"] != len(records):
		raise RuntimeError(
			f"Incomplete NHL API response for season {season_id}: "
			f"received {len(records)} of {payload['total']} records."
		)
	return records


def load_rookie_stats() -> pd.DataFrame:
	latest_season = current_season_start_year()
	records = []
	with requests.Session() as session:
		for start_year in range(FIRST_NHL_SEASON, latest_season + 1):
			season_id = start_year * 10000 + start_year + 1
			season_records = fetch_season_stats(session, season_id)
			records.extend(
				{
					"player_id": record["playerId"],
					"player": record["skaterFullName"],
					"name_key": normalize_name(record["skaterFullName"]),
					"season_id": record["seasonId"],
					"games_played": record["gamesPlayed"],
					"goals": record["goals"],
					"assists": record["assists"],
					"plus_minus": record["plusMinus"],
					"points": record["points"],
				}
				for record in season_records
				if record.get("skaterFullName")
			)

	all_seasons = pd.DataFrame(records)
	if all_seasons.empty:
		raise RuntimeError("The NHL Stats API returned no skater season records.")
	all_seasons["games_played"] = pd.to_numeric(
		all_seasons["games_played"], errors="coerce"
	)
	for column in STAT_COLUMNS:
		all_seasons[column] = pd.to_numeric(all_seasons[column], errors="coerce")

	rookies = (
		all_seasons.sort_values(["player_id", "season_id"])
		.drop_duplicates("player_id", keep="first")
		.copy()
	)
	rookies["rookie_season"] = (
		rookies["season_id"].floordiv(10000).astype(str)
		+ "-"
		+ (rookies["season_id"].floordiv(10000) + 1).astype(str)
	)
	return rookies


def match_drafted_players(draft_data: pd.DataFrame, rookies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
	rookies_by_name = {
		name_key: group.reset_index(drop=True)
		for name_key, group in rookies.groupby("name_key")
	}
	matches = []
	unmatched = []
	for _, player in draft_data.iterrows():
		name_key = normalize_name(player["player"])
		candidates = rookies_by_name.get(name_key)
		if candidates is None:
			unmatched.append({**player.to_dict(), "match_status": "no NHL name match"})
			continue

		if len(candidates) > 1:
			candidates = candidates.copy()
			candidates["draft_year_distance"] = (
				candidates["season_id"].floordiv(10000) - int(player["year"])
			).abs()
			closest_distance = candidates["draft_year_distance"].min()
			closest = candidates.loc[
				candidates["draft_year_distance"].eq(closest_distance)
			]
			if len(closest) != 1:
				unmatched.append(
					{**player.to_dict(), "match_status": "ambiguous NHL name match"}
				)
				continue
			rookie = closest.iloc[0]
		else:
			rookie = candidates.iloc[0]

		matches.append(
			{
				"id": player["id"],
				"draft_year": player["year"],
				"draft_pick": player["overall_pick"],
				"player": player["player"],
				"position": player["position"],
				"player_id": rookie["player_id"],
				"rookie_season": rookie["rookie_season"],
				"games_played": rookie["games_played"],
				**{column: rookie[column] for column in STAT_COLUMNS},
			}
		)

	return pd.DataFrame(matches), pd.DataFrame(unmatched)


def make_graphs(data: pd.DataFrame) -> None:
	colors = ["#247a78", "#b44b35", "#e2a04a", "#6c5ce7"]
	figure, axes = plt.subplots(2, 2, figsize=(12, 9))
	for axis, column, color in zip(axes.flat, STAT_COLUMNS, colors):
		axis.scatter(
			data["games_played"],
			data[column],
			alpha=0.25,
			s=14,
			color=color,
			edgecolors="none",
		)
		axis.set(
			title=column.replace("_", " ").title(),
			xlabel="Games played in rookie season",
			ylabel=column.replace("_", " ").title(),
		)
		axis.grid(alpha=0.2)
	figure.suptitle(
		f"Rookie-season statistics vs. games played (at least {MIN_GAMES_PLAYED} games; "
		f"n={len(data):,})",
		fontsize=14,
	)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "rookie_stats_scatter.png", dpi=160)
	plt.close(figure)

	figure, axes = plt.subplots(2, 2, figsize=(12, 9))
	for axis, column, color in zip(axes.flat, STAT_COLUMNS, colors):
		axis.hist(data[column].dropna(), bins=30, color=color, edgecolor="white")
		axis.set(
			title=f"Rookie-season {column.replace('_', ' ')}",
			xlabel=column.replace("_", " ").title(),
			ylabel="Players",
		)
		axis.grid(axis="y", alpha=0.2)
	figure.suptitle(
		f"Rookie-season statistic distributions (at least {MIN_GAMES_PLAYED} games; "
		f"n={len(data):,})",
		fontsize=14,
	)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "rookie_stats_distributions.png", dpi=160)
	plt.close(figure)


def main() -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	GRAPH_DIR.mkdir(parents=True, exist_ok=True)
	TABLE_DIR.mkdir(parents=True, exist_ok=True)

	draft_data = pd.read_csv(DATA_FILE, dtype={"year": "Int64"})
	draft_data = draft_data.loc[draft_data["position"].ne("G")].copy()
	rookie_stats = load_rookie_stats()
	matched_players, unmatched_players = match_drafted_players(draft_data, rookie_stats)
	if matched_players.empty:
		raise RuntimeError("No drafted skaters could be matched to NHL rookie seasons.")

	matched_players["games_played"] = pd.to_numeric(
		matched_players["games_played"], errors="coerce"
	)
	under_threshold = matched_players["games_played"].lt(MIN_GAMES_PLAYED).sum()
	eligible_players = matched_players.loc[
		matched_players["games_played"].ge(MIN_GAMES_PLAYED)
	].copy()
	if eligible_players.empty:
		raise RuntimeError(
			f"No matched players recorded at least {MIN_GAMES_PLAYED} games in their rookie season."
		)

	eligible_players.to_csv(
		TABLE_DIR / "rookie_season_stats_10_plus_games.csv", index=False
	)
	unmatched_players.to_csv(TABLE_DIR / "unmatched_draft_players.csv", index=False)
	make_graphs(eligible_players)

	print(f"Matched drafted skaters: {len(matched_players):,}")
	print(f"Excluded for fewer than {MIN_GAMES_PLAYED} rookie-season games: {under_threshold:,}")
	print(f"Included in graphs: {len(eligible_players):,}")
	print(f"Unmatched or ambiguous drafted skaters: {len(unmatched_players):,}")
	print(f"Graphs and tables saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
	main()
