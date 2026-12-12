"""Project the 2026 NHL draft from junior production and historical pick outcomes."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
HISTORICAL_FILE = DATA_DIR / "nhldraft.csv"
PROJECTION_FILE = DATA_DIR / "2026_nhl_draft_full_class_stats.csv"
OUTPUT_DIR = PROJECT_DIR / "results" / "draft_analysis"
TABLE_DIR = OUTPUT_DIR / "tables"
GRAPH_DIR = OUTPUT_DIR / "graphs"
REPORT_DIR = OUTPUT_DIR / "reports"


def main() -> None:
	historical = pd.read_csv(HISTORICAL_FILE)
	projection = pd.read_csv(PROJECTION_FILE, encoding="utf-8-sig")

	NHL_TEAMS_IN_DRAFT = 32
	DRAFT_ROUNDS = 7
	expected_full_draft_picks = NHL_TEAMS_IN_DRAFT * DRAFT_ROUNDS
	if len(projection) != expected_full_draft_picks:
		print(
			f"Warning: {len(projection)} draft-class rows provided; "
			f"a 32-team, seven-round draft has {expected_full_draft_picks} selections."
		)

	for column in [
		"year",
		"overall_pick",
		"age",
		"games_played",
		"goals",
		"assists",
		"plus_minus",
		"points",
		"point_shares",
	]:
		historical[column] = pd.to_numeric(historical[column], errors="coerce")

	historical = historical.loc[
		historical["position"].ne("G")
		& historical["games_played"].gt(0)
		& historical["year"].between(1980, 2010)
		& historical["overall_pick"].notna()
		& historical["point_shares"].notna()
	].copy()

	# The supplied 2026 pick number is an imperfect prior; historical NHL results
	# calibrate how strongly that prior is expected to predict career production.
	pick_model = LinearRegression()
	pick_model.fit(
		historical[["overall_pick"]],
		historical["point_shares"],
	)
	historical["expected_point_shares_by_pick"] = pick_model.predict(
		historical[["overall_pick"]]
	)
	correlation = historical[["overall_pick", "point_shares"]].corr().iloc[0, 1]

	for column in [
		"overall_pick",
		"games_played",
		"goals",
		"assists",
		"plus_minus",
		"points",
	]:
		projection[column] = pd.to_numeric(projection[column], errors="coerce")

	projection["goals_per_game"] = projection["goals"] / projection["games_played"]
	projection["assists_per_game"] = projection["assists"] / projection["games_played"]
	projection["points_per_game"] = projection["points"] / projection["games_played"]

	# League effects are intentionally not normalized away: elite junior
	# production is judged within its source league, and missing values are
	# excluded from percentile calculations.
	for column in ["goals_per_game", "assists_per_game", "points_per_game"]:
		projection[f"{column}_percentile"] = (
			projection.groupby("league")[column]
			.rank(pct=True, na_option="keep")
			.fillna(projection[column].rank(pct=True))
		)

	projection["historical_pick_score"] = (
		1
		- (
			projection["overall_pick"].clip(
				lower=historical["overall_pick"].min(),
				upper=historical["overall_pick"].max(),
			)
			- historical["overall_pick"].min()
		)
		/ (
			historical["overall_pick"].max()
			- historical["overall_pick"].min()
		)
	)

	production_score = (
		0.50 * projection["points_per_game_percentile"].fillna(0)
		+ 0.30 * projection["goals_per_game_percentile"].fillna(0)
		+ 0.20 * projection["assists_per_game_percentile"].fillna(0)
	)
	projection["model_score"] = (
		0.55 * production_score
		+ 0.45 * projection["historical_pick_score"]
	)

	projection["predicted_career_point_shares"] = pick_model.predict(
		projection[["overall_pick"]].clip(
			upper=historical["overall_pick"].max(),
		)
	)
	projection = projection.sort_values(
		["model_score", "overall_pick", "player"],
		ascending=[False, True, True],
	).copy()
	projection["predicted_rank"] = np.arange(1, len(projection) + 1)
	projection["rank_change_vs_source"] = (
		projection["overall_pick"] - projection["predicted_rank"]
	)

	OUTPUT_DIR.mkdir(exist_ok=True)
	for directory in [TABLE_DIR, GRAPH_DIR, REPORT_DIR]:
		directory.mkdir(parents=True, exist_ok=True)
	output_columns = [
		"predicted_rank",
		"overall_pick",
		"rank_change_vs_source",
		"player",
		"drafted_by",
		"position",
		"league",
		"games_played",
		"goals",
		"assists",
		"points",
		"points_per_game",
		"model_score",
		"predicted_career_point_shares",
		"stats_status",
	]
	projection[output_columns].to_csv(
		TABLE_DIR / "2026_draft_prediction.csv",
		index=False,
		float_format="%.3f",
	)

	figure, axes = plt.subplots(1, 2, figsize=(14, 5))
	axes[0].scatter(
		projection["overall_pick"],
		projection["predicted_rank"],
		s=projection["model_score"] * 80 + 20,
		alpha=0.65,
		color="#247a78",
		edgecolor="white",
	)
	limit = max(projection["overall_pick"].max(), len(projection))
	axes[0].plot([1, limit], [1, limit], linestyle="--", color="#b44b35")
	axes[0].set(
		title="Source rank vs. model rank",
		xlabel="Source draft pick",
		ylabel="Predicted draft rank",
	)

	axes[1].scatter(
		projection["points_per_game"],
		projection["predicted_rank"],
		s=45,
		alpha=0.65,
		color="#e2a04a",
		edgecolor="white",
	)
	axes[1].invert_yaxis()
	axes[1].set(
		title="Junior points per game vs. predicted rank",
		xlabel="Junior points per game",
		ylabel="Predicted draft rank",
	)

	figure.suptitle("Model-based projection of the 2026 NHL draft", fontsize=14)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "2026_draft_prediction.png", dpi=160)
	plt.close(figure)

	with (REPORT_DIR / "2026_draft_prediction_report.txt").open(
		"w",
		encoding="utf-8",
	) as report:
		report.write("2026 NHL Draft Projection\n")
		report.write("=========================\n")
		report.write(f"Players projected: {len(projection):,}\n")
		report.write(
			f"Draft format assumed: {NHL_TEAMS_IN_DRAFT} teams x {DRAFT_ROUNDS} rounds "
			f"= {expected_full_draft_picks} selections.\n"
		)
		report.write(
			f"Historical career model correlation (draft pick vs. point shares): "
			f"{correlation:.3f}\n"
		)
		report.write(
			"Model score = 55% junior production percentile + 45% historical pick prior.\n"
		)
		report.write(
			"Junior production percentile is based on points/game (50%), goals/game "
			"(30%), and assists/game (20%), ranked within each junior league.\n"
		)
		report.write(
			"Care should be taken interpreting projected career point shares: this model "
			"does not use junior scouting data in its historical fit.\n\n"
		)
		report.write("Complete model projections:\n")
		for row in projection.itertuples():
			report.write(
				f"{row.predicted_rank:2d}. {row.player} "
				f"(source pick {int(row.overall_pick)}; {row.drafted_by}; "
				f"score {row.model_score:.3f})\n"
			)

	print(f"Projected {len(projection):,} players for the 2026 draft.")
	print(
		f"Results saved to {TABLE_DIR / '2026_draft_prediction.csv'} and "
		f"{GRAPH_DIR / '2026_draft_prediction.png'}."
	)


if __name__ == "__main__":
	main()
