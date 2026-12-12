"""Explore whether first-round NHL draft picks have stronger career results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "nhldraft.csv"
OUTPUT_DIR = PROJECT_DIR / "results" / "draft_analysis"
TABLE_DIR = OUTPUT_DIR / "tables"
GRAPH_DIR = OUTPUT_DIR / "graphs"
REPORT_DIR = OUTPUT_DIR / "reports"
MIN_DRAFT_YEAR = 1980
MATURE_COHORT_END = 2010
TARGET = "point_shares"
NUMERIC_PREDICTORS = ["overall_pick", "age", "year"]
CATEGORICAL_PREDICTORS = ["position", "nationality"]


def main() -> None:
	data = pd.read_csv(DATA_FILE)
	data["year"] = pd.to_numeric(data["year"], errors="coerce")
	data["overall_pick"] = pd.to_numeric(data["overall_pick"], errors="coerce")
	data["age"] = pd.to_numeric(data["age"], errors="coerce")

	for column in ["point_shares", "games_played", "goalie_games_played"]:
		data[column] = pd.to_numeric(data[column], errors="coerce")

	# Goalies use different career statistics, so exclude them from this skater analysis.
	goalie_count = data["position"].eq("G").sum()
	data = data.loc[data["position"].ne("G")].copy()

	# Analyze only skaters with recorded NHL appearances. Blank stats for the
	# remaining players should not be interpreted as career performance.
	data["games_played"] = pd.to_numeric(data["games_played"], errors="coerce")
	no_game_count = data["games_played"].isna().sum() + data["games_played"].eq(0).sum()
	data = data.loc[data["games_played"].gt(0)].copy()
	# Missing point shares are not usable observations for this career-performance
	# analysis. Zero point shares remain valid observations.
	data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
	data = data.loc[data[TARGET].notna()].copy()
	data = data.loc[data["year"].between(MIN_DRAFT_YEAR, MATURE_COHORT_END)].copy()
	for column in ["goals", "assists", "plus_minus"]:
		data[column] = pd.to_numeric(data[column], errors="coerce")
	data["points"] = pd.to_numeric(data["points"], errors="coerce")
	if data["points"].isna().all():
		data["points"] = data["goals"] + data["assists"]
	data["to_year"] = pd.to_numeric(data["to_year"], errors="coerce")
	data["career_seasons"] = np.maximum(data["to_year"] - data["year"] + 1, 1)
	data["points_per_season"] = data["points"] / data["career_seasons"]
	for column in ["goals", "assists", "plus_minus"]:
		data[f"{column}_per_season"] = data[column] / data["career_seasons"]
	data["point_share_group"] = np.select(
		[
			data[TARGET] < 2,
			data[TARGET] < 12,
		],
		[
			"Under 2",
			"2 to under 12",
		],
		default="12 and above",
	)
	data["teams_in_draft"] = np.select(
		[
			data["year"] >= 2000,
			data["year"] >= 1999,
			data["year"] >= 1998,
			data["year"] >= 1993,
			data["year"] >= 1992,
			data["year"] >= 1991,
		],
		[30, 28, 27, 26, 24, 22],
		default=21,
	)
	data["draft_size"] = data.groupby("year")["overall_pick"].transform("max")
	data["pick_priority"] = 1 + 99 * (data["overall_pick"] - 1) / (
		data["draft_size"] - 1
	)
	team_counts_by_year = data.groupby("year")["teams_in_draft"].first()
	data["round1"] = np.where(
		data["overall_pick"] <= data["teams_in_draft"], "First round", "Later rounds"
	)

	for column in ["position", "nationality"]:
		data[column] = data[column].fillna("Unknown").astype(str)

	data["high_performance"] = (
		data[TARGET] >= data[TARGET].quantile(0.90)
	).astype(int)
	for directory in [OUTPUT_DIR, TABLE_DIR, GRAPH_DIR, REPORT_DIR]:
		directory.mkdir(parents=True, exist_ok=True)

	# Put the response first, followed by its explanatory variables.
	export_columns = [
		TARGET,
		"overall_pick",
		"pick_priority",
		"round1",
		"age",
		"year",
		"position",
		"nationality",
		"high_performance",
		"goals",
		"assists",
		"plus_minus",
		"goals_per_season",
		"assists_per_season",
		"plus_minus_per_season",
		"points",
		"points_per_season",
		"career_seasons",
		"point_share_group",
	]
	data[export_columns].to_csv(TABLE_DIR / "analysis_data.csv", index=False)

	point_share_stats = ["goals", "assists", "plus_minus", "points"]
	group_columns = [
		"id",
		"player",
		TARGET,
		"overall_pick",
		"games_played",
		*point_share_stats,
	]
	for group_name, filename in [
		("Under 2", "point_shares_under_2.csv"),
		("2 to under 12", "point_shares_2_to_under_12.csv"),
		("12 and above", "point_shares_12_and_above.csv"),
	]:
		data.loc[
			data["point_share_group"].eq(group_name),
			group_columns,
		].sort_values(TARGET).to_csv(TABLE_DIR / filename, index=False, float_format="%.3f")

	point_share_comparison = (
		data.groupby("point_share_group", observed=True)[point_share_stats]
		.mean()
		.reset_index()
		.rename(columns={
			"goals": "mean_goals",
			"assists": "mean_assists",
			"plus_minus": "mean_plus_minus",
			"points": "mean_points",
		})
	)
	point_share_comparison.insert(1, "players", point_share_comparison["point_share_group"].map(
		data.groupby("point_share_group", observed=True).size()
	))
	group_order = ["Under 2", "2 to under 12", "12 and above"]
	point_share_comparison["group_order"] = pd.Categorical(
		point_share_comparison["point_share_group"],
		categories=group_order,
		ordered=True,
	)
	point_share_comparison = (
		point_share_comparison.sort_values("group_order")
		.drop(columns="group_order")
	)
	all_players_mean = data[point_share_stats].mean()
	point_share_comparison = pd.concat(
		[
			point_share_comparison,
			pd.DataFrame([{
				"point_share_group": "All players",
				"players": len(data),
				**{
					f"mean_{column}": all_players_mean[column]
					for column in point_share_stats
				},
			}]),
		],
		ignore_index=True,
	)
	point_share_comparison.to_csv(
		TABLE_DIR / "point_share_group_comparison.csv",
		index=False,
		float_format="%.3f",
	)

	point_share_season_stats = [
		"goals_per_season",
		"assists_per_season",
		"plus_minus_per_season",
		"points_per_season",
	]
	point_share_season_comparison = (
		data.groupby("point_share_group", observed=True)[point_share_season_stats]
		.mean()
		.reset_index()
		.rename(columns={
			"goals_per_season": "mean_goals_per_season",
			"assists_per_season": "mean_assists_per_season",
			"plus_minus_per_season": "mean_plus_minus_per_season",
			"points_per_season": "mean_points_per_season",
		})
	)
	point_share_season_comparison.insert(
		1,
		"players",
		point_share_season_comparison["point_share_group"].map(
			data.groupby("point_share_group", observed=True).size()
		),
	)
	point_share_season_comparison["group_order"] = pd.Categorical(
		point_share_season_comparison["point_share_group"],
		categories=group_order,
		ordered=True,
	)
	point_share_season_comparison = (
		point_share_season_comparison.sort_values("group_order")
		.drop(columns="group_order")
	)
	all_players_season_mean = data[point_share_season_stats].mean()
	point_share_season_comparison = pd.concat(
		[
			point_share_season_comparison,
			pd.DataFrame([{
				"point_share_group": "All players",
				"players": len(data),
				**{
					f"mean_{column}": all_players_season_mean[column]
					for column in point_share_season_stats
				},
			}]),
		],
		ignore_index=True,
	)
	point_share_season_comparison.to_csv(
		TABLE_DIR / "point_share_group_comparison_per_season.csv",
		index=False,
		float_format="%.3f",
	)

	point_share_std = (
		data.groupby("point_share_group", observed=True)[point_share_stats]
		.std()
		.reset_index()
		.rename(columns={
			"goals": "std_goals",
			"assists": "std_assists",
			"plus_minus": "std_plus_minus",
			"points": "std_points",
		})
	)
	point_share_std.insert(1, "players", point_share_std["point_share_group"].map(
		data.groupby("point_share_group", observed=True).size()
	))
	point_share_std["group_order"] = pd.Categorical(
		point_share_std["point_share_group"],
		categories=group_order,
		ordered=True,
	)
	point_share_std = point_share_std.sort_values("group_order").drop(columns="group_order")
	point_share_std = pd.concat(
		[
			point_share_std,
			pd.DataFrame([{
				"point_share_group": "All players",
				"players": len(data),
				**{
					f"std_{column}": data[column].std()
					for column in point_share_stats
				},
			}]),
		],
		ignore_index=True,
	)
	point_share_std.to_csv(
		TABLE_DIR / "point_share_group_standard_deviation.csv",
		index=False,
		float_format="%.3f",
	)

	point_share_season_std = (
		data.groupby("point_share_group", observed=True)[point_share_season_stats]
		.std()
		.reset_index()
		.rename(columns={
			"goals_per_season": "std_goals_per_season",
			"assists_per_season": "std_assists_per_season",
			"plus_minus_per_season": "std_plus_minus_per_season",
			"points_per_season": "std_points_per_season",
		})
	)
	point_share_season_std.insert(
		1,
		"players",
		point_share_season_std["point_share_group"].map(
			data.groupby("point_share_group", observed=True).size()
		),
	)
	point_share_season_std["group_order"] = pd.Categorical(
		point_share_season_std["point_share_group"],
		categories=group_order,
		ordered=True,
	)
	point_share_season_std = (
		point_share_season_std.sort_values("group_order").drop(columns="group_order")
	)
	point_share_season_std = pd.concat(
		[
			point_share_season_std,
			pd.DataFrame([{
				"point_share_group": "All players",
				"players": len(data),
				**{
					f"std_{column}": data[column].std()
					for column in point_share_season_stats
				},
			}]),
		],
		ignore_index=True,
	)
	point_share_season_std.to_csv(
		TABLE_DIR / "point_share_group_standard_deviation_per_season.csv",
		index=False,
		float_format="%.3f",
	)

	for group_name, filename in [
		("Under 2", "point_shares_under_2_per_season.csv"),
		("2 to under 12", "point_shares_2_to_under_12_per_season.csv"),
		("12 and above", "point_shares_12_and_above_per_season.csv"),
	]:
		data.loc[
			data["point_share_group"].eq(group_name),
			[
				"id",
				"player",
				TARGET,
				"year",
				"to_year",
				"career_seasons",
				"goals_per_season",
				"assists_per_season",
				"plus_minus_per_season",
				"points_per_season",
			],
		].sort_values(TARGET).to_csv(
			TABLE_DIR / filename,
			index=False,
			float_format="%.3f",
		)

	comparison_metrics = [
		("mean_goals", "Mean goals", "#247a78"),
		("mean_assists", "Mean assists", "#b44b35"),
		("mean_plus_minus", "Mean plus/minus", "#e2a04a"),
		("mean_points", "Mean points", "#6c5ce7"),
	]
	chart_groups = [*group_order, "All players"]
	chart_colors = ["#247a78", "#b44b35", "#e2a04a", "#6c5ce7"]
	figure, axes = plt.subplots(1, 4, figsize=(16, 4))
	for axis, (column, title, color) in zip(axes, comparison_metrics):
		group_means = point_share_comparison.set_index("point_share_group").loc[chart_groups, column]
		bars = axis.bar(chart_groups, group_means, color=chart_colors)
		axis.bar_label(
			bars,
			labels=[f"{value:.3f}" for value in group_means],
			padding=4,
		)
		axis.set(
			title=title,
			ylabel="Career mean",
		)
		axis.tick_params(axis="x", rotation=15)
		axis.margins(y=0.20)
	figure.suptitle("Career statistics by career point-share group", fontsize=14)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "point_share_group_comparison.png", dpi=160)
	plt.close(figure)

	season_comparison_metrics = [
		("mean_goals_per_season", "Mean goals per season", "#247a78"),
		("mean_assists_per_season", "Mean assists per season", "#b44b35"),
		("mean_plus_minus_per_season", "Mean plus/minus per season", "#e2a04a"),
		("mean_points_per_season", "Mean points per season", "#6c5ce7"),
	]
	figure, axes = plt.subplots(1, 4, figsize=(16, 4))
	for axis, (column, title, color) in zip(axes, season_comparison_metrics):
		group_means = point_share_season_comparison.set_index("point_share_group").loc[
			chart_groups, column
		]
		bars = axis.bar(chart_groups, group_means, color=chart_colors)
		axis.bar_label(
			bars,
			labels=[f"{value:.3f}" for value in group_means],
			padding=4,
		)
		axis.set(title=title, ylabel="Career mean per season")
		axis.tick_params(axis="x", rotation=15)
		axis.margins(y=0.20)
	figure.suptitle("Per-season career statistics by point-share group", fontsize=14)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "point_share_group_comparison_per_season.png", dpi=160)
	plt.close(figure)

	std_metrics = [
		("std_goals", "Goals standard deviation", "#247a78"),
		("std_assists", "Assists standard deviation", "#b44b35"),
		("std_plus_minus", "Plus/minus standard deviation", "#e2a04a"),
		("std_points", "Points standard deviation", "#6c5ce7"),
	]
	figure, axes = plt.subplots(1, 4, figsize=(16, 4))
	for axis, (column, title, color) in zip(axes, std_metrics):
		group_std = point_share_std.set_index("point_share_group").loc[chart_groups, column]
		bars = axis.bar(chart_groups, group_std, color=chart_colors)
		axis.bar_label(
			bars,
			labels=[f"{value:.3f}" for value in group_std],
			padding=4,
		)
		axis.set(title=title, ylabel="Career standard deviation")
		axis.tick_params(axis="x", rotation=15)
		axis.margins(y=0.20)
	figure.suptitle("Career statistics standard deviation by point-share group", fontsize=14)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "point_share_group_standard_deviation.png", dpi=160)
	plt.close(figure)

	std_season_metrics = [
		("std_goals_per_season", "Goals per-season standard deviation", "#247a78"),
		("std_assists_per_season", "Assists per-season standard deviation", "#b44b35"),
		("std_plus_minus_per_season", "Plus/minus per-season standard deviation", "#e2a04a"),
		("std_points_per_season", "Points per-season standard deviation", "#6c5ce7"),
	]
	figure, axes = plt.subplots(1, 4, figsize=(16, 4))
	for axis, (column, title, color) in zip(axes, std_season_metrics):
		group_std = point_share_season_std.set_index("point_share_group").loc[
			chart_groups, column
		]
		bars = axis.bar(chart_groups, group_std, color=chart_colors)
		axis.bar_label(
			bars,
			labels=[f"{value:.3f}" for value in group_std],
			padding=4,
		)
		axis.set(title=title, ylabel="Per-season standard deviation")
		axis.tick_params(axis="x", rotation=15)
		axis.margins(y=0.20)
	figure.suptitle("Per-season statistics standard deviation by point-share group", fontsize=14)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "point_share_group_standard_deviation_per_season.png", dpi=160)
	plt.close(figure)

	numeric_columns = [TARGET, *NUMERIC_PREDICTORS, "pick_priority"]
	summary = data[numeric_columns].agg(
		["count", "mean", "std", "min", "median", "max"]
	).T
	quantiles = data[numeric_columns].quantile([0.25, 0.75]).T
	summary["q1"] = quantiles[0.25]
	summary["q3"] = quantiles[0.75]
	summary["iqr"] = summary["q3"] - summary["q1"]
	summary["lower_fence"] = summary["q1"] - 1.5 * summary["iqr"]
	summary["upper_fence"] = summary["q3"] + 1.5 * summary["iqr"]
	summary = summary[
		[
			"count",
			"mean",
			"std",
			"min",
			"q1",
			"median",
			"q3",
			"max",
			"iqr",
			"lower_fence",
			"upper_fence",
		]
	]
	summary.to_csv(TABLE_DIR / "numeric_summary.csv", float_format="%.3f")

	category_tables = []
	for column in CATEGORICAL_PREDICTORS:
		table = (
			data.groupby(column, observed=True)
			.agg(
				players=(TARGET, "size"),
				mean_point_shares=(TARGET, "mean"),
				high_performance_rate=("high_performance", "mean"),
			)
			.reset_index()
			.rename(columns={column: "category"})
		)
		table.insert(0, "variable", column)
		category_tables.append(table)
	pd.concat(category_tables, ignore_index=True).to_csv(
		TABLE_DIR / "category_summary.csv", index=False, float_format="%.4f"
	)

	# Each numeric variable gets a histogram and boxplot; each predictor gets
	# a scatterplot with its least-squares line and simple-regression R-squared.
	figure, axes = plt.subplots(len(numeric_columns), 2, figsize=(12, 3 * len(numeric_columns)))
	for row, column in enumerate(numeric_columns):
		values = data[column].dropna()
		axes[row, 0].hist(values, bins=30, color="#247a78", edgecolor="white")
		axes[row, 0].set_title(f"{column}: histogram")
		axes[row, 0].set_xlabel(column)
		axes[row, 1].boxplot(values, orientation="horizontal", patch_artist=True,
							 boxprops={"facecolor": "#e2a04a"})
		axes[row, 1].set_title(f"{column}: boxplot")
		axes[row, 1].set_xlabel(column)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "numeric_distributions.png", dpi=160)
	plt.close(figure)

	simple_r_squared = {}
	for predictor in [*NUMERIC_PREDICTORS, "pick_priority"]:
		plot_data = data[[predictor, TARGET]].dropna()
		x = plot_data[predictor].to_numpy(dtype=float)
		y = plot_data[TARGET].to_numpy(dtype=float)
		model = LinearRegression().fit(x.reshape(-1, 1), y)
		r_squared = model.score(x.reshape(-1, 1), y)
		correlation = float(np.corrcoef(x, y)[0, 1])
		simple_r_squared[predictor] = r_squared

		figure, axis = plt.subplots(figsize=(8, 5))
		axis.scatter(x, y, alpha=0.14, s=7, color="#247a78", edgecolors="none")
		line_x = np.linspace(x.min(), x.max(), 200)
		axis.plot(line_x, model.predict(line_x.reshape(-1, 1)), color="#b44b35", linewidth=2)
		predictor_label = (
			"draft pick rank" if predictor == "pick_priority" else predictor
		)
		axis.set(
			title=(
				f"Career point shares vs. {predictor_label} "
				f"(Pearson r = {correlation:.3f}; R^2 = {r_squared:.3f})"
			),
			xlabel=(
				"Draft pick rank (1 = earliest pick; 100 = latest pick)"
				if predictor == "pick_priority"
				else predictor
			),
			ylabel="Career point shares",
		)
		if predictor == "pick_priority":
			axis.set_xlim(1, 100)
			axis.set_xticks([1, 20, 40, 60, 80, 100])
		figure.tight_layout()
		figure.savefig(GRAPH_DIR / f"scatter_{predictor}.png", dpi=160)
		plt.close(figure)

	# Plot top-decile rates for common categories, combining the rest.
	for column in ["position", "nationality"]:
		rates = data.groupby(column, observed=True)["high_performance"].agg(["mean", "size"])
		common = rates.nlargest(12, "size").copy()
		other = rates.loc[~rates.index.isin(common.index)]
		if not other.empty:
			common.loc["Other"] = [
				data.loc[data[column].isin(other.index), "high_performance"].mean(),
				other["size"].sum(),
			]
		common = common.sort_values("mean")
		figure, axis = plt.subplots(figsize=(8, max(4, 0.35 * len(common))))
		axis.barh(common.index.astype(str), common["mean"] * 100, color="#247a78")
		axis.set(title=f"High-performance rate by {column}", xlabel="High-performance players (%)")
		figure.tight_layout()
		figure.savefig(GRAPH_DIR / f"category_{column}.png", dpi=160)
		plt.close(figure)

	round_summary = data.groupby("round1")["high_performance"].agg(["mean", "size"])
	round_order = ["First round", "Later rounds"]
	figure, axis = plt.subplots(figsize=(7, 4))
	bars = axis.bar(
		round_order,
		[round_summary.loc[group, "mean"] * 100 for group in round_order],
		color=["#b44b35", "#247a78"],
	)
	axis.bar_label(
		bars,
		labels=[
			f"{round_summary.loc[group, 'mean']:.1%} (n={int(round_summary.loc[group, 'size']):,})"
			for group in round_order
		],
		padding=4,
	)
	axis.set(
		title="High-performance rate: first round vs. later rounds",
		ylabel="Players in top 10% of career point shares",
		ylim=(0, max(round_summary["mean"]) * 120),
	)
	figure.tight_layout()
	figure.savefig(GRAPH_DIR / "round1_success_rate.png", dpi=160)
	plt.close(figure)

	# Logistic regression estimates the adjusted first-round association with
	# top-decile performance across all eligible draft picks.
	features = ["age", "year", "round1", *CATEGORICAL_PREDICTORS]
	numeric_features = ["age", "year"]
	categorical_features = ["round1", *CATEGORICAL_PREDICTORS]
	preprocessing = ColumnTransformer(
		[
			(
				"numeric",
				Pipeline(
					[
						("impute", SimpleImputer(strategy="median")),
						("scale", StandardScaler()),
					]
				),
				numeric_features,
			),
			(
				"categorical",
				Pipeline(
					[
						("impute", SimpleImputer(strategy="most_frequent")),
						("encode", OneHotEncoder(handle_unknown="ignore")),
					]
				),
				categorical_features,
			),
		]
	)
	logistic = Pipeline(
		[
			("preprocess", preprocessing),
			("model", LogisticRegression(max_iter=2000)),
		]
	)
	logistic.fit(data[features], data["high_performance"])
	probabilities = logistic.predict_proba(data[features])[:, 1]
	logistic_auc = roc_auc_score(data["high_performance"], probabilities)
	feature_names = logistic.named_steps["preprocess"].get_feature_names_out()
	coefficients = logistic.named_steps["model"].coef_[0]
	first_round_index = list(feature_names).index("categorical__round1_First round")
	first_round_odds_ratio = float(np.exp(coefficients[first_round_index]))

	linear_features = [*NUMERIC_PREDICTORS, *["position", "nationality"]]
	linear_preprocessing = ColumnTransformer(
		[
			("numeric", SimpleImputer(strategy="median"), NUMERIC_PREDICTORS),
			("categorical", OneHotEncoder(handle_unknown="ignore"), ["position", "nationality"]),
		]
	)
	linear_model = Pipeline(
		[("preprocess", linear_preprocessing), ("model", LinearRegression())]
	)
	linear_model.fit(data[linear_features], data[TARGET])
	multiple_r_squared = linear_model.score(data[linear_features], data[TARGET])

	high_threshold = data[TARGET].quantile(0.90)
	with (REPORT_DIR / "analysis_report.txt").open("w", encoding="utf-8") as report:
		report.write("NHL draft pick career-statistics comparison\n")
		report.write("=====================================\n")
		report.write(f"Draft picks analyzed: {len(data):,} (draft years {MIN_DRAFT_YEAR}-{MATURE_COHORT_END})\n")
		report.write(f"Goalie records excluded: {int(goalie_count):,}\n")
		report.write(f"Skaters with no NHL games excluded: {int(no_game_count):,}\n")
		report.write(f"High-performance threshold: point shares >= {high_threshold:.2f} (top decile across all included picks)\n")
		report.write("This is a relative statistical benchmark, not a formal superstar label.\n")
		report.write("First round is defined using NHL team counts for each draft year, not distinct pick owners.\n")
		report.write(
			f"The expansion-adjusted first-round cutoff ranged from {int(team_counts_by_year.min())} to "
			f"{int(team_counts_by_year.max())} teams.\n\n"
		)
		report.write("Career statistics by career point-share group:\n")
		for _, row in point_share_comparison.iterrows():
			report.write(
				f"  {row['point_share_group']}: {int(row['players']):,} players; "
				f"mean goals {row['mean_goals']:.3f}; "
				f"mean assists {row['mean_assists']:.3f}; "
				f"mean plus/minus {row['mean_plus_minus']:.3f}\n"
			)
		report.write("Top-decile performance by draft round:\n")
		for draft_round in round_order:
			row = round_summary.loc[draft_round]
			report.write(
				f"  {draft_round}: {int(row['size']):,} players; "
				f"{row['mean']:.1%} high-performance\n"
			)
		report.write(
			f"\nAdjusted first-round odds ratio (logistic regression): "
			f"{first_round_odds_ratio:.3f}\n"
		)
		report.write(f"Logistic model in-sample ROC AUC: {logistic_auc:.3f}\n")
		report.write(f"Multiple linear model in-sample R-squared: {multiple_r_squared:.3f}\n")
		report.write("\nSimple linear-model R-squared by numeric predictor:\n")
		for predictor, r_squared in simple_r_squared.items():
			report.write(f"  {predictor}: {r_squared:.3f}\n")
		report.write("\nPoint shares summarize career contribution; they are not adjusted for position or career length.\n")
		report.write(f"Drafts after {MATURE_COHORT_END} are excluded because those players have not had comparable time to build career totals.\n")

	print(f"Analyzed {len(data):,} non-goalie draft picks from {MIN_DRAFT_YEAR}-{MATURE_COHORT_END}.")
	print(f"Excluded {int(goalie_count):,} goalie records.")
	print(f"Excluded {int(no_game_count):,} skaters with no NHL games.")
	print(f"High-performance threshold: point shares >= {high_threshold:.2f} (top decile overall).")
	for _, row in point_share_comparison.iterrows():
		print(
			f"{row['point_share_group']}: {int(row['players']):,} players; "
			f"mean goals {row['mean_goals']:.3f}; "
			f"mean assists {row['mean_assists']:.3f}; "
			f"mean plus/minus {row['mean_plus_minus']:.3f}."
		)
	for draft_round in round_order:
		row = round_summary.loc[draft_round]
		print(f"{draft_round}: {int(row['size']):,} players; {row['mean']:.1%} high-performance.")
	print(f"Adjusted first-round odds ratio: {first_round_odds_ratio:.3f}.")
	print(f"Logistic model in-sample ROC AUC: {logistic_auc:.3f}.")
	print(f"Multiple-model R-squared: {multiple_r_squared:.3f}.")
	print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
	main()
