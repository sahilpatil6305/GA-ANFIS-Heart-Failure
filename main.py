"""Cross-validated GA-ANFIS heart failure diagnostics pipeline."""

from __future__ import annotations

import argparse
import itertools
import pickle
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

from src.anfis_engine import ANFISEngine
from src.data_loader import load_feature_frame, scale_train_validation
from src.genetic_algorithm import GAConfig, GeneticAlgorithm
from src.utils import (
    configure_logging,
    create_run_dir,
    extract_rules,
    save_confusion_matrices_plot,
    save_confusion_matrix_plot,
    save_convergence_plot,
    save_json,
    save_multi_roc_curve_plot,
    save_roc_curve_plot,
    save_rule_vs_accuracy_plot,
)

TOP_FEATURES = ["ejection_fraction", "serum_creatinine", "age", "time"]


@dataclass(frozen=True)
class SearchConfig:
    """Hyperparameters searched for GA-ANFIS."""

    n_rules: int
    mutation_probability: float
    sparsity_penalty: float


def find_optimal_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Finds the ROC threshold maximizing Youden's J statistic.

    Args:
        y_true: Ground-truth binary labels.
        probabilities: Predicted class-one probabilities.

    Returns:
        Threshold, false-positive rates, and true-positive rates.
    """
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    finite = np.isfinite(thresholds)
    j_scores = tpr[finite] - fpr[finite]
    best_index = int(np.argmax(j_scores))
    return float(thresholds[finite][best_index]), fpr, tpr


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray, threshold: float | None = None) -> dict:
    """Computes classification metrics from probabilities.

    Args:
        y_true: Ground-truth binary labels.
        probabilities: Predicted class-one probabilities.
        threshold: Optional decision threshold. Uses Youden's J if omitted.

    Returns:
        Classification metrics and plotting arrays.
    """
    probabilities = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    if threshold is None:
        threshold, fpr, tpr = find_optimal_threshold(y_true, probabilities)
    else:
        fpr, tpr, _ = roc_curve(y_true, probabilities)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, probabilities))),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "threshold": float(threshold),
        "confusion_matrix": matrix.tolist(),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


def summarize_fold_metrics(fold_metrics: list[dict]) -> dict:
    """Computes mean and std for cross-validation metrics.

    Args:
        fold_metrics: Per-fold metric dictionaries.

    Returns:
        Summary dictionary with mean/std values.
    """
    summary = {}
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "rmse", "active_rules", "false_negatives", "false_positives"]:
        values = np.array([fold[metric] for fold in fold_metrics], dtype=float)
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return summary


def fit_probability_calibrator(train_probabilities: np.ndarray, y_train: np.ndarray) -> IsotonicRegression:
    """Fits an isotonic probability calibrator on training-fold outputs only.

    Args:
        train_probabilities: Uncalibrated training probabilities.
        y_train: Training labels.

    Returns:
        Fitted isotonic regression calibrator.
    """
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(train_probabilities, y_train)
    return calibrator


def train_ga_anfis_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    feature_names: list[str],
    search_config: SearchConfig,
    args: argparse.Namespace,
    fold_seed: int,
    logger,
) -> dict:
    """Trains one GA-ANFIS model on a single CV fold.

    Args:
        x_train: Scaled training features.
        y_train: Training labels.
        x_validation: Scaled validation features.
        y_validation: Validation labels.
        feature_names: Feature names.
        search_config: GA-ANFIS hyperparameters for this fold.
        args: Runtime arguments.
        fold_seed: Deterministic fold seed.
        logger: Logger for traceability.

    Returns:
        Fold outputs including metrics, model, and probabilities.
    """
    engine = ANFISEngine(n_features=len(feature_names), n_rules=search_config.n_rules)
    ga = GeneticAlgorithm(
        engine,
        GAConfig(
            population_size=args.population,
            generations=args.generations,
            mutation_probability=search_config.mutation_probability,
            mask_mutation_probability=min(search_config.mutation_probability * 2.2, 0.35),
            complexity_penalty=search_config.sparsity_penalty,
            random_state=fold_seed,
        ),
    )
    chromosome, history = ga.evolve(x_train, y_train, logger)
    chromosome = engine.fit_consequents_least_squares(chromosome, x_train, y_train)

    train_probabilities = engine.predict_proba(x_train, chromosome)
    calibrator = fit_probability_calibrator(train_probabilities, y_train)
    validation_probabilities = calibrator.transform(engine.predict_proba(x_validation, chromosome))
    metrics = evaluate_predictions(y_validation, validation_probabilities)
    metrics["active_rules"] = engine.active_rule_count(chromosome)
    metrics["n_rules_encoded"] = search_config.n_rules
    metrics["feature_names"] = feature_names

    return {
        "engine": engine,
        "chromosome": chromosome,
        "calibrator": calibrator,
        "history": history,
        "probabilities": validation_probabilities,
        "metrics": metrics,
    }


def make_search_space(args: argparse.Namespace) -> list[SearchConfig]:
    """Builds deterministic random-search candidates.

    Args:
        args: Runtime arguments.

    Returns:
        Search configurations sampled from the required grid.
    """
    grid = [
        SearchConfig(n_rules=rules, mutation_probability=mutation, sparsity_penalty=penalty)
        for rules, mutation, penalty in itertools.product(
            [20, 22, 24],
            args.mutation_rates,
            args.sparsity_penalties,
        )
    ]
    rng = np.random.default_rng(args.seed)
    if args.search_trials >= len(grid):
        return grid
    selected = rng.choice(len(grid), size=args.search_trials, replace=False)
    return [grid[index] for index in selected]


def cross_validate_ga_anfis(
    x_frame,
    y_series,
    feature_names: list[str],
    args: argparse.Namespace,
    logger,
) -> tuple[dict, list[dict], list[dict], dict]:
    """Runs hyperparameter search using stratified K-fold CV.

    Args:
        x_frame: Unscaled engineered features.
        y_series: Target labels.
        feature_names: Feature names.
        args: Runtime arguments.
        logger: Logger for traceability.

    Returns:
        Best result, all search summaries, fold details, and out-of-fold probabilities.
    """
    search_space = make_search_space(args)
    all_summaries = []
    best_result = None
    best_score = -np.inf

    for config_index, search_config in enumerate(search_space, start=1):
        logger.info("GA-ANFIS search %d/%d config=%s", config_index, len(search_space), asdict(search_config))
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        fold_metrics = []
        fold_details = []
        oof_probabilities = np.zeros(len(y_series), dtype=float)

        for fold_index, (train_index, validation_index) in enumerate(splitter.split(x_frame, y_series), start=1):
            x_train, x_validation, _ = scale_train_validation(
                x_frame.iloc[train_index],
                x_frame.iloc[validation_index],
            )
            y_train = y_series.iloc[train_index].to_numpy()
            y_validation = y_series.iloc[validation_index].to_numpy()
            logger.info("config=%d fold=%d/%d", config_index, fold_index, args.folds)
            fold_output = train_ga_anfis_fold(
                x_train,
                y_train,
                x_validation,
                y_validation,
                feature_names,
                search_config,
                args,
                args.seed + (config_index * 100) + fold_index,
                logger,
            )
            fold_metrics.append(fold_output["metrics"])
            fold_details.append(fold_output)
            oof_probabilities[validation_index] = fold_output["probabilities"]

        summary = summarize_fold_metrics(fold_metrics)
        summary.update(asdict(search_config))
        all_summaries.append(summary)
        score = summary["roc_auc_mean"] + summary["recall_mean"] + (0.25 * summary["f1_mean"]) - (0.01 * summary["active_rules_mean"])
        if score > best_score:
            best_score = score
            best_result = {
                "config": search_config,
                "summary": summary,
                "fold_metrics": fold_metrics,
                "fold_details": fold_details,
                "oof_probabilities": oof_probabilities,
            }

    assert best_result is not None
    return best_result, all_summaries, best_result["fold_details"], {"GA-ANFIS": best_result["oof_probabilities"]}


def baseline_models(random_state: int) -> dict:
    """Creates baseline classifiers for identical CV evaluation.

    Args:
        random_state: Reproducible seed.

    Returns:
        Mapping of model names to estimators.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
        "SVM RBF": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        ),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
        )
    return models


def cross_validate_baselines(x_frame, y_series, args: argparse.Namespace, logger) -> tuple[list[dict], dict]:
    """Evaluates baseline models under the same stratified CV protocol.

    Args:
        x_frame: Unscaled engineered features.
        y_series: Target labels.
        args: Runtime arguments.
        logger: Logger for traceability.

    Returns:
        Summary rows and out-of-fold probabilities.
    """
    summaries = []
    oof_by_model = {}
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    for model_name, model in baseline_models(args.seed).items():
        logger.info("Baseline CV model=%s", model_name)
        fold_metrics = []
        oof_probabilities = np.zeros(len(y_series), dtype=float)
        for fold_index, (train_index, validation_index) in enumerate(splitter.split(x_frame, y_series), start=1):
            x_train, x_validation, _ = scale_train_validation(
                x_frame.iloc[train_index],
                x_frame.iloc[validation_index],
            )
            y_train = y_series.iloc[train_index].to_numpy()
            y_validation = y_series.iloc[validation_index].to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x_train, y_train)
            probabilities = model.predict_proba(x_validation)[:, 1]
            oof_probabilities[validation_index] = probabilities
            fold_metrics.append(evaluate_predictions(y_validation, probabilities))
        summary = summarize_fold_metrics([{**metric, "active_rules": np.nan} for metric in fold_metrics])
        summary["model"] = model_name
        summaries.append(summary)
        oof_by_model[model_name] = oof_probabilities

    if XGBClassifier is None:
        logger.warning("xgboost is not installed; XGBoost baseline omitted.")
    return summaries, oof_by_model


def cross_validate_hybrid_ensemble(
    x_frame,
    y_series,
    feature_names: list[str],
    args: argparse.Namespace,
    logger,
) -> tuple[dict, list[dict], dict]:
    """Runs GA-ANFIS CV and blends fold predictions with a Random Forest."""
    best_ga, search_summaries, fold_details, ga_oof = cross_validate_ga_anfis(
        x_frame,
        y_series,
        feature_names,
        args,
        logger,
    )

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    hybrid_probabilities = np.zeros(len(y_series), dtype=float)
    rf_probabilities = np.zeros(len(y_series), dtype=float)
    hybrid_fold_metrics = []

    for fold_index, ((train_index, validation_index), ga_fold) in enumerate(zip(splitter.split(x_frame, y_series), fold_details), start=1):
        x_train, x_validation, _ = scale_train_validation(
            x_frame.iloc[train_index],
            x_frame.iloc[validation_index],
        )
        y_train = y_series.iloc[train_index].to_numpy()
        y_validation = y_series.iloc[validation_index].to_numpy()

        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=args.seed + fold_index,
        )
        rf.fit(x_train, y_train)
        fold_rf_probabilities = rf.predict_proba(x_validation)[:, 1]
        fold_hybrid_probabilities = (0.6 * ga_fold["probabilities"]) + (0.4 * fold_rf_probabilities)

        rf_probabilities[validation_index] = fold_rf_probabilities
        hybrid_probabilities[validation_index] = fold_hybrid_probabilities

        metrics = evaluate_predictions(y_validation, fold_hybrid_probabilities)
        metrics["active_rules"] = ga_fold["metrics"]["active_rules"]
        hybrid_fold_metrics.append(metrics)

    hybrid_summary = summarize_fold_metrics(hybrid_fold_metrics)
    hybrid_summary["model"] = "GA-ANFIS + RF Hybrid"
    hybrid_summary["interpretability"] = "Medium"

    oof_by_model = {
        **ga_oof,
        "GA-ANFIS + RF Hybrid": hybrid_probabilities,
    }
    return best_ga, search_summaries, [hybrid_summary], oof_by_model


def format_cv_table(rows: list[dict]) -> str:
    """Formats cross-validation summary rows.

    Args:
        rows: Model summary rows.

    Returns:
        Markdown-compatible table.
    """
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "FN", "Rules", "Interpretability"]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in rows:
        rules = "N/A" if np.isnan(row.get("active_rules_mean", np.nan)) else f"{row['active_rules_mean']:.1f}"
        lines.append(
            " | ".join(
                [
                    row["model"],
                    f"{row['accuracy_mean']:.3f} +/- {row['accuracy_std']:.3f}",
                    f"{row['precision_mean']:.3f} +/- {row['precision_std']:.3f}",
                    f"{row['recall_mean']:.3f} +/- {row['recall_std']:.3f}",
                    f"{row['f1_mean']:.3f} +/- {row['f1_std']:.3f}",
                    f"{row['roc_auc_mean']:.3f} +/- {row['roc_auc_std']:.3f}",
                    f"{row['false_negatives_mean']:.1f}",
                    rules,
                    row["interpretability"],
                ]
            )
        )
    return "\n".join(lines)


def save_oof_analysis(oof_by_model: dict, y: np.ndarray, run_dir: Path) -> dict:
    """Saves ROC curves and confusion matrices from out-of-fold predictions.

    Args:
        oof_by_model: Mapping of model names to OOF probabilities.
        y: Full target vector.
        run_dir: Artifact directory.

    Returns:
        Metrics by model from OOF predictions.
    """
    curves = {}
    matrices = {}
    metrics_by_model = {}
    for model_name, probabilities in oof_by_model.items():
        metrics = evaluate_predictions(y, probabilities)
        metrics_by_model[model_name] = metrics
        curves[model_name] = {
            "fpr": metrics["fpr"],
            "tpr": metrics["tpr"],
            "auc": metrics["roc_auc"],
        }
        matrices[model_name] = np.array(metrics["confusion_matrix"])
    save_multi_roc_curve_plot(curves, run_dir / "roc_curves_all_models.png")
    save_confusion_matrices_plot(matrices, run_dir / "confusion_matrices_all_models.png")
    return metrics_by_model


def train_final_interpretable_model(x_frame, y_series, feature_names: list[str], config: SearchConfig, args, logger):
    """Fits a final interpretable model on all data for rule extraction only.

    Args:
        x_frame: Unscaled engineered features.
        y_series: Target labels.
        feature_names: Feature names.
        config: Selected GA-ANFIS configuration.
        args: Runtime arguments.
        logger: Logger.

    Returns:
        Engine, chromosome, scaler, calibrator, and convergence history.
    """
    x_scaled, _, scaler = scale_train_validation(x_frame, x_frame)
    y = y_series.to_numpy()
    engine = ANFISEngine(n_features=len(feature_names), n_rules=config.n_rules)
    ga = GeneticAlgorithm(
        engine,
        GAConfig(
            population_size=args.population,
            generations=args.generations,
            mutation_probability=config.mutation_probability,
            mask_mutation_probability=min(config.mutation_probability * 2.2, 0.35),
            complexity_penalty=config.sparsity_penalty,
            random_state=args.seed,
        ),
    )
    chromosome, history = ga.evolve(x_scaled, y, logger)
    chromosome = engine.fit_consequents_least_squares(chromosome, x_scaled, y)
    calibrator = fit_probability_calibrator(engine.predict_proba(x_scaled, chromosome), y)
    return engine, chromosome, scaler, calibrator, history


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description="Run rigorous GA-ANFIS cross-validation.")
    parser.add_argument("--data", default="data/heart_failure.csv", help="Path to heart failure CSV.")
    parser.add_argument("--folds", type=int, default=5, help="Stratified CV folds.")
    parser.add_argument("--generations", type=int, default=80, help="GA generations per fold.")
    parser.add_argument("--population", type=int, default=80, help="GA population size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--search-trials", type=int, default=4, help="Random-search trials over the required grid.")
    parser.add_argument("--mutation-rates", nargs="+", type=float, default=[0.05, 0.08, 0.11])
    parser.add_argument("--sparsity-penalties", nargs="+", type=float, default=[0.001, 0.0025, 0.004])
    return parser.parse_args()


def main() -> None:
    """Runs cross-validation, baseline comparison, and artifact generation."""
    args = parse_args()
    args.population = max(args.population, 80)
    run_dir = create_run_dir()
    logger = configure_logging(run_dir)
    logger.info("Starting rigorous GA-ANFIS CV run. Artifacts: %s", run_dir)

    x_frame, y_series = load_feature_frame(args.data)
    x_frame = x_frame.loc[:, TOP_FEATURES].copy()
    feature_names = x_frame.columns.tolist()
    logger.info("Loaded %d samples and %d selected features: %s", len(x_frame), len(feature_names), feature_names)

    best_ga, search_summaries, hybrid_summaries, ga_oof = cross_validate_hybrid_ensemble(
        x_frame,
        y_series,
        feature_names,
        args,
        logger,
    )
    baseline_summaries, baseline_oof = cross_validate_baselines(x_frame, y_series, args, logger)
    oof_by_model = {**ga_oof, **baseline_oof}
    oof_metrics = save_oof_analysis(oof_by_model, y_series.to_numpy(), run_dir)

    ga_summary = dict(best_ga["summary"])
    ga_summary["model"] = "GA-ANFIS"
    ga_summary["interpretability"] = "High"
    rows = [ga_summary, *hybrid_summaries]
    for summary in baseline_summaries:
        summary["interpretability"] = "Low" if summary["model"] in {"SVM RBF", "Random Forest"} else "Medium"
        rows.append(summary)

    table = format_cv_table(rows)
    (run_dir / "cv_performance_table.txt").write_text(table + "\n", encoding="utf-8")
    save_json(
            {
                "best_ga_config": asdict(best_ga["config"]),
                "selected_features": feature_names,
                "ga_search_summaries": search_summaries,
                "cv_table": rows,
                "oof_metrics": oof_metrics,
        },
        run_dir / "cv_results.json",
    )

    engine, chromosome, scaler, calibrator, history = train_final_interpretable_model(
        x_frame,
        y_series,
        feature_names,
        best_ga["config"],
        args,
        logger,
    )
    rules = extract_rules(engine, chromosome, feature_names)
    medically_meaningful = [
        rule
        for rule in rules
        if any(term in rule for term in ["ejection_fraction", "serum_creatinine", "creatinine_age_product"])
    ]
    (run_dir / "rules.txt").write_text(
        "\n".join(rules)
        + "\n\nMedically meaningful patterns:\n"
        + "\n".join(medically_meaningful)
        + "\n",
        encoding="utf-8",
    )
    save_convergence_plot(history, run_dir / "convergence_plot.png")

    ga_metrics = oof_metrics["GA-ANFIS + RF Hybrid"]
    save_confusion_matrix_plot(np.array(ga_metrics["confusion_matrix"]), run_dir / "confusion_matrix.png")
    save_roc_curve_plot(np.array(ga_metrics["fpr"]), np.array(ga_metrics["tpr"]), ga_metrics["roc_auc"], run_dir / "roc_curve.png")
    rule_counts = [summary["n_rules"] for summary in search_summaries]
    rule_accuracies = [summary["accuracy_mean"] for summary in search_summaries]
    save_rule_vs_accuracy_plot(rule_counts, rule_accuracies, run_dir / "rule_vs_accuracy.png")

    with (run_dir / "best_model.pkl").open("wb") as file:
        pickle.dump(
            {
                "chromosome": chromosome,
                "feature_names": feature_names,
                "scaler": scaler,
                "calibrator": calibrator,
                "n_rules": best_ga["config"].n_rules,
                "cv_summary": ga_summary,
            },
            file,
        )

    logger.info("Cross-validation performance:\n%s", table)
    logger.info("Best GA config: %s", asdict(best_ga["config"]))
    logger.info("Saved CV table, model, fuzzy rules, ROC curves, confusion matrices, and rule plots.")


if __name__ == "__main__":
    main()
