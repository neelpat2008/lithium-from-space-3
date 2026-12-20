"""Brine detection: calibrate an MNDWI threshold and train random forests on the hand-labelled pixels.

Accuracy is measured on whole months that were never used for training (temporal hold-out), because pixels from the
same box or the same month are strongly correlated and a random pixel split would overstate accuracy. Confidence
intervals come from resampling labelled boxes, not pixels. The production models are refit on every labelled month
after evaluation; the hold-out models (trained without the two test months) are saved too, for figures and the
Landsat check that need out-of-sample predictions.
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from . import config
from .labels import CLASSES, load_boxes, sample_pixels, screen_boxes

TEST_MONTHS = ("2020-10", "2024-03")
FEATURES = ("B02", "B03", "B04", "B08", "B11", "B12", "MNDWI", "NDWI", "green_blue", "red_green", "brightness")
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=5, max_features="sqrt", class_weight="balanced_subsample",
                 n_jobs=-1, random_state=42)
BINARY_MODEL = "rf_brine_binary.joblib"
MULTI_MODEL = "rf_brine_3class.joblib"
HOLDOUT_BINARY_MODEL = "rf_brine_binary_holdout.joblib"
HOLDOUT_MULTI_MODEL = "rf_brine_3class_holdout.joblib"
THRESHOLD_FILE = "mndwi_threshold.json"


def add_features(frame):
    out = pd.DataFrame(index=frame.index)
    for band in config.S2_BANDS:
        out[band] = frame[band]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["MNDWI"] = (frame["B03"] - frame["B11"]) / (frame["B03"] + frame["B11"])
        out["NDWI"] = (frame["B03"] - frame["B08"]) / (frame["B03"] + frame["B08"])
        out["green_blue"] = frame["B03"] / frame["B02"]
        out["red_green"] = frame["B04"] / frame["B03"]
    out["brightness"] = frame[["B02", "B03", "B04"]].mean(axis=1)
    return out.replace([np.inf, -np.inf], np.nan)


def features_from_bands(bands, mask=None):
    frame = pd.DataFrame({b: (bands[b][mask] if mask is not None else bands[b].ravel()) for b in config.S2_BANDS})
    return add_features(frame)


def best_threshold(mndwi, is_brine):
    candidates = np.linspace(-0.3, 0.9, 241)
    scores = [balanced_accuracy_score(is_brine, mndwi > t) for t in candidates]
    return float(candidates[int(np.argmax(scores))]), float(np.max(scores))


def fit_rf(X, y):
    return RandomForestClassifier(**RF_PARAMS).fit(X, y)


def scores(y_true, y_pred, labels):
    return dict(
        overall_accuracy=float(np.mean(y_true == y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        kappa=float(cohen_kappa_score(y_true, y_pred)),
        f1_per_class={str(k): float(v) for k, v in zip(labels, f1_score(y_true, y_pred, labels=labels, average=None,
                                                                          zero_division=0))},
        confusion=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        labels=[str(x) for x in labels],
        n_pixels=int(len(y_true)),
    )


def box_bootstrap(frame, pred_col, truth_col, n_boot=2000, seed=0):
    labels = sorted(set(frame[truth_col]) | set(frame[pred_col]), key=str)
    code = {k: i for i, k in enumerate(labels)}
    box_codes, boxes = pd.factorize(frame["box_id"])
    counts = np.zeros((len(boxes), len(labels), len(labels)))
    np.add.at(counts, (box_codes, frame[truth_col].map(code).values, frame[pred_col].map(code).values), 1)
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for i in range(n_boot):
        cm = counts[rng.integers(0, len(boxes), len(boxes))].sum(axis=0)
        support = cm.sum(axis=1)
        values[i] = np.mean(np.diag(cm)[support > 0] / support[support > 0])
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def evaluate(pixels):
    pixels = pixels.copy()
    pixels["is_brine"] = pixels["label"] == "brine"
    X_all = add_features(pixels)
    keep = X_all.notna().all(axis=1)
    pixels, X_all = pixels[keep], X_all[keep]
    test = pixels["month"].isin(TEST_MONTHS)
    train = ~test
    report = dict(test_months=list(TEST_MONTHS), train_months=sorted(pixels.loc[train, "month"].unique()),
                  n_boxes=int(pixels["box_id"].nunique()),
                  pixels_per_class=pixels["label"].value_counts().to_dict(),
                  boxes_per_class=pixels.groupby("label")["box_id"].nunique().to_dict())

    threshold, train_bacc = best_threshold(X_all.loc[train, "MNDWI"].values, pixels.loc[train, "is_brine"].values)
    pixels["pred_threshold"] = X_all["MNDWI"] > threshold
    report["mndwi_threshold"] = dict(threshold=threshold, train_balanced_accuracy=train_bacc,
                                     test=scores(pixels.loc[test, "is_brine"].values,
                                                 pixels.loc[test, "pred_threshold"].values, [True, False]),
                                     test_bacc_ci95=box_bootstrap(pixels[test], "pred_threshold", "is_brine"))

    rf_bin = fit_rf(X_all[train].values, pixels.loc[train, "is_brine"].values)
    pixels["pred_rf_bin"] = False
    pixels.loc[test, "pred_rf_bin"] = rf_bin.predict(X_all[test].values)
    report["rf_binary"] = dict(test=scores(pixels.loc[test, "is_brine"].values, pixels.loc[test, "pred_rf_bin"].values,
                                           [True, False]),
                               test_bacc_ci95=box_bootstrap(pixels[test], "pred_rf_bin", "is_brine"),
                               feature_importance=dict(zip(FEATURES, map(float, rf_bin.feature_importances_))))

    rf_multi = fit_rf(X_all[train].values, pixels.loc[train, "label"].values)
    pixels["pred_rf_multi"] = "background"
    pixels.loc[test, "pred_rf_multi"] = rf_multi.predict(X_all[test].values)
    report["rf_3class"] = dict(test=scores(pixels.loc[test, "label"].values, pixels.loc[test, "pred_rf_multi"].values,
                                           list(CLASSES)),
                               test_bacc_ci95=box_bootstrap(pixels[test], "pred_rf_multi", "label"))
    pixels["pred_multi_brine"] = pixels["pred_rf_multi"] == "brine"
    report["rf_3class_brine_vs_rest"] = dict(
        test=scores(pixels.loc[test, "is_brine"].values, pixels.loc[test, "pred_multi_brine"].values, [True, False]),
        test_bacc_ci95=box_bootstrap(pixels[test], "pred_multi_brine", "is_brine"))

    p_brine = rf_bin.predict_proba(X_all[test].values)[:, list(rf_bin.classes_).index(True)]
    multi = rf_multi.predict_proba(X_all[test].values)
    names = list(rf_multi.classes_)
    is_salt = multi[:, names.index("salt")] > multi[:, names.index("background")]
    pixels["pred_production"] = "background"
    pixels.loc[test, "pred_production"] = np.where(p_brine >= 0.5, "brine", np.where(is_salt, "salt", "background"))
    report["production_3class"] = dict(
        test=scores(pixels.loc[test, "label"].values, pixels.loc[test, "pred_production"].values, list(CLASSES)),
        test_bacc_ci95=box_bootstrap(pixels[test], "pred_production", "label"))

    lomo = []
    for month in sorted(pixels["month"].unique()):
        held = pixels["month"] == month
        model = fit_rf(X_all[~held].values, pixels.loc[~held, "is_brine"].values)
        pred = model.predict(X_all[held].values)
        t_month, _ = best_threshold(X_all.loc[~held, "MNDWI"].values, pixels.loc[~held, "is_brine"].values)
        lomo.append(dict(month=month, rf_balanced_accuracy=float(balanced_accuracy_score(pixels.loc[held, "is_brine"],
                                                                                        pred)),
                         threshold=t_month,
                         threshold_balanced_accuracy=float(balanced_accuracy_score(
                             pixels.loc[held, "is_brine"], X_all.loc[held, "MNDWI"] > t_month)),
                         n_pixels=int(held.sum())))
    report["leave_one_month_out"] = lomo
    return report, pixels, (rf_bin, rf_multi)


def unscreened_test_accuracy(boxes, rf_bin):
    """The held-out binary forest scored on every test-month box against the label drawn by eye, before the physical
    screen dropped or relabelled any box. The screen removes boxes whose visual label is doubtful, so this is a lower
    bound on accuracy."""
    test = boxes[boxes["month"].isin(TEST_MONTHS)].assign(label=lambda b: b["label_visual"])
    pixels = sample_pixels(test)
    X = add_features(pixels)
    keep = X.notna().all(axis=1)
    pixels, X = pixels[keep].copy(), X[keep]
    pixels["is_brine"] = pixels["label"] == "brine"
    pixels["pred"] = rf_bin.predict(X.values)
    return dict(n_boxes=int(len(test)), n_dropped_by_screen=int((test["screen"] == "dropped").sum()),
                n_relabelled_by_screen=int((test["screen"] == "relabelled").sum()),
                test=scores(pixels["is_brine"].values, pixels["pred"].values, [True, False]),
                test_bacc_ci95=box_bootstrap(pixels, "pred", "is_brine"))


def per_month_scores(scored):
    out = {}
    for month in TEST_MONTHS:
        part = scored[scored["month"] == month]
        if part.empty:
            continue
        out[month] = {name: float(balanced_accuracy_score(part[truth], part[col])) for name, col, truth in (
            ("mndwi_threshold", "pred_threshold", "is_brine"), ("rf_binary", "pred_rf_bin", "is_brine"),
            ("rf_3class", "pred_rf_multi", "label"), ("production_3class", "pred_production", "label"))}
        out[month]["n_pixels"] = int(len(part))
    return out


def ambiguous_box_calls(dropped):
    if dropped.empty:
        return {}
    pixels = sample_pixels(dropped)
    X = add_features(pixels)
    keep = X.notna().all(axis=1)
    pixels, X = pixels[keep], X[keep]
    rf_bin, rf_multi, threshold = load_models()
    pixels["rf_brine"] = rf_bin.predict(X.values)
    pixels["mndwi_brine"] = X["MNDWI"].values > threshold
    summary = pixels.groupby(["box_id"]).agg(month=("month", "first"), complex=("complex", "first"),
                                              visual_label=("label", "first"), rf_brine_share=("rf_brine", "mean"),
                                              mndwi_brine_share=("mndwi_brine", "mean"), n_pixels=("row", "size"))
    summary = summary.merge(dropped[["box_id", "screen_reason"]], left_index=True, right_on="box_id")
    return dict(n_boxes=int(len(summary)), n_pixels=int(summary["n_pixels"].sum()),
                rf_brine_share=float(np.average(summary["rf_brine_share"], weights=summary["n_pixels"])),
                mndwi_brine_share=float(np.average(summary["mndwi_brine_share"], weights=summary["n_pixels"])),
                boxes=summary.round(3).to_dict(orient="records"))


def train_production(pixels):
    pixels = pixels.copy()
    X = add_features(pixels)
    keep = X.notna().all(axis=1)
    X, pixels = X[keep], pixels[keep]
    is_brine = (pixels["label"] == "brine").values
    threshold, bacc = best_threshold(X["MNDWI"].values, is_brine)
    rf_bin = fit_rf(X.values, is_brine)
    rf_multi = fit_rf(X.values, pixels["label"].values)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_bin, config.MODEL_DIR / BINARY_MODEL, compress=3)
    joblib.dump(rf_multi, config.MODEL_DIR / MULTI_MODEL, compress=3)
    (config.MODEL_DIR / THRESHOLD_FILE).write_text(json.dumps(dict(threshold=threshold, balanced_accuracy=bacc)))
    return dict(threshold=threshold, threshold_balanced_accuracy=bacc, n_pixels=int(len(pixels)))


def load_models():
    rf_bin = joblib.load(config.MODEL_DIR / BINARY_MODEL)
    rf_multi = joblib.load(config.MODEL_DIR / MULTI_MODEL)
    threshold = json.loads((config.MODEL_DIR / THRESHOLD_FILE).read_text())["threshold"]
    return rf_bin, rf_multi, threshold


def load_holdout_models():
    """The binary and three-class forests trained on the four training months only."""
    return joblib.load(config.MODEL_DIR / HOLDOUT_BINARY_MODEL), joblib.load(config.MODEL_DIR / HOLDOUT_MULTI_MODEL)


def classify_pixels(bands, mask, rf_bin, rf_multi):
    """Classify the pixels under mask: brine from the binary forest, the rest split into salt or background.

    Returns a class array (1 brine, 2 salt, 3 background, 0 no data or outside the mask) and the binary forest's
    brine probability in percent (255 where there is no data).
    """
    classes = np.zeros(mask.shape, dtype=np.uint8)
    prob = np.full(mask.shape, 255, dtype=np.uint8)
    X = features_from_bands(bands, mask)
    valid = X.notna().all(axis=1).values
    if valid.any():
        values = X.values[valid]
        p_brine = rf_bin.predict_proba(values)[:, list(rf_bin.classes_).index(True)]
        multi = rf_multi.predict_proba(values)
        names = list(rf_multi.classes_)
        is_salt = multi[:, names.index("salt")] > multi[:, names.index("background")]
        codes = np.where(p_brine >= 0.5, 1, np.where(is_salt, 2, 3)).astype(np.uint8)
        idx = np.flatnonzero(mask)[valid]
        classes.flat[idx] = codes
        prob.flat[idx] = np.round(p_brine * 100).astype(np.uint8)
    return classes, prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    config.ensure_dirs()
    boxes = screen_boxes(load_boxes())
    boxes.to_csv(config.LABELS_DIR / "label_boxes_screened.csv", index=False, float_format="%.4f")
    kept = boxes[boxes["screen"] != "dropped"]
    pixels = sample_pixels(kept)
    pixels.to_csv(config.LABELS_DIR / "training_pixels.csv.gz", index=False, float_format="%.4f")
    report, scored, holdout = evaluate(pixels)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(holdout[0], config.MODEL_DIR / HOLDOUT_BINARY_MODEL, compress=3)
    joblib.dump(holdout[1], config.MODEL_DIR / HOLDOUT_MULTI_MODEL, compress=3)
    report["rf_binary_unscreened"] = unscreened_test_accuracy(boxes, holdout[0])
    report["screening"] = dict(
        by_status=boxes["screen"].value_counts().to_dict(),
        by_reason=boxes.loc[boxes["screen"] != "kept", "screen_reason"].value_counts().to_dict(),
        by_visual_label=pd.crosstab(boxes["label_visual"], boxes["screen"]).to_dict(orient="index"))
    report["per_test_month"] = per_month_scores(scored)
    report["production"] = train_production(pixels)
    report["ambiguous_boxes"] = ambiguous_box_calls(boxes[boxes["screen"] == "dropped"])
    (config.RESULTS_DIR / "classifier_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("pixels_per_class", "boxes_per_class")}, indent=1))
    for name in ("mndwi_threshold", "rf_binary", "rf_3class", "rf_3class_brine_vs_rest", "production_3class",
                 "rf_binary_unscreened"):
        test = report[name]["test"]
        print(name, "test balanced acc %.3f (box CI %s), overall %.3f, kappa %.3f" % (
            test["balanced_accuracy"], np.round(report[name]["test_bacc_ci95"], 3).tolist(),
            test["overall_accuracy"], test["kappa"]))
    print("threshold", report["mndwi_threshold"]["threshold"])
    print(pd.DataFrame(report["leave_one_month_out"]).to_string(index=False))


if __name__ == "__main__":
    main()
