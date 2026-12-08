"""Kode bersama: data, pipeline, Grid Search, GA, evaluasi, uji statistik."""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "raw" / "Maternal Health Risk Data Set.csv"
SEED = 42

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET = "RiskLevel"
CLASS_NAMES = ["low risk", "mid risk", "high risk"]  # 0, 1, 2
MODEL_NAMES = ["DT", "RF", "SVM", "KNN", "ANN"]
METHODS = ["Default", "Grid", "GA"]
MAIN_METHODS = ["Default", "GA"]  # Grid hanya baseline
SPLITS = {"90:10": 0.10, "80:20": 0.20, "70:30": 0.30, "60:40": 0.40}
SCENARIOS = {"A": "data asli", "B": "tanpa duplikat"}


# ------------------------------------------------------------------ data
def read_raw():
    """Baca CSV mentah dan encode label."""
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")[FEATURES + [TARGET]]
    df[TARGET] = df[TARGET].map({c: i for i, c in enumerate(CLASS_NAMES)})
    return df


def invalid_rows(df):
    """Baris dengan nilai yang mustahil secara fisiologis."""
    return (
        (df["HeartRate"] < 30)
        | (df["SystolicBP"] <= df["DiastolicBP"])
        | (df[FEATURES] <= 0).any(axis=1)
    )


def majority(labels):
    """Label terbanyak; jika seri, risiko tertinggi."""
    counts = labels.value_counts()
    return counts[counts == counts.max()].index.max()


def load_scenario(scenario):
    """A: hapus baris tidak valid. B: juga hapus duplikat."""
    df = read_raw()
    df = df[~invalid_rows(df)]
    if scenario == "B":
        label = df.groupby(FEATURES)[TARGET].transform(majority)
        df = df[df[TARGET] == label].drop_duplicates(subset=FEATURES)
    return df


class Data:
    """Data latih dan test untuk satu skenario dan satu split."""

    def __init__(self, scenario, split):
        self.scenario, self.split = scenario, split
        df = load_scenario(scenario)
        _, test_idx = train_test_split(
            df.index,
            test_size=int(split.split(":")[1]) / 100,  # "80:20" -> 0.20
            stratify=df[TARGET],
            random_state=SEED,
        )
        is_test = df.index.isin(test_idx)
        train, test = df[~is_test], df[is_test]
        self.X_train, self.y_train = train[FEATURES], train[TARGET].to_numpy()
        self.X_test, self.y_test = test[FEATURES], test[TARGET].to_numpy()
        same = test.merge(train.drop_duplicates(), on=FEATURES + [TARGET])
        self.overlap = len(same)

    def info(self):
        n_test = len(self.y_test)
        name = SCENARIOS[self.scenario]
        print(f"Skenario {self.scenario} ({name}), split {self.split}")
        print(f"Train: {len(self.y_train)} | Test: {n_test}")
        print(f"Test identik dengan train: {self.overlap / n_test:.1%}")
        counts = {
            "train": np.bincount(self.y_train),
            "test": np.bincount(self.y_test),
        }
        return pd.DataFrame(counts, index=CLASS_NAMES)


# -------------------------------------------------------------- pipeline
MODELS = {
    "DT": lambda: DecisionTreeClassifier(random_state=SEED),
    "RF": lambda: RandomForestClassifier(random_state=SEED, n_jobs=1),
    "SVM": lambda: SVC(random_state=SEED, max_iter=10**7),
    "KNN": lambda: KNeighborsClassifier(),
    "ANN": lambda: MLPClassifier(
        random_state=SEED, max_iter=1000, early_stopping=True
    ),
}
RESAMPLERS = ["none", "smote", "smote_enn"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_resampler(name):
    if name == "smote":
        return SMOTE(random_state=SEED)
    if name == "smote_enn":
        return SMOTEENN(random_state=SEED)
    return "passthrough"


def make_pipeline(model, params=None):
    """Scaler -> resampler (default SMOTE) -> model."""
    params = dict(params or {})
    resampler = params.pop("resampler", "smote")
    clf = MODELS[model]().set_params(**params)
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("resample", make_resampler(resampler)),
            ("clf", clf),
        ]
    )


def cv_f1(data, model, params):
    """Rata-rata macro-F1 5-fold CV pada data latih."""
    scores = cross_val_score(
        make_pipeline(model, params),
        data.X_train,
        data.y_train,
        cv=CV,
        scoring="f1_macro",
        error_score="raise",
    )
    return float(scores.mean())


# ------------------------------------------------------ Default dan Grid
def default_params(data, model):
    """Parameter bawaan + SMOTE."""
    return {}, cv_f1(data, model, {}), 1


C_VALUES = np.logspace(-2, 3, 11).tolist()
K_VALUES = np.unique(np.linspace(1, 50, 33).round().astype(int)).tolist()
LAYERS = [(n,) * depth for depth in (1, 2, 3) for n in (8, 16, 32, 64, 128)]

GRID = {
    "DT": {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 4, 6, 8, 12, 20, 30],
        "min_samples_split": [2, 10, 20],
        "min_samples_leaf": [1, 5, 10],
    },
    "RF": {
        "n_estimators": [10, 50, 100, 200, 300],
        "max_depth": [2, 4, 6, 8, 12, 20, 30],
        "max_features": ["sqrt", "log2"],
        "min_samples_leaf": [1, 5],
    },
    "SVM": [
        {
            "kernel": ["rbf"],
            "C": C_VALUES,
            "gamma": np.logspace(-4, 0, 11).tolist(),
        },
        {"kernel": ["linear"], "C": C_VALUES},
    ],
    "KNN": {
        "n_neighbors": K_VALUES,
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "ANN": {
        "hidden_layer_sizes": LAYERS,
        "learning_rate_init": np.logspace(-4, -1, 3).tolist(),
        "alpha": np.logspace(-6, -2, 3).tolist(),
    },
}


def grid_search(data, model):
    """Grid Search; resampler ikut jadi dimensi grid."""
    grids = GRID[model] if isinstance(GRID[model], list) else [GRID[model]]
    resamplers = [make_resampler(n) for n in RESAMPLERS]
    space = [
        {"resample": resamplers, **{f"clf__{k}": v for k, v in g.items()}}
        for g in grids
    ]
    gs = GridSearchCV(
        make_pipeline(model),
        space,
        scoring="f1_macro",
        cv=CV,
        n_jobs=-1,
        error_score=0.0,
    ).fit(data.X_train, data.y_train)

    best = gs.best_params_
    params = {
        k.removeprefix("clf__"): v
        for k, v in best.items()
        if k != "resample"
    }
    names = {SMOTE: "smote", SMOTEENN: "smote_enn"}
    params["resampler"] = names.get(type(best["resample"]), "none")
    return params, float(gs.best_score_), len(gs.cv_results_["params"])


# -------------------------------------------------------------------- GA
# Gen: ("int", min, max), ("log", min, max) atau ("cat", [opsi])
GA_SPACE = {
    "DT": {
        "criterion": ("cat", ["gini", "entropy"]),
        "max_depth": ("int", 2, 30),
        "min_samples_split": ("int", 2, 20),
        "min_samples_leaf": ("int", 1, 20),
    },
    "RF": {
        "n_estimators": ("int", 10, 300),
        "max_depth": ("int", 2, 30),
        "max_features": ("cat", ["sqrt", "log2"]),
        "min_samples_leaf": ("int", 1, 10),
    },
    "SVM": {
        "C": ("log", 1e-2, 1e3),
        "gamma": ("log", 1e-4, 1.0),
        "kernel": ("cat", ["linear", "rbf"]),
    },
    "KNN": {
        "n_neighbors": ("int", 1, 50),
        "weights": ("cat", ["uniform", "distance"]),
        "p": ("cat", [1, 2]),
    },
    "ANN": {
        "n_layers": ("int", 1, 3),
        "n_neurons": ("int", 8, 128),
        "learning_rate_init": ("log", 1e-4, 1e-1),
        "alpha": ("log", 1e-6, 1e-2),
    },
}
for _space in GA_SPACE.values():
    _space["resampler"] = ("cat", RESAMPLERS)  # gen terakhir

POP_SIZE, N_GEN, N_ELITE = 20, 20, 2
P_CX, P_MUT, K, SIGMA = 0.8, 0.1, 3, 0.1


def gene_bounds(kind, *args):
    if kind == "int":
        return args[0], args[1]
    if kind == "log":
        return np.log10(args[0]), np.log10(args[1])
    return 0, len(args[0]) - 1  # indeks opsi


def decode(model, ind):
    """Kromosom -> parameter model (+ resampler)."""
    params = {}
    for gene, (kind, *args) in GA_SPACE[model].items():
        if kind == "int":
            params[gene] = int(ind[gene])
        elif kind == "log":
            params[gene] = float(10 ** ind[gene])
        else:
            params[gene] = args[0][int(ind[gene])]

    if model == "ANN":
        n, depth = params.pop("n_neurons"), params.pop("n_layers")
        params["hidden_layer_sizes"] = (n,) * depth
    if model == "SVM" and params["kernel"] == "linear":
        params.pop("gamma")
    return params


def fitness(data, model, params):
    """Macro-F1 5-fold CV; gagal = 0."""
    try:
        return cv_f1(data, model, params)
    except Exception:
        return 0.0


def random_individual(space, rng):
    ind = {}
    for gene, (kind, *args) in space.items():
        lo, hi = gene_bounds(kind, *args)
        if kind == "log":
            ind[gene] = float(rng.uniform(lo, hi))
        else:
            ind[gene] = int(rng.integers(lo, hi + 1))
    return ind


def tournament(pop, fits, rng):
    """Ambil K kromosom acak, pilih yang terbaik."""
    idx = rng.choice(len(pop), size=K, replace=False)
    return pop[max(idx, key=lambda i: fits[i])]


def crossover(a, b, space, rng):
    """Uniform crossover."""
    a, b = dict(a), dict(b)
    if rng.random() < P_CX:
        for gene in space:
            if rng.random() < 0.5:
                a[gene], b[gene] = b[gene], a[gene]
    return a, b


def mutate(ind, space, rng):
    """Kategori diacak ulang, angka diberi noise Gaussian."""
    ind = dict(ind)
    for gene, (kind, *args) in space.items():
        if rng.random() >= P_MUT:
            continue
        lo, hi = gene_bounds(kind, *args)
        if kind == "cat":
            ind[gene] = int(rng.integers(lo, hi + 1))
            continue
        noise = rng.normal(0, SIGMA * (hi - lo))
        value = float(np.clip(ind[gene] + noise, lo, hi))
        ind[gene] = int(round(value)) if kind == "int" else value
    return ind


def evaluate(data, model, pop, cache):
    """Fitness tiap kromosom, memakai cache."""
    keys = [tuple(sorted(decode(model, ind).items())) for ind in pop]
    new = list(dict.fromkeys(k for k in keys if k not in cache))
    fits = Parallel(n_jobs=-1)(
        delayed(fitness)(data, model, dict(k)) for k in new
    )
    cache.update(zip(new, fits))
    return [cache[k] for k in keys]


def next_generation(pop, fits, space, rng):
    order = np.argsort(-np.asarray(fits), kind="stable")
    nxt = [pop[i] for i in order[:N_ELITE]]  # elitisme
    while len(nxt) < POP_SIZE:
        p1 = tournament(pop, fits, rng)
        p2 = tournament(pop, fits, rng)
        c1, c2 = crossover(p1, p2, space, rng)
        nxt.append(mutate(c1, space, rng))
        if len(nxt) < POP_SIZE:
            nxt.append(mutate(c2, space, rng))
    return nxt


def run_ga(data, model, history=None):
    """GA untuk satu model; riwayat disimpan di history[model]."""
    space, rng, cache = GA_SPACE[model], np.random.default_rng(SEED), {}
    pop = [random_individual(space, rng) for _ in range(POP_SIZE)]
    rows = []
    for gen in range(1, N_GEN + 1):
        if gen > 1:
            pop = next_generation(pop, fits, space, rng)
        fits = evaluate(data, model, pop, cache)
        rows.append((gen, max(fits), np.mean(fits), len(cache)))

    if history is not None:
        cols = ["generation", "best", "mean", "n_evals"]
        history[model] = pd.DataFrame(rows, columns=cols)
    best = max(cache, key=cache.get)  # seri -> yang lebih dulu
    return dict(best), cache[best], len(cache)


# ------------------------------------------------------------- data test
def test_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    rc = recall_score(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": p,
        "recall": r,
        "f1": f,
        "recall_low": rc[0],
        "recall_mid": rc[1],
        "recall_high": rc[2],
    }


def evaluate_methods(data, tuners, models=MODEL_NAMES):
    """Tuning, latih ulang, lalu prediksi data test.

    tuners = {metode: fungsi(data, model) -> (params, skor CV, n_evals)}
    """
    rows, predictions = [], {}
    for model in models:
        for method, tuner in tuners.items():
            t0 = time.perf_counter()
            params, cv_score, n_evals = tuner(data, model)
            tuning_time = time.perf_counter() - t0

            pipe = make_pipeline(model, params)
            pipe.fit(data.X_train, data.y_train)
            y_pred = pipe.predict(data.X_test)
            predictions[model, method] = y_pred
            rows.append(
                {
                    "model": model,
                    "method": method,
                    "cv_f1": cv_score,
                    **test_metrics(data.y_test, y_pred),
                    "resampler": params.get("resampler", "smote"),
                    "n_evals": n_evals,
                    "tuning_time_s": tuning_time,
                    "params": params,
                }
            )
        print(f"{model} selesai")
    return pd.DataFrame(rows), predictions


def plot_cm(ax, y_true, y_pred, title):
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        display_labels=["low", "mid", "high"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set(xlabel="Prediksi", ylabel="Aktual", title=title)


def plot_all_cm(data, predictions, methods):
    """Confusion matrix: baris = metode, kolom = model."""
    n_row, n_col = len(methods), len(MODEL_NAMES)
    fig, axes = plt.subplots(
        n_row, n_col, figsize=(3.2 * n_col, 3.1 * n_row), squeeze=False
    )
    for i, method in enumerate(methods):
        for j, model in enumerate(MODEL_NAMES):
            y_pred = predictions[model, method]
            plot_cm(axes[i, j], data.y_test, y_pred, f"{model} {method}")
    fig.tight_layout()
    plt.show()


def plot_f1(results, methods):
    f1 = results.pivot(index="model", columns="method", values="f1")
    f1 = f1.loc[MODEL_NAMES, methods]
    ax = f1.plot.bar(figsize=(9, 4), rot=0, width=0.75)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7)
    ax.set(ylabel="Macro-F1 (test)", ylim=(0, 1.05))
    ax.legend(title="Metode", loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_convergence(history):
    fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(18, 3.6))
    for ax, model in zip(axes, MODEL_NAMES):
        h = history[model]
        ax.plot(h["generation"], h["best"], marker="o", ms=3, label="best")
        ax.plot(h["generation"], h["mean"], marker="s", ms=3, label="mean")
        ax.set(title=model, xlabel="Generasi")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[0].set_ylabel("CV macro-F1")
    axes[0].legend()
    fig.tight_layout()
    plt.show()


def ga_vs_grid(results, history):
    """Apakah dan kapan GA mencapai skor CV Grid."""
    rows = []
    for model in MODEL_NAMES:
        r = results[results["model"] == model].set_index("method")
        grid, ga = r.loc["Grid"], r.loc["GA"]
        h = history[model]
        hit = h[h["best"] >= grid["cv_f1"] - 1e-9]
        reached = len(hit) > 0
        rows.append(
            {
                "model": model,
                "cv_grid": grid["cv_f1"],
                "cv_ga": ga["cv_f1"],
                "selisih": ga["cv_f1"] - grid["cv_f1"],
                "persen_grid": 100 * ga["cv_f1"] / grid["cv_f1"],
                "evaluasi_grid": grid["n_evals"],
                "evaluasi_ga": ga["n_evals"],
                "generasi_menyamai": (
                    hit["generation"].iloc[0] if reached else None
                ),
                "evaluasi_menyamai": (
                    hit["n_evals"].iloc[0] if reached else None
                ),
                "waktu_grid_s": grid["tuning_time_s"],
                "waktu_ga_s": ga["tuning_time_s"],
            }
        )
    return pd.DataFrame(rows).set_index("model")


# --------------------------------------------------------- uji statistik
N_REPEATS = 10


def _fold_score(data, model, params, tr, te):
    X, y = data.X_train, data.y_train
    pipe = make_pipeline(model, params).fit(X.iloc[tr], y[tr])
    return f1_score(y[te], pipe.predict(X.iloc[te]), average="macro")


def repeated_cv(data, results):
    """50 skor macro-F1 (5-fold x 10) per konfigurasi."""
    configs = {
        f"{r['model']}-{r['method']}": (r["model"], r["params"])
        for _, r in results.iterrows()
    }
    rcv = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=N_REPEATS, random_state=SEED
    )
    folds = list(rcv.split(data.X_train, data.y_train))
    scores = Parallel(n_jobs=-1)(
        delayed(_fold_score)(data, m, p, tr, te)
        for m, p in configs.values()
        for tr, te in folds
    )
    scores = np.reshape(scores, (len(configs), len(folds))).T
    return pd.DataFrame(scores, columns=list(configs))


def plot_cv_box(cv_scores):
    order = [
        f"{m}-{me}"
        for m in MODEL_NAMES
        for me in METHODS
        if f"{m}-{me}" in cv_scores
    ]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.boxplot([cv_scores[c] for c in order], tick_labels=order)
    ax.tick_params(axis="x", rotation=60)
    ax.set(ylabel="Macro-F1 (fold)")
    fig.tight_layout()
    plt.show()


def corrected_ttest(a, b, test_train_ratio):
    """Corrected resampled t-test (Nadeau & Bengio)."""
    d = np.asarray(a) - np.asarray(b)
    k, var = len(d), d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + test_train_ratio) * var)
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def wilcoxon_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.all(d == 0) else float(stats.wilcoxon(d).pvalue)


def holm(pvalues):
    """Koreksi Holm-Bonferroni."""
    p = np.asarray(pvalues, dtype=float)
    m, adj, running = len(p), np.empty(len(p)), 0.0
    for i, idx in enumerate(np.argsort(p)):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def tuning_tests(cv_scores, a="GA", b="Default"):
    """t-test terkoreksi dan Wilcoxon a vs b, Holm atas 5 model."""
    rows = []
    for model in MODEL_NAMES:
        sa, sb = cv_scores[f"{model}-{a}"], cv_scores[f"{model}-{b}"]
        t, p_t = corrected_ttest(sa, sb, test_train_ratio=0.25)
        rows.append(
            {
                "model": model,
                "pair": f"{a} vs {b}",
                "mean_diff": (sa - sb).mean(),
                "t": t,
                "p_ttest": p_t,
                "p_wilcoxon": wilcoxon_p(sa, sb),
            }
        )
    out = pd.DataFrame(rows)
    out["p_ttest_holm"] = holm(out["p_ttest"])
    out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"])
    out["sig_ttest"] = out["p_ttest_holm"] < 0.05
    out["sig_wilcoxon"] = out["p_wilcoxon_holm"] < 0.05
    return out


def nemenyi(scores):
    """Rank rata-rata, critical difference, dan matriks p-value."""
    n, k = scores.shape
    ranks = scores.rank(axis=1, ascending=False).mean()
    se = np.sqrt(k * (k + 1) / (6 * n))
    q = stats.studentized_range.ppf(0.95, k, np.inf)
    cd = q / np.sqrt(2) * se
    p = pd.DataFrame(1.0, index=scores.columns, columns=scores.columns)
    for i in scores.columns:
        for j in scores.columns:
            if i != j:
                z = abs(ranks[i] - ranks[j]) / se
                p.loc[i, j] = stats.studentized_range.sf(
                    z * np.sqrt(2), k, np.inf
                )
    return ranks, float(cd), p


def friedman_models(cv_scores, method="GA"):
    """Friedman antar 5 model, lalu Nemenyi."""
    cols = [f"{m}-{method}" for m in MODEL_NAMES]
    scores = cv_scores[cols].set_axis(MODEL_NAMES, axis=1)
    fr = stats.friedmanchisquare(*[scores[c] for c in scores])
    ranks, cd, p = nemenyi(scores)
    print(f"Friedman chi2 = {fr.statistic:.3f}, p = {fr.pvalue:.4g}")
    print(f"Critical difference = {cd:.3f}")
    summary = {
        "method": method,
        "chi2": fr.statistic,
        "p_value": fr.pvalue,
        "cd": cd,
        **{f"rank_{m}": ranks[m] for m in MODEL_NAMES},
    }
    return pd.DataFrame([summary]), p


def mcnemar_exact(y_true, pred_a, pred_b):
    ok_a = np.asarray(pred_a) == y_true
    ok_b = np.asarray(pred_b) == y_true
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return b, c, p


def mcnemar_ga_default(data, predictions):
    """McNemar GA vs Default per model pada data test."""
    rows = []
    for model in MODEL_NAMES:
        b, c, p = mcnemar_exact(
            data.y_test,
            predictions[model, "GA"],
            predictions[model, "Default"],
        )
        rows.append(
            {
                "model": model,
                "hanya_GA_benar": b,
                "hanya_Default_benar": c,
                "p_value": p,
                "signifikan": p < 0.05,
            }
        )
    return pd.DataFrame(rows)


def mcnemar_best(data, results, predictions, methods=MAIN_METHODS):
    """McNemar: konfigurasi terbaik vs terbaik dari model lain."""
    keys = [(me, m) for me in methods for m in MODEL_NAMES]
    ordered = results.set_index(["method", "model"]).loc[keys].reset_index()
    best = ordered.sort_values("f1", ascending=False, kind="stable")
    best = best.drop_duplicates("model")
    first, second = best.iloc[0], best.iloc[1]
    b, c, p = mcnemar_exact(
        data.y_test,
        predictions[first["model"], first["method"]],
        predictions[second["model"], second["method"]],
    )
    row = {
        "terbaik": f"{first['model']}-{first['method']}",
        "runner_up": f"{second['model']}-{second['method']}",
        "f1_terbaik": first["f1"],
        "f1_runner_up": second["f1"],
        "hanya_terbaik_benar": b,
        "hanya_runner_up_benar": c,
        "p_value": p,
        "signifikan": p < 0.05,
    }
    return pd.DataFrame([row])


# --------------------------------------------------------- simpan / baca
def save_results(out, prefix, results, predictions, cv_scores, data):
    """Simpan hasil ke folder out (lihat result_dir)."""
    out = Path(out)
    out.mkdir(exist_ok=True)
    results = results.assign(params=results["params"].astype(str))
    results.to_csv(out / f"{prefix}_results.csv", index=False)

    preds = {f"{m}-{me}": y for (m, me), y in predictions.items()}
    preds = pd.DataFrame(preds)
    preds.insert(0, "y_test", data.y_test)
    preds.to_csv(out / f"{prefix}_predictions.csv", index=False)
    cv_scores.to_csv(out / f"{prefix}_cv_scores.csv", index=False)


def load_results(out, prefix):
    """Baca (hasil, prediksi, skor repeated CV)."""
    out = Path(out)
    results = pd.read_csv(out / f"{prefix}_results.csv")
    results["params"] = results["params"].map(eval)  # dict dari teks
    preds = pd.read_csv(out / f"{prefix}_predictions.csv")
    predictions = {
        tuple(c.split("-")): preds[c].to_numpy()
        for c in preds.columns
        if c != "y_test"
    }
    cv_scores = pd.read_csv(out / f"{prefix}_cv_scores.csv")
    return results, predictions, cv_scores


def result_dir(split, scenario):
    """Folder hasil, misalnya split_80_20/hasil_A."""
    split_dir = "split_" + split.replace(":", "_")
    return ROOT / split_dir / f"hasil_{scenario}"
