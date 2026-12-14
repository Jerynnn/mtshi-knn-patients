"""
Самостійна робота з дисципліни «Методи та системи штучного інтелекту»
Тема 8: Реалізація алгоритму K-найближчих сусідів (KNN)
для класифікації пацієнтів за їх медичними показниками.

Набір даних: Breast Cancer Wisconsin (Diagnostic), 569 пацієнтів, 30 ознак,
2 класи: злоякісна (malignant) / доброякісна (benign) пухлина.
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve)

RANDOM_STATE = 42
OUT = "figures/"


# ---------------------------------------------------------------------------
# 1. Власна реалізація KNN
# ---------------------------------------------------------------------------
class KNNClassifier:
    """Класифікатор K-найближчих сусідів (власна реалізація на NumPy)."""

    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        if k < 1:
            raise ValueError("k має бути >= 1")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric: 'euclidean' або 'manhattan'")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights: 'uniform' або 'distance'")
        self.k, self.metric, self.weights = k, metric, weights

    def fit(self, X, y):
        # KNN - "ліниве" навчання: просто запам'ятовуємо вибірку
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)
        self.classes_ = np.unique(self.y_train)
        return self

    def _distances(self, X):
        X = np.asarray(X, dtype=float)
        if self.metric == "euclidean":
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab  (векторизовано, без циклів)
            d2 = (np.sum(X ** 2, axis=1)[:, None]
                  + np.sum(self.X_train ** 2, axis=1)[None, :]
                  - 2 * X @ self.X_train.T)
            return np.sqrt(np.maximum(d2, 0))
        return np.abs(X[:, None, :] - self.X_train[None, :, :]).sum(axis=2)

    def predict_proba(self, X):
        d = self._distances(X)
        idx = np.argpartition(d, self.k - 1, axis=1)[:, :self.k]   # k найближчих
        nd = np.take_along_axis(d, idx, axis=1)
        labels = self.y_train[idx]
        if self.weights == "distance":
            w = 1.0 / (nd + 1e-12)                                  # ближчі важать більше
        else:
            w = np.ones_like(nd)
        proba = np.zeros((len(d), len(self.classes_)))
        for j, c in enumerate(self.classes_):
            proba[:, j] = (w * (labels == c)).sum(axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ---------------------------------------------------------------------------
# 2. Модульні тести власної реалізації
# ---------------------------------------------------------------------------
def run_tests():
    X = np.array([[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]])
    y = np.array([0, 0, 0, 1, 1, 1])
    m = KNNClassifier(k=3).fit(X, y)
    assert list(m.predict([[0.2, 0.2], [5.5, 5.5]])) == [0, 1], "тест 1"
    assert np.allclose(m.predict_proba([[0, 0]]), [[1, 0]]), "тест 2"
    m1 = KNNClassifier(k=1, metric="manhattan").fit(X, y)
    assert list(m1.predict(X)) == list(y), "тест 3: k=1 відтворює вибірку"
    try:
        KNNClassifier(k=0)
        raise AssertionError("тест 4")
    except ValueError:
        pass
    print("Модульні тести: 4/4 пройдено")


# ---------------------------------------------------------------------------
# 3. Допоміжна функція крос-валідації
# ---------------------------------------------------------------------------
def cv_accuracy(X, y, k, metric="euclidean", weights="uniform", folds=10, scale=True):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    acc = []
    for tr, va in skf.split(X, y):
        Xtr, Xva = X[tr], X[va]
        if scale:                       # scaler навчається тільки на train-фолді
            sc = StandardScaler().fit(Xtr)
            Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        m = KNNClassifier(k, metric, weights).fit(Xtr, y[tr])
        acc.append(np.mean(m.predict(Xva) == y[va]))
    return np.mean(acc), np.std(acc)


def main():
    run_tests()

    # --- Дані --------------------------------------------------------------
    data = load_breast_cancer()
    X, y = data.data, data.target            # 0 = malignant, 1 = benign
    y = 1 - y                                # перекодуємо: 1 = злоякісна (позитивний клас)
    names = data.feature_names
    print(f"\nПацієнтів: {X.shape[0]}, ознак: {X.shape[1]}")
    cnt = Counter(y)
    print(f"Злоякісна (1): {cnt[1]}  Доброякісна (0): {cnt[0]}")

    print("\nДіапазони деяких ознак (до масштабування):")
    for i in [0, 1, 3, 4, 9]:
        print(f"  {names[i]:<25} min={X[:, i].min():9.3f} max={X[:, i].max():9.3f}"
              f" mean={X[:, i].mean():9.3f}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"\nНавчальна вибірка: {len(y_tr)}, тестова: {len(y_te)}")

    # --- Рис.1 розподіл класів і двох ознак --------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(["Доброякісна", "Злоякісна"], [cnt[0], cnt[1]], color=["#4c9a6a", "#c8553d"])
    for i, v in enumerate([cnt[0], cnt[1]]):
        ax[0].text(i, v + 5, str(v), ha="center")
    ax[0].set_title("Розподіл пацієнтів за класами")
    ax[0].set_ylabel("Кількість пацієнтів")
    for c, col, lab in [(0, "#4c9a6a", "Доброякісна"), (1, "#c8553d", "Злоякісна")]:
        ax[1].scatter(X[y == c, 0], X[y == c, 27], s=12, alpha=.6, c=col, label=lab)
    ax[1].set_xlabel("mean radius"); ax[1].set_ylabel("worst concave points")
    ax[1].set_title("Пацієнти у просторі двох ознак"); ax[1].legend()
    plt.tight_layout(); plt.savefig(OUT + "fig1_data.png", dpi=150); plt.close()

    # --- Вплив масштабування ----------------------------------------------
    raw = cv_accuracy(X_tr, y_tr, 5, scale=False)
    scl = cv_accuracy(X_tr, y_tr, 5, scale=True)
    print(f"\nВплив масштабування (k=5, 10-fold CV):")
    print(f"  без StandardScaler: {raw[0]*100:.2f}% ± {raw[1]*100:.2f}")
    print(f"  з StandardScaler:   {scl[0]*100:.2f}% ± {scl[1]*100:.2f}")

    # --- Підбір k і метрики ------------------------------------------------
    ks = list(range(1, 32, 2))
    configs = [("euclidean", "uniform"), ("euclidean", "distance"),
               ("manhattan", "uniform"), ("manhattan", "distance")]
    results = {}
    for met, w in configs:
        results[(met, w)] = [cv_accuracy(X_tr, y_tr, k, met, w) for k in ks]

    print("\nТочність 10-fold CV, %:")
    print("  k  " + "".join(f"{m[:4]}/{w[:4]:>6} " for m, w in configs))
    for i, k in enumerate(ks):
        print(f"{k:3d}  " + "".join(f"{results[c][i][0]*100:11.2f} " for c in configs))

    best = max(((c, k, results[c][i][0], results[c][i][1])
                for c in configs for i, k in enumerate(ks)), key=lambda t: (t[2], -t[1]))
    (b_met, b_w), b_k, b_acc, b_std = best
    print(f"\nНайкраща конфігурація: k={b_k}, metric={b_met}, weights={b_w}, "
          f"CV={b_acc*100:.2f}% ± {b_std*100:.2f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    for c, st in zip(configs, ["-o", "--o", "-s", "--s"]):
        ax.plot(ks, [r[0] * 100 for r in results[c]], st, ms=4, label=f"{c[0]}, {c[1]}")
    ax.axvline(b_k, color="gray", ls=":", label=f"найкраще k = {b_k}")
    ax.set_xlabel("Кількість сусідів k"); ax.set_ylabel("Точність 10-fold CV, %")
    ax.set_title("Залежність точності KNN від k та метрики відстані")
    ax.grid(alpha=.3); ax.legend()
    plt.tight_layout(); plt.savefig(OUT + "fig2_k_selection.png", dpi=150); plt.close()

    # --- Фінальна модель на тесті -----------------------------------------
    sc = StandardScaler().fit(X_tr)
    Xtr_s, Xte_s = sc.transform(X_tr), sc.transform(X_te)
    model = KNNClassifier(b_k, b_met, b_w).fit(Xtr_s, y_tr)
    pred = model.predict(Xte_s)
    proba = model.predict_proba(Xte_s)[:, 1]
    cm = confusion_matrix(y_te, pred)
    metrics = dict(acc=accuracy_score(y_te, pred), prec=precision_score(y_te, pred),
                   rec=recall_score(y_te, pred), f1=f1_score(y_te, pred),
                   auc=roc_auc_score(y_te, proba))
    print("\nРезультат на тестовій вибірці (власний KNN):")
    print(f"  Accuracy  = {metrics['acc']*100:.2f}%")
    print(f"  Precision = {metrics['prec']*100:.2f}%")
    print(f"  Recall    = {metrics['rec']*100:.2f}%  (чутливість до злоякісних)")
    print(f"  F1        = {metrics['f1']*100:.2f}%")
    print(f"  ROC AUC   = {metrics['auc']:.4f}")
    print(f"  Матриця помилок [[TN FP],[FN TP]] = {cm.tolist()}")

    # --- Поріг рішення: пропущений рак (FN) небезпечніший за хибну тривогу -
    print("\nВплив порогу ймовірності злоякісності на помилки:")
    print("  мін. частка злоякісних сусідів  TN  FP  FN  TP  Recall%  Precision%")
    for thr in [0.2, 0.4, 0.6, 0.8, 1.0]:
        p = (proba >= thr - 1e-9).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, p).ravel()
        print(f"  {thr:31.1f} {tn:4d}{fp:4d}{fn:4d}{tp:4d}  {tp/(tp+fn)*100:7.2f}  {tp/(tp+fp)*100:9.2f}")

    # --- Порівняння з sklearn ---------------------------------------------
    sk = KNeighborsClassifier(n_neighbors=b_k, metric=b_met, weights=b_w).fit(Xtr_s, y_tr)
    sk_pred = sk.predict(Xte_s)
    agree = np.mean(sk_pred == pred)
    t0 = time.perf_counter()
    for _ in range(50): model.predict(Xte_s)
    t_own = (time.perf_counter() - t0) / 50 * 1000
    t0 = time.perf_counter()
    for _ in range(50): sk.predict(Xte_s)
    t_sk = (time.perf_counter() - t0) / 50 * 1000
    print(f"\nПорівняння з sklearn.KNeighborsClassifier:")
    print(f"  Accuracy sklearn = {accuracy_score(y_te, sk_pred)*100:.2f}%")
    print(f"  Збіг прогнозів   = {agree*100:.2f}%")
    print(f"  Час прогнозу 114 пацієнтів: власний {t_own:.2f} мс, sklearn {t_sk:.2f} мс")

    # --- Рис.3 матриця помилок + ROC --------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].imshow(cm, cmap="Blues")
    lab = ["Доброякісна", "Злоякісна"]
    ax[0].set_xticks([0, 1], lab); ax[0].set_yticks([0, 1], lab)
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[0].set_xlabel("Прогноз моделі"); ax[0].set_ylabel("Справжній діагноз")
    ax[0].set_title("Матриця помилок (тестова вибірка)")
    fpr, tpr, _ = roc_curve(y_te, proba)
    ax[1].plot(fpr, tpr, lw=2, label=f"KNN, AUC = {metrics['auc']:.4f}")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1, label="випадкове вгадування")
    ax[1].set_xlabel("False Positive Rate"); ax[1].set_ylabel("True Positive Rate (Recall)")
    ax[1].set_title("ROC-крива"); ax[1].legend(loc="lower right"); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT + "fig3_confusion_roc.png", dpi=150); plt.close()

    # --- Рис.4 межа рішень у просторі PCA ---------------------------------
    pca = PCA(n_components=2).fit(Xtr_s)
    P_tr, P_te = pca.transform(Xtr_s), pca.transform(Xte_s)
    m2 = KNNClassifier(b_k, b_met, b_w).fit(P_tr, y_tr)
    acc2 = np.mean(m2.predict(P_te) == y_te)
    xx, yy = np.meshgrid(np.linspace(P_tr[:, 0].min() - 1, P_tr[:, 0].max() + 1, 300),
                         np.linspace(P_tr[:, 1].min() - 1, P_tr[:, 1].max() + 1, 300))
    zz = m2.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(xx, yy, zz, levels=20, cmap="RdYlGn_r", alpha=.35)
    ax.contour(xx, yy, zz, levels=[.5], colors="k", linewidths=1.2)
    for c, col, lb in [(0, "#2e7d4f", "Доброякісна"), (1, "#b23a2a", "Злоякісна")]:
        ax.scatter(P_te[y_te == c, 0], P_te[y_te == c, 1], c=col, edgecolor="k", s=30, label=lb)
    ev = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% дисперсії)"); ax.set_ylabel(f"PC2 ({ev[1]:.1f}% дисперсії)")
    ax.set_title(f"Межа рішень KNN (k={b_k}) у просторі двох головних компонент")
    ax.legend()
    plt.tight_layout(); plt.savefig(OUT + "fig4_pca_boundary.png", dpi=150); plt.close()
    print(f"\nPCA: 2 компоненти пояснюють {ev.sum():.1f}% дисперсії, "
          f"точність KNN на 2 компонентах = {acc2*100:.2f}%")


if __name__ == "__main__":
    main()
