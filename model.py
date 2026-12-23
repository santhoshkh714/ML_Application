import numpy as np
import pandas as pd


def _trapz(y, x):
    """NumPy 1.x and 2.x compatible trapezoidal integration."""
    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = np.trapz
    return float(fn(y, x))


def _pairwise_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance matrix between rows of A and B."""
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
    return np.sqrt(d2)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(np.clip(shifted, -30.0, 30.0))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


class SimplePreprocessor:
    """Imputes missing values, scales numeric columns, and one-hot encodes categories."""

    def __init__(self):
        self.num_cols = []
        self.cat_cols = []
        self.num_medians = {}
        self.num_means = {}
        self.num_stds = {}
        self.cat_modes = {}
        self.cat_categories = {}
        self.feature_names_ = []

    def fit(self, X: pd.DataFrame):
        self.num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        self.feature_names_ = []

        for col in self.num_cols:
            s = pd.to_numeric(X[col], errors="coerce")
            median = float(s.median()) if not s.dropna().empty else 0.0
            filled = s.fillna(median).to_numpy(dtype=np.float64)
            mean = float(np.mean(filled))
            std = float(np.std(filled))
            if std < 1e-12:
                std = 1.0
            self.num_medians[col] = median
            self.num_means[col] = mean
            self.num_stds[col] = std
            self.feature_names_.append(col)

        for col in self.cat_cols:
            s = X[col].dropna().astype(str)
            mode = str(s.mode().iloc[0]) if not s.empty else ""
            cats = sorted(X[col].fillna(mode).astype(str).unique().tolist())
            self.cat_modes[col] = mode
            self.cat_categories[col] = cats
            for cat in cats:
                self.feature_names_.append(f"{col}_{cat}")

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        n = len(X)

        for col in self.num_cols:
            s = pd.to_numeric(X[col], errors="coerce").fillna(self.num_medians[col])
            vals = s.to_numpy(dtype=np.float64)
            scaled = (vals - self.num_means[col]) / self.num_stds[col]
            parts.append(scaled.reshape(n, 1))

        for col in self.cat_cols:
            vals = X[col].fillna(self.cat_modes[col]).astype(str).to_numpy()
            cats = self.cat_categories[col]
            ohe = np.zeros((n, len(cats)), dtype=np.float64)
            for j, cat in enumerate(cats):
                ohe[:, j] = (vals == cat).astype(np.float64)
            parts.append(ohe)

        if not parts:
            return np.zeros((n, 0), dtype=np.float64)
        return np.hstack(parts)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def get_feature_names_out(self) -> np.ndarray:
        return np.array(self.feature_names_, dtype=object)


class SimplePipeline:
    """Combines preprocessor and model (picklable with joblib)."""

    def __init__(self, preprocessor: SimplePreprocessor, model):
        self.preprocessor = preprocessor
        self.model = model
        self.named_steps = {"preprocessor": preprocessor, "model": model}

    def fit(self, X: pd.DataFrame, y):
        X_t = self.preprocessor.fit_transform(X)
        self.model.fit(X_t, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.preprocessor.transform(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self.model, "predict_proba"):
            raise AttributeError("Underlying model does not support predict_proba.")
        return self.model.predict_proba(self.preprocessor.transform(X))


def _encode_labels(y):
    arr = np.asarray(y)
    classes = sorted(pd.unique(arr).tolist())
    mapping = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([mapping[v] for v in arr], dtype=np.int64)
    return classes, y_idx


class LogisticRegressionModel:
    """Multinomial/Binary Logistic Regression trained with gradient descent."""

    def __init__(self, lr: float = 0.1, n_iter: int = 1000, reg: float = 0.01):
        self.lr = lr
        self.n_iter = n_iter
        self.reg = reg
        self.classes_ = []
        self.W = None
        self.b = None

    def fit(self, X: np.ndarray, y):
        self.classes_, y_idx = _encode_labels(y)
        n, d = X.shape
        k = len(self.classes_)
        Y = np.zeros((n, k), dtype=np.float64)
        Y[np.arange(n), y_idx] = 1.0

        self.W = np.zeros((d, k), dtype=np.float64)
        self.b = np.zeros(k, dtype=np.float64)

        for _ in range(self.n_iter):
            probs = _softmax(X @ self.W + self.b)
            diff = probs - Y
            grad_W = (X.T @ diff) / n + self.reg * self.W
            grad_b = np.mean(diff, axis=0)
            self.W -= self.lr * grad_W
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(X @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return np.array([self.classes_[i] for i in idx])


class KNNClassifierModel:
    """K-Nearest Neighbors Classifier using Euclidean distance."""

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = int(n_neighbors)
        self.classes_ = []
        self.X_train = None
        self.y_idx = None

    def fit(self, X: np.ndarray, y):
        self.classes_, self.y_idx = _encode_labels(y)
        self.X_train = np.asarray(X, dtype=np.float64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dists = _pairwise_distances(np.asarray(X, dtype=np.float64), self.X_train)
        k = max(1, min(self.n_neighbors, len(self.X_train)))
        n_classes = len(self.classes_)
        probs = np.zeros((len(X), n_classes), dtype=np.float64)
        for i in range(len(X)):
            nn_idx = np.argsort(dists[i])[:k]
            counts = np.bincount(self.y_idx[nn_idx], minlength=n_classes)
            probs[i] = counts / k
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return np.array([self.classes_[i] for i in idx])


class SVMClassifierModel:
    """Linear Support Vector Machine (hinge loss, One-vs-Rest for multiclass)."""

    def __init__(self, C: float = 1.0, n_iter: int = 600):
        self.C = float(max(C, 1e-4))
        self.n_iter = n_iter
        self.classes_ = []
        self.W = None
        self.b = None

    def _fit_binary(self, X: np.ndarray, y_bin: np.ndarray):
        n, d = X.shape
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        reg = 1.0 / (self.C * n)
        for epoch in range(self.n_iter):
            lr = 0.08 / (1.0 + 0.005 * epoch)
            margins = y_bin * (X @ w + b)
            active = margins < 1.0
            if np.any(active):
                grad_w = reg * w - (X[active].T @ y_bin[active]) / n
                grad_b = -np.sum(y_bin[active]) / n
            else:
                grad_w = reg * w
                grad_b = 0.0
            w -= lr * grad_w
            b -= lr * grad_b
        return w, b

    def fit(self, X: np.ndarray, y):
        self.classes_, y_idx = _encode_labels(y)
        k = len(self.classes_)
        d = X.shape[1]
        if k == 2:
            y_bin = np.where(y_idx == 1, 1.0, -1.0)
            w, b = self._fit_binary(X, y_bin)
            self.W = w.reshape(d, 1)
            self.b = np.array([b], dtype=np.float64)
        else:
            self.W = np.zeros((d, k), dtype=np.float64)
            self.b = np.zeros(k, dtype=np.float64)
            for c in range(k):
                y_bin = np.where(y_idx == c, 1.0, -1.0)
                w, b = self._fit_binary(X, y_bin)
                self.W[:, c] = w
                self.b[c] = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = X @ self.W + self.b
        if len(self.classes_) == 2:
            p1 = _sigmoid(scores[:, 0])
            return np.column_stack([1.0 - p1, p1])
        return _softmax(scores)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = X @ self.W + self.b
        if len(self.classes_) == 2:
            idx = (scores[:, 0] >= 0.0).astype(np.int64)
        else:
            idx = np.argmax(scores, axis=1)
        return np.array([self.classes_[i] for i in idx])


def _candidate_thresholds(vals: np.ndarray) -> np.ndarray:
    uniq = np.unique(vals)
    if len(uniq) <= 1:
        return np.array([], dtype=np.float64)
    if len(uniq) > 16:
        qs = np.quantile(vals, np.linspace(0.05, 0.95, 16))
        return np.unique(qs)
    return 0.5 * (uniq[:-1] + uniq[1:])


def _gini(y_idx: np.ndarray, n_classes: int) -> float:
    n = len(y_idx)
    if n == 0:
        return 0.0
    counts = np.bincount(y_idx, minlength=n_classes)
    p = counts / n
    return float(1.0 - np.sum(p * p))


class DecisionTreeClassifierModel:
    """CART Decision Tree Classifier using Gini impurity."""

    def __init__(self, max_depth=None, min_samples_split: int = 2, max_features=None, random_state: int = 42):
        self.max_depth = 12 if max_depth is None else int(max_depth)
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.classes_ = []
        self.tree_ = None
        self.feature_importances_ = None

    def _build(self, X: np.ndarray, y_idx: np.ndarray, depth: int, n_classes: int, rng, gains):
        counts = np.bincount(y_idx, minlength=n_classes)
        probs = counts / max(1, len(y_idx))
        if depth >= self.max_depth or len(y_idx) < self.min_samples_split or np.max(probs) == 1.0:
            return {"leaf": True, "probs": probs}

        n_samples, n_features = X.shape
        if self.max_features == "sqrt":
            k_feat = max(1, int(np.ceil(np.sqrt(n_features))))
            feats = rng.choice(n_features, size=k_feat, replace=False)
        else:
            feats = range(n_features)

        parent_gini = _gini(y_idx, n_classes)
        best_gain = 0.0
        best_feat = None
        best_thr = None
        best_mask = None

        for feat in feats:
            col = X[:, feat]
            for thr in _candidate_thresholds(col):
                left_mask = col <= thr
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue
                g_left = _gini(y_idx[left_mask], n_classes)
                g_right = _gini(y_idx[~left_mask], n_classes)
                gain = parent_gini - (n_left * g_left + n_right * g_right) / n_samples
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(feat)
                    best_thr = float(thr)
                    best_mask = left_mask

        if best_feat is None:
            return {"leaf": True, "probs": probs}

        gains[best_feat] += best_gain * n_samples
        left = self._build(X[best_mask], y_idx[best_mask], depth + 1, n_classes, rng, gains)
        right = self._build(X[~best_mask], y_idx[~best_mask], depth + 1, n_classes, rng, gains)
        return {"leaf": False, "feat": best_feat, "thr": best_thr, "left": left, "right": right}

    def fit(self, X: np.ndarray, y):
        self.classes_, y_idx = _encode_labels(y)
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        gains = np.zeros(X.shape[1], dtype=np.float64)
        self.tree_ = self._build(X, y_idx, 0, len(self.classes_), rng, gains)
        total = np.sum(gains)
        self.feature_importances_ = gains / total if total > 0 else gains
        return self

    def _predict_one(self, node, row):
        while not node["leaf"]:
            node = node["left"] if row[node["feat"]] <= node["thr"] else node["right"]
        return node["probs"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_one(self.tree_, row) for row in X], dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return np.array([self.classes_[i] for i in idx])


class RandomForestClassifierModel:
    """Bagged ensemble of Decision Tree Classifiers."""

    def __init__(self, n_estimators: int = 100, max_depth=None, random_state: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.random_state = random_state
        self.classes_ = []
        self.trees_ = []
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y):
        self.classes_, y_idx = _encode_labels(y)
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp = np.zeros(X.shape[1], dtype=np.float64)

        for i in range(self.n_estimators):
            sample_idx = rng.integers(0, n, size=n)
            tree = DecisionTreeClassifierModel(
                max_depth=self.max_depth,
                max_features="sqrt",
                random_state=self.random_state + i + 1,
            )
            tree.classes_ = self.classes_
            gains = np.zeros(X.shape[1], dtype=np.float64)
            tree_rng = np.random.default_rng(self.random_state + i + 1)
            tree.tree_ = tree._build(X[sample_idx], y_idx[sample_idx], 0, len(self.classes_), tree_rng, gains)
            total = np.sum(gains)
            if total > 0:
                imp += gains / total
            self.trees_.append(tree)

        total_imp = np.sum(imp)
        self.feature_importances_ = imp / total_imp if total_imp > 0 else imp
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.mean([t.predict_proba(X) for t in self.trees_], axis=0)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return np.array([self.classes_[i] for i in idx])


class LinearRegressionModel:
    """Ordinary Least Squares Linear Regression."""

    def __init__(self):
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X: np.ndarray, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        X_b = np.column_stack([np.ones(len(X)), X])
        weights, *_ = np.linalg.lstsq(X_b, y, rcond=None)
        self.intercept_ = float(weights[0])
        self.coef_ = weights[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_


class RidgeRegressionModel:
    """L2-regularized Linear Regression (closed-form solution)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X: np.ndarray, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        X_b = np.column_stack([np.ones(len(X)), X])
        reg = np.eye(X_b.shape[1], dtype=np.float64) * self.alpha
        reg[0, 0] = 0.0
        A = X_b.T @ X_b + reg
        b = X_b.T @ y
        try:
            weights = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            weights, *_ = np.linalg.lstsq(A, b, rcond=None)
        self.intercept_ = float(weights[0])
        self.coef_ = weights[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_


class SVRModel:
    """Linear Support Vector Regression with epsilon-insensitive loss."""

    def __init__(self, C: float = 1.0, epsilon: float = 0.1, n_iter: int = 800):
        self.C = float(max(C, 1e-4))
        self.epsilon = float(epsilon)
        self.n_iter = n_iter
        self.w = None
        self.b = 0.0
        self.y_mean = 0.0
        self.y_std = 1.0

    def fit(self, X: np.ndarray, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y))
        if self.y_std < 1e-12:
            self.y_std = 1.0
        y_s = (y - self.y_mean) / self.y_std

        n, d = X.shape
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        reg = 1.0 / (self.C * n)

        for epoch in range(self.n_iter):
            lr = 0.08 / (1.0 + 0.005 * epoch)
            err = (X @ w + b) - y_s
            pos = err > self.epsilon
            neg = err < -self.epsilon
            coeff = pos.astype(np.float64) - neg.astype(np.float64)
            grad_w = reg * w + (X.T @ coeff) / n
            grad_b = float(np.mean(coeff))
            w -= lr * grad_w
            b -= lr * grad_b

        self.w = w
        self.b = b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred_s = np.asarray(X, dtype=np.float64) @ self.w + self.b
        return pred_s * self.y_std + self.y_mean


class DecisionTreeRegressorModel:
    """CART Decision Tree Regressor minimizing variance (MSE)."""

    def __init__(self, max_depth=None, min_samples_split: int = 4, max_features=None, random_state: int = 42):
        self.max_depth = 10 if max_depth is None else int(max_depth)
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.tree_ = None
        self.feature_importances_ = None

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, rng, gains):
        mean_val = float(np.mean(y))
        parent_var = float(np.var(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split or parent_var < 1e-12:
            return {"leaf": True, "val": mean_val}

        n_samples, n_features = X.shape
        if self.max_features == "frac":
            k_feat = max(1, int(np.ceil(n_features * 0.75)))
            feats = rng.choice(n_features, size=k_feat, replace=False)
        else:
            feats = range(n_features)

        best_gain = 0.0
        best_feat = None
        best_thr = None
        best_mask = None

        for feat in feats:
            col = X[:, feat]
            for thr in _candidate_thresholds(col):
                left_mask = col <= thr
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue
                v_left = float(np.var(y[left_mask]))
                v_right = float(np.var(y[~left_mask]))
                gain = parent_var - (n_left * v_left + n_right * v_right) / n_samples
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(feat)
                    best_thr = float(thr)
                    best_mask = left_mask

        if best_feat is None:
            return {"leaf": True, "val": mean_val}

        gains[best_feat] += best_gain * n_samples
        left = self._build(X[best_mask], y[best_mask], depth + 1, rng, gains)
        right = self._build(X[~best_mask], y[~best_mask], depth + 1, rng, gains)
        return {"leaf": False, "feat": best_feat, "thr": best_thr, "left": left, "right": right}

    def fit(self, X: np.ndarray, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        gains = np.zeros(X.shape[1], dtype=np.float64)
        self.tree_ = self._build(X, y, 0, rng, gains)
        total = np.sum(gains)
        self.feature_importances_ = gains / total if total > 0 else gains
        return self

    def _predict_one(self, node, row) -> float:
        while not node["leaf"]:
            node = node["left"] if row[node["feat"]] <= node["thr"] else node["right"]
        return node["val"]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_one(self.tree_, row) for row in X], dtype=np.float64)


class RandomForestRegressorModel:
    """Bagged ensemble of Decision Tree Regressors."""

    def __init__(self, n_estimators: int = 100, max_depth=None, random_state: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees_ = []
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp = np.zeros(X.shape[1], dtype=np.float64)

        for i in range(self.n_estimators):
            sample_idx = rng.integers(0, n, size=n)
            tree = DecisionTreeRegressorModel(
                max_depth=self.max_depth,
                max_features="frac",
                random_state=self.random_state + i + 1,
            )
            gains = np.zeros(X.shape[1], dtype=np.float64)
            tree_rng = np.random.default_rng(self.random_state + i + 1)
            tree.tree_ = tree._build(X[sample_idx], y[sample_idx], 0, tree_rng, gains)
            total = np.sum(gains)
            if total > 0:
                imp += gains / total
            self.trees_.append(tree)

        total_imp = np.sum(imp)
        self.feature_importances_ = imp / total_imp if total_imp > 0 else imp
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([t.predict(X) for t in self.trees_], axis=0)


class KMeansModel:
    """K-Means Clustering with K-Means++ initialization."""

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, n_init: int = 5, random_state: int = 42):
        self.n_clusters = int(n_clusters)
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = 0.0

    def _init_plusplus(self, X: np.ndarray, k: int, rng) -> np.ndarray:
        n = len(X)
        centers = [X[rng.integers(0, n)]]
        for _ in range(1, k):
            dists = _pairwise_distances(X, np.array(centers))
            min_d2 = np.min(dists, axis=1) ** 2
            total = np.sum(min_d2)
            if total <= 1e-12:
                centers.append(X[rng.integers(0, n)])
            else:
                probs = min_d2 / total
                centers.append(X[rng.choice(n, p=probs)])
        return np.array(centers, dtype=np.float64)

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        k = max(1, min(self.n_clusters, n))
        best_inertia = np.inf
        best_centers = None
        best_labels = None

        for run in range(self.n_init):
            rng = np.random.default_rng(self.random_state + run)
            centers = self._init_plusplus(X, k, rng)
            labels = np.zeros(n, dtype=np.int64)
            for _ in range(self.max_iter):
                dists = _pairwise_distances(X, centers)
                new_labels = np.argmin(dists, axis=1)
                if np.array_equal(new_labels, labels):
                    break
                labels = new_labels
                for c in range(k):
                    mask = labels == c
                    if np.any(mask):
                        centers[c] = np.mean(X[mask], axis=0)
            inertia = float(np.sum((X - centers[labels]) ** 2))
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists = _pairwise_distances(np.asarray(X, dtype=np.float64), self.cluster_centers_)
        return np.argmin(dists, axis=1)


def _silhouette_score(X: np.ndarray, labels: np.ndarray):
    unique = np.unique(labels)
    n = len(X)
    if len(unique) <= 1 or len(unique) >= n:
        return None
    dists = _pairwise_distances(X, X)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        same = labels == labels[i]
        same_count = int(np.sum(same)) - 1
        if same_count <= 0:
            scores[i] = 0.0
            continue
        a_i = float(np.sum(dists[i, same]) / same_count)
        b_i = np.inf
        for c in unique:
            if c == labels[i]:
                continue
            other = labels == c
            b_i = min(b_i, float(np.mean(dists[i, other])))
        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0 else 0.0
    return float(np.mean(scores))


def _pca_2d(X: np.ndarray) -> np.ndarray:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    if Xc.shape[1] == 0:
        return np.zeros((len(X), 2), dtype=np.float64)
    if Xc.shape[1] == 1:
        return np.column_stack([Xc[:, 0], np.zeros(len(X), dtype=np.float64)])
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ vt[:2].T
    if coords.shape[1] == 1:
        coords = np.column_stack([coords[:, 0], np.zeros(len(X), dtype=np.float64)])
    return coords


def _train_test_split(X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int = 42, stratify=None):
    rng = np.random.default_rng(random_state)
    n = len(X)
    if stratify is not None:
        train_idx, test_idx = [], []
        vals = np.asarray(stratify)
        for cls in pd.unique(vals):
            idx = np.where(vals == cls)[0]
            rng.shuffle(idx)
            n_t = max(1, int(round(len(idx) * test_size)))
            if n_t >= len(idx) and len(idx) >= 2:
                n_t = len(idx) - 1
            test_idx.extend(idx[:n_t].tolist())
            train_idx.extend(idx[n_t:].tolist())
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)
    else:
        idx = np.arange(n)
        rng.shuffle(idx)
        n_t = max(1, min(n - 1, int(round(n * test_size))))
        test_idx = idx[:n_t].tolist()
        train_idx = idx[n_t:].tolist()
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def _confusion_matrix(y_true, y_pred, labels) -> np.ndarray:
    k = len(labels)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((k, k), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        if yt in idx_map and yp in idx_map:
            cm[idx_map[yt], idx_map[yp]] += 1
    return cm


def _classification_metrics(cm: np.ndarray) -> dict:
    total = np.sum(cm)
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0
    supports = np.sum(cm, axis=1)
    tp = np.diag(cm)
    pred_pos = np.sum(cm, axis=0)

    prec_c = np.where(pred_pos > 0, tp / np.maximum(pred_pos, 1), 0.0)
    rec_c = np.where(supports > 0, tp / np.maximum(supports, 1), 0.0)
    f1_c = np.where(
        (prec_c + rec_c) > 0,
        2.0 * prec_c * rec_c / np.maximum(prec_c + rec_c, 1e-12),
        0.0,
    )

    weights = supports / total if total > 0 else np.zeros_like(supports, dtype=np.float64)
    return {
        "Accuracy": accuracy,
        "Precision": float(np.sum(weights * prec_c)),
        "Recall": float(np.sum(weights * rec_c)),
        "F1 Score": float(np.sum(weights * f1_c)),
    }


def _roc_curve_and_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> dict:
    order = np.argsort(-y_score)
    y_sorted = y_true_bin[order]
    n_pos = int(np.sum(y_sorted == 1))
    n_neg = int(np.sum(y_sorted == 0))
    if n_pos == 0 or n_neg == 0:
        fpr = np.array([0.0, 1.0])
        tpr = np.array([0.0, 1.0])
        return {"fpr": fpr, "tpr": tpr, "auc": 0.5}

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    return {"fpr": fpr, "tpr": tpr, "auc": _trapz(tpr, fpr)}


def get_models(task: str, params: dict) -> dict:
    """Return available pure-NumPy ML algorithms for the selected task."""
    if task == "Classification":
        return {
            "Logistic Regression": LogisticRegressionModel(),
            "Random Forest": RandomForestClassifierModel(
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", None),
                random_state=42,
            ),
            "SVM": SVMClassifierModel(C=params.get("C", 1.0)),
            "KNN": KNNClassifierModel(n_neighbors=params.get("n_neighbors", 5)),
            "Decision Tree": DecisionTreeClassifierModel(
                max_depth=params.get("max_depth", None), random_state=42
            ),
        }
    elif task == "Regression":
        return {
            "Linear Regression": LinearRegressionModel(),
            "Ridge Regression": RidgeRegressionModel(alpha=params.get("alpha", 1.0)),
            "Random Forest Regressor": RandomForestRegressorModel(
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", None),
                random_state=42,
            ),
            "SVR": SVRModel(C=params.get("C", 1.0)),
        }
    return {}


def train_and_evaluate_supervised(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    task: str,
    model_name: str,
    test_size: float,
    params: dict,
) -> dict:
    """Split data, train selected pipeline, and compute metrics + plot data."""
    data = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    X = data[feature_cols]
    y = data[target_col]

    stratify = None
    if task == "Classification" and y.nunique() > 1 and y.value_counts().min() >= 2:
        stratify = y

    X_train, X_test, y_train, y_test = _train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    preprocessor = SimplePreprocessor()
    model = get_models(task, params)[model_name]
    pipeline = SimplePipeline(preprocessor, model)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    results = {
        "pipeline": pipeline,
        "y_test": y_test,
        "y_pred": y_pred,
        "labels": sorted(y.unique().tolist()) if task == "Classification" else None,
        "predictions_df": pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred}),
    }

    if task == "Classification":
        cm = _confusion_matrix(y_test.values, y_pred, results["labels"])
        results["confusion_matrix"] = cm
        results["metrics"] = _classification_metrics(cm)

        if len(results["labels"]) == 2 and hasattr(model, "predict_proba"):
            pos_label = results["labels"][1]
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            y_bin = (y_test.values == pos_label).astype(np.int64)
            results["roc"] = _roc_curve_and_auc(y_bin, y_prob)
    else:
        yt = y_test.to_numpy(dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        err = yt - yp
        mae = float(np.mean(np.abs(err)))
        mse = float(np.mean(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else 0.0
        results["metrics"] = {
            "MAE": mae,
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2 Score": r2,
        }

    trained_model = pipeline.named_steps["model"]
    if hasattr(trained_model, "feature_importances_") and trained_model.feature_importances_ is not None:
        names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        results["feature_importance"] = (
            pd.DataFrame({
                "Feature": names,
                "Importance": trained_model.feature_importances_,
            })
            .sort_values("Importance", ascending=False)
            .head(15)
        )

    return results


def train_and_evaluate_clustering(
    df: pd.DataFrame, feature_cols: list, n_clusters: int
) -> dict:
    """Run K-Means clustering, elbow analysis, and 2D PCA projection."""
    X = df[feature_cols].copy()
    preprocessor = SimplePreprocessor()
    X_processed = preprocessor.fit_transform(X)

    kmeans = KMeansModel(n_clusters=n_clusters, random_state=42, n_init=5)
    clusters = kmeans.fit_predict(X_processed)
    sil_score = _silhouette_score(X_processed, clusters)

    max_k = min(10, len(X_processed))
    k_values = list(range(1, max_k + 1))
    inertias = []
    for k in k_values:
        km = KMeansModel(n_clusters=k, random_state=42, n_init=3)
        km.fit(X_processed)
        inertias.append(km.inertia_)

    coords = _pca_2d(X_processed)
    out_df = df.copy()
    out_df["Cluster"] = clusters

    return {
        "metrics": {
            "Clusters (k)": n_clusters,
            "Silhouette Score": sil_score,
            "Inertia": kmeans.inertia_,
        },
        "clusters": clusters,
        "pca_coords": coords,
        "elbow": (k_values, inertias),
        "clustered_df": out_df,
        "pipeline": SimplePipeline(preprocessor, kmeans),
    }