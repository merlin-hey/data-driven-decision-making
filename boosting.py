"""A compact, educational gradient boosting classifier.

The implementation is intentionally self contained.  It supports the API used
by the practical assignment: logistic/focal losses, validation monitoring,
target encoding, sampling, quantisation, DART and two feature-importance
definitions.  The default base learner remains ``DecisionTreeRegressor`` so
that the first part of the assignment is easy to compare with sklearn.
"""

from __future__ import annotations

from collections import defaultdict
from inspect import signature
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
from tqdm.auto import tqdm


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


class _GradientTree:
    """Small second-order regression tree used for the L2 section.

    Splits are selected directly from gradient and Hessian sums.  Numeric
    features use threshold splits; encoded categorical features can use a
    one-category-vs-rest split.  The implementation deliberately limits the
    number of candidate thresholds on very high-cardinality columns, which
    keeps Colab runs practical without changing the criterion.
    """

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_leaf: int = 1,
        l2: float = 1.0,
        max_features: int | None = None,
        categorical_features: Iterable[int] | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.l2 = max(0.0, float(l2))
        self.max_features = max_features
        self.categorical_features = set(categorical_features or ())
        self.random_state = random_state
        self.nodes: list[dict] = []
        self._rng = np.random.default_rng(random_state)

    @staticmethod
    def _gain(gl, hl, gr, hr, gm, hm, l2):
        return (gl * gl / (hl + l2) + gr * gr / (hr + l2) - gm * gm / (hm + l2))

    def fit(self, X, grad, hess, sample_weight=None):
        X = np.asarray(X, dtype=float)
        grad = np.asarray(grad, dtype=float)
        hess = np.maximum(np.asarray(hess, dtype=float), 1e-8)
        if sample_weight is None:
            sample_weight = np.ones(X.shape[0], dtype=float)
        sample_weight = np.asarray(sample_weight, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.nodes = []

        def make_leaf(indices):
            w = sample_weight[indices]
            g = float(np.sum(w * grad[indices]))
            h = float(np.sum(w * hess[indices]))
            return {
                "feature": -1,
                "threshold": None,
                "categorical": False,
                "left": -1,
                "right": -1,
                # ``grad`` is the anti-gradient passed by Boosting, so the
                # Newton leaf output has the positive anti-gradient sign.
                "value": g / max(h + self.l2, 1e-8),
                "gain": 0.0,
            }

        def best_split(indices):
            if len(indices) < 2 * self.min_samples_leaf:
                return None
            all_features = np.arange(self.n_features_in_)
            if self.max_features is not None and self.max_features < len(all_features):
                features = self._rng.choice(all_features, self.max_features, replace=False)
            else:
                features = all_features
            w = sample_weight[indices]
            gm = float(np.sum(w * grad[indices]))
            hm = float(np.sum(w * hess[indices]))
            best = None

            for feature in features:
                values = X[indices, feature]
                finite = np.isfinite(values)
                if not np.any(finite):
                    continue
                local = indices[finite]
                vals = values[finite]
                unique = np.unique(vals)
                if len(unique) < 2:
                    continue

                if feature in self.categorical_features:
                    candidates = unique
                    if len(candidates) > 32:
                        counts = np.array([(vals == v).sum() for v in candidates])
                        candidates = candidates[np.argsort(counts)[-32:]]
                    for threshold in candidates:
                        left_mask = vals == threshold
                        left = local[left_mask]
                        right = np.concatenate([local[~left_mask], indices[~finite]])
                        if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                            continue
                        wl, wr = sample_weight[left], sample_weight[right]
                        gl = float(np.sum(wl * grad[left]))
                        hl = float(np.sum(wl * hess[left]))
                        gr = float(np.sum(wr * grad[right]))
                        hr = float(np.sum(wr * hess[right]))
                        gain = self._gain(gl, hl, gr, hr, gm, hm, self.l2)
                        if best is None or gain > best[0]:
                            best = (gain, int(feature), threshold, True, left, right)
                    continue

                order = np.argsort(vals)
                sorted_vals = vals[order]
                sorted_indices = local[order]
                if len(unique) > 128:
                    cut_positions = np.unique(
                        np.linspace(self.min_samples_leaf, len(sorted_indices) - self.min_samples_leaf, 128).astype(int)
                    )
                else:
                    cut_positions = np.arange(self.min_samples_leaf, len(sorted_indices) - self.min_samples_leaf + 1)
                sw = sample_weight[sorted_indices]
                cg = np.cumsum(sw * grad[sorted_indices])
                ch = np.cumsum(sw * hess[sorted_indices])
                for position in cut_positions:
                    if position >= len(sorted_indices):
                        continue
                    if sorted_vals[position - 1] == sorted_vals[position]:
                        continue
                    left = sorted_indices[:position]
                    right = np.concatenate([sorted_indices[position:], indices[~finite]])
                    if len(right) < self.min_samples_leaf:
                        continue
                    gl = float(cg[position - 1])
                    hl = float(ch[position - 1])
                    gr = gm - gl
                    hr = hm - hl
                    gain = self._gain(gl, hl, gr, hr, gm, hm, self.l2)
                    threshold = float((sorted_vals[position - 1] + sorted_vals[position]) / 2.0)
                    if best is None or gain > best[0]:
                        best = (gain, int(feature), threshold, False, left, right)
            return best if best is not None and best[0] > 1e-12 else None

        def grow(indices, depth):
            node_index = len(self.nodes)
            self.nodes.append({})
            split = None if depth >= self.max_depth else best_split(indices)
            if split is None:
                self.nodes[node_index] = make_leaf(indices)
                return node_index
            gain, feature, threshold, categorical, left, right = split
            left_node = grow(left, depth + 1)
            right_node = grow(right, depth + 1)
            self.nodes[node_index] = {
                "feature": feature,
                "threshold": threshold,
                "categorical": categorical,
                "left": left_node,
                "right": right_node,
                "value": 0.0,
                "gain": float(gain),
            }
            return node_index

        grow(np.arange(X.shape[0]), 0)
        self.feature_importances_gain_ = np.zeros(self.n_features_in_, dtype=float)
        self.feature_importances_split_ = np.zeros(self.n_features_in_, dtype=float)
        for node in self.nodes:
            if node["feature"] >= 0:
                self.feature_importances_gain_[node["feature"]] += node["gain"]
                self.feature_importances_split_[node["feature"]] += 1.0
        total = self.feature_importances_gain_.sum()
        self.feature_importances_ = (
            self.feature_importances_gain_ / total if total > 0 else self.feature_importances_split_
        )
        total_split = self.feature_importances_split_.sum()
        if total_split > 0:
            self.feature_importances_split_ /= total_split
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        result = np.zeros(X.shape[0], dtype=float)
        stack = [(0, np.arange(X.shape[0]))]
        while stack:
            node_index, indices = stack.pop()
            node = self.nodes[node_index]
            if node["feature"] < 0:
                result[indices] = node["value"]
                continue
            values = X[indices, node["feature"]]
            if node["categorical"]:
                left_mask = values == node["threshold"]
            else:
                left_mask = np.isfinite(values) & (values <= node["threshold"])
            if np.any(left_mask):
                stack.append((node["left"], indices[left_mask]))
            if np.any(~left_mask):
                stack.append((node["right"], indices[~left_mask]))
        return result


class Boosting(ClassifierMixin, BaseEstimator):
    """Gradient boosting for binary classification."""

    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: dict | None = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = True,
        early_stopping_rounds: int | None = None,
        eval_metric: str | None = None,
        cat_features: Iterable[int] | None = None,
        ordered: bool = False,
        l2: float = 0.0,
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        bootstrap_type: str | None = "Bernoulli",
        rsm: float = 1.0,
        goss: bool = False,
        goss_k: float = 0.2,
        quantization_type: str | None = None,
        nbins: int = 255,
        dart: bool = False,
        dropout_rate: float = 0.05,
        loss: str = "BCE",
        focal_gamma: float = 2.0,
    ) -> None:
        self.base_model_class = base_model_class
        # Keep constructor parameters unchanged so sklearn.clone and
        # CalibratedClassifierCV can safely recreate the estimator.
        self.base_model_params = base_model_params
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.cat_features = cat_features
        self.ordered = bool(ordered)
        self.l2 = float(l2)
        self.subsample = float(subsample)
        self.bagging_temperature = float(bagging_temperature)
        self.bootstrap_type = bootstrap_type
        self.rsm = float(rsm)
        self.goss = bool(goss)
        self.goss_k = float(goss_k)
        self.quantization_type = quantization_type
        self.nbins = int(nbins)
        self.dart = bool(dart)
        self.dropout_rate = float(dropout_rate)
        self.loss = loss
        self.focal_gamma = float(focal_gamma)
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must belong to (0, 1]")
        self._reset_state()

    def _reset_state(self):
        self.models = []
        self.gammas = []
        self.feature_indices = []
        self.history = defaultdict(list)
        self._fitted = False
        self._rng = np.random.default_rng(self.random_state)
        self._numeric_fill = {}
        self._importance_X = None
        self._importance_y = None

    @staticmethod
    def _to_margin_targets(y):
        y = np.asarray(y)
        values = np.unique(y)
        if set(values.tolist()) <= {-1, 1}:
            return y.astype(float)
        if len(values) != 2:
            raise ValueError("Boosting supports exactly two classes")
        return np.where(y == values[-1], 1.0, -1.0)

    def loss_fn(self, y, z):
        y = np.asarray(y, dtype=float)
        z = np.asarray(z, dtype=float)
        margin = y * z
        loss_name = str(self.loss).upper()
        if loss_name in {"BCE", "LOGLOSS", "LOGISTIC"}:
            return float(np.mean(np.logaddexp(0.0, -margin)))
        if loss_name != "FOCAL":
            raise ValueError("loss must be 'BCE' or 'Focal'")
        p = _sigmoid(margin)
        return float(np.mean(-np.power(1.0 - p, self.focal_gamma) * np.log(np.clip(p, 1e-15, 1.0))))

    def grad_fn(self, y, z):
        y = np.asarray(y, dtype=float)
        margin = y * np.asarray(z, dtype=float)
        p = _sigmoid(margin)
        loss_name = str(self.loss).upper()
        if loss_name in {"BCE", "LOGLOSS", "LOGISTIC"}:
            return -y * (1.0 - p)
        q = 1.0 - p
        d_margin = np.power(q, self.focal_gamma) * (self.focal_gamma * p * np.log(np.clip(p, 1e-15, 1.0)) - q)
        return y * d_margin

    def hess_fn(self, y, z):
        y = np.asarray(y, dtype=float)
        margin = y * np.asarray(z, dtype=float)
        p = _sigmoid(margin)
        q = 1.0 - p
        loss_name = str(self.loss).upper()
        if loss_name in {"BCE", "LOGLOSS", "LOGISTIC"}:
            return np.maximum(p * q, 1e-6)
        gamma = self.focal_gamma
        a = gamma * p * np.log(np.clip(p, 1e-15, 1.0)) - q
        a_prime = gamma * p * q * (np.log(np.clip(p, 1e-15, 1.0)) + 1.0) + p * q
        hess = np.power(q, gamma) * (a_prime - gamma * p * a)
        return np.maximum(hess, 1e-6)

    def _fit_preprocessor(self, X, y):
        X = np.asarray(X, dtype=object)
        n, d = X.shape
        self.n_features_in_ = d
        raw_cat_features = () if self.cat_features is None else self.cat_features
        self.cat_features_ = set(int(i) for i in raw_cat_features)
        self._cat_maps = {}
        self._cat_prior = float(np.mean(y == 1))
        self._quantizer = {}
        transformed = np.zeros((n, d), dtype=float)

        for j in range(d):
            column = X[:, j]
            if j in self.cat_features_:
                if self.ordered:
                    sums, counts = {}, {}
                    values = np.empty(n, dtype=float)
                    seen_positive = 0.0
                    seen_total = 0.0
                    for i, value in enumerate(column):
                        key = self._category_key(value)
                        count = counts.get(key, 0.0)
                        past_prior = seen_positive / seen_total if seen_total else 0.5
                        values[i] = sums.get(key, 0.0) / count if count else past_prior
                        target = 1.0 if y[i] == 1 else 0.0
                        sums[key] = sums.get(key, 0.0) + target
                        counts[key] = count + 1.0
                        seen_positive += target
                        seen_total += 1.0
                    sums, counts = {}, {}
                    for value, target in zip(column, y):
                        key = self._category_key(value)
                        sums[key] = sums.get(key, 0.0) + (1.0 if target == 1 else 0.0)
                        counts[key] = counts.get(key, 0.0) + 1.0
                    self._cat_maps[j] = {key: sums[key] / counts[key] for key in counts}
                else:
                    sums, counts = {}, {}
                    for value, target in zip(column, y):
                        key = self._category_key(value)
                        sums[key] = sums.get(key, 0.0) + (1.0 if target == 1 else 0.0)
                        counts[key] = counts.get(key, 0.0) + 1.0
                    self._cat_maps[j] = {key: sums[key] / counts[key] for key in counts}
                    values = np.array(
                        [self._cat_maps[j].get(self._category_key(value), self._cat_prior) for value in column],
                        dtype=float,
                    )
                transformed[:, j] = values
                continue

            try:
                values = np.asarray(column, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Column {j} is non-numeric; add it to cat_features") from exc
            finite = np.isfinite(values)
            fill = float(np.nanmedian(values)) if np.any(finite) else 0.0
            self._numeric_fill[j] = fill
            values = np.where(finite, values, fill)
            if self.quantization_type is not None:
                thresholds = self._make_thresholds(values, y, self.quantization_type)
                self._quantizer[j] = thresholds
                values = np.searchsorted(thresholds, values, side="right").astype(float)
            transformed[:, j] = values
        return transformed

    def _make_thresholds(self, values, y, kind):
        kind = kind.lower()
        if self.nbins < 2:
            return np.array([], dtype=float)
        unique = np.unique(values)
        if len(unique) <= self.nbins:
            return (unique[:-1] + unique[1:]) / 2.0
        if kind == "uniform":
            return np.linspace(values.min(), values.max(), self.nbins + 1)[1:-1]
        if kind == "quantile":
            return np.unique(np.quantile(values, np.linspace(0, 1, self.nbins + 1)[1:-1]))
        if kind != "piecewise":
            raise ValueError("quantization_type must be None, uniform, quantile or piecewise")

        # Greedily split current bins by information gain. Prefix counts make
        # candidate scoring linear in the number of candidate borders rather
        # than repeatedly scanning the full column.
        order = np.argsort(values)
        sorted_values = values[order]
        sorted_positive = (y[order] == 1).astype(float)
        prefix_positive = np.r_[0.0, np.cumsum(sorted_positive)]
        boundaries = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
        if len(boundaries) > 256:
            boundaries = boundaries[np.linspace(0, len(boundaries) - 1, 256).astype(int)]
        selected_positions = []
        for _ in range(self.nbins - 1):
            best_gain, best_position = 0.0, None
            for position in boundaries:
                if position in selected_positions:
                    continue
                lower = max((value for value in selected_positions if value < position), default=0)
                upper = min((value for value in selected_positions if value > position), default=len(values))
                nl, nr = int(position - lower), int(upper - position)
                if nl == 0 or nr == 0:
                    continue
                pl = float(prefix_positive[position] - prefix_positive[lower])
                pr = float(prefix_positive[upper] - prefix_positive[position])
                parent_positive = pl + pr
                parent_entropy = self._entropy(parent_positive, nl + nr - parent_positive)
                gain = (nl + nr) * parent_entropy
                gain -= nl * self._entropy(pl, nl - pl) + nr * self._entropy(pr, nr - pr)
                gain /= len(values)
                if gain > best_gain:
                    best_gain, best_position = gain, position
            if best_position is None:
                break
            selected_positions.append(int(best_position))
        thresholds = [
            (sorted_values[position - 1] + sorted_values[position]) / 2.0
            for position in selected_positions
        ]
        return np.array(sorted(thresholds), dtype=float)

    @staticmethod
    def _gini(pos, neg):
        total = pos + neg
        if total <= 0:
            return 0.0
        p = pos / total
        return 2.0 * p * (1.0 - p)

    @staticmethod
    def _entropy(pos, neg):
        total = pos + neg
        if total <= 0:
            return 0.0
        probabilities = np.asarray([pos / total, neg / total], dtype=float)
        probabilities = probabilities[probabilities > 0]
        return float(-np.sum(probabilities * np.log2(probabilities)))

    def _transform(self, X):
        if not self._fitted:
            raise RuntimeError("Fit the model before transforming data")
        X = np.asarray(X, dtype=object)
        transformed = np.zeros((X.shape[0], self.n_features_in_), dtype=float)
        for j in range(self.n_features_in_):
            column = X[:, j]
            if j in self.cat_features_:
                mapping = self._cat_maps.get(j, {})
                transformed[:, j] = [
                    mapping.get(self._category_key(value), self._cat_prior) for value in column
                ]
            else:
                values = np.asarray(column, dtype=float)
                finite = np.isfinite(values)
                fill = self._numeric_fill.get(j, 0.0)
                values = np.where(finite, values, fill)
                if j in self._quantizer:
                    values = np.searchsorted(self._quantizer[j], values, side="right")
                transformed[:, j] = values
        return transformed

    @staticmethod
    def _category_key(value):
        if value is None or type(value).__name__ in {"NAType", "NaTType"}:
            return ("__missing__", "")
        try:
            unequal = np.asarray(value != value)
            if unequal.ndim == 0 and bool(unequal):
                return ("__missing__", "")
        except (TypeError, ValueError):
            pass
        return (type(value).__name__, str(value))

    def _make_model(self, seed):
        params = dict(self.base_model_params or {})
        if self.l2 != 0 and self.base_model_class is DecisionTreeRegressor:
            max_depth = params.pop("max_depth", 5)
            min_samples_leaf = params.pop("min_samples_leaf", 1)
            max_features = params.pop("max_features", None)
            if isinstance(max_features, float):
                max_features = max(1, int(max_features * max(1, self.n_features_in_)))
            return _GradientTree(
                max_depth=max_depth if max_depth is not None else 20,
                min_samples_leaf=min_samples_leaf,
                l2=self.l2,
                max_features=max_features,
                random_state=seed,
            )
        try:
            if "random_state" in signature(self.base_model_class).parameters:
                params.setdefault("random_state", seed)
        except (TypeError, ValueError):
            pass
        return self.base_model_class(**params)

    def _predict_model(self, model, X, features):
        return np.asarray(model.predict(X[:, features]), dtype=float)

    def _predict_margin(self, X, upto=None, indices=None):
        if upto is not None:
            indices = range(min(upto, len(self.models)))
        elif indices is None:
            indices = range(len(self.models))
        result = np.zeros(X.shape[0], dtype=float)
        for index in indices:
            result += self.learning_rate * self.gammas[index] * self._predict_model(
                self.models[index], X, self.feature_indices[index]
            )
        return result

    def _sample(self, anti_grad):
        n = len(anti_grad)
        if self.goss:
            top_n = max(1, int(self.goss_k * n))
            order = np.argsort(np.abs(anti_grad))[::-1]
            top = order[:top_n]
            rest = order[top_n:]
            keep_n = max(1, int(self.subsample * len(rest))) if len(rest) else 0
            small = self._rng.choice(rest, keep_n, replace=False) if keep_n else np.array([], dtype=int)
            indices = np.concatenate([top, small])
            weights = np.ones(len(indices), dtype=float)
            if keep_n and len(rest):
                weights[len(top):] = len(rest) / keep_n
            return indices, weights
        if self.bootstrap_type is None:
            return np.arange(n), np.ones(n, dtype=float)
        if self.bootstrap_type.lower() == "bernoulli":
            mask = self._rng.random(n) < np.clip(self.subsample, 0.0, 1.0)
            if mask.sum() < 2:
                mask[self._rng.choice(n, size=min(2, n), replace=False)] = True
            return np.flatnonzero(mask), np.ones(int(mask.sum()), dtype=float)
        if self.bootstrap_type.lower() == "bayesian":
            if self.bagging_temperature == 0:
                return np.arange(n), np.ones(n, dtype=float)
            weights = np.power(-np.log(np.clip(self._rng.random(n), 1e-12, 1.0)), self.bagging_temperature)
            return np.arange(n), weights
        raise ValueError("bootstrap_type must be Bernoulli, Bayesian or None")

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Add one boosting step from raw feature and target arrays."""
        if np.asarray(X).ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2D and contain the same number of rows as y")
        if not self._fitted:
            self.classes_ = np.unique(np.asarray(y))
            if len(self.classes_) != 2:
                raise ValueError("Boosting supports exactly two classes")
            y_margin = self._to_margin_targets(y)
            X_transformed = self._fit_preprocessor(X, y_margin)
            self._fitted = True
            self._importance_X = X_transformed
            self._importance_y = y_margin
            self._train_predictions = np.zeros(len(y_margin), dtype=float)
        else:
            X_transformed = self._transform(X)
            y_margin = self._to_margin_targets(y)
            if len(y_margin) != len(X_transformed):
                raise ValueError("X and y must contain the same number of rows")
            self._train_predictions = (
                self._predict_margin(X_transformed)
                if self.models else np.zeros(len(y_margin), dtype=float)
            )
        self._partial_fit_transformed(X_transformed, y_margin)

    def _partial_fit_transformed(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if not hasattr(self, "_train_predictions"):
            self._train_predictions = np.zeros(X.shape[0], dtype=float)
        current = self._train_predictions
        dropped = []
        if self.dart and self.models:
            dropped_count = max(1, int(round(self.dropout_rate * len(self.models))))
            dropped = set(self._rng.choice(len(self.models), dropped_count, replace=False).tolist())
            kept = [i for i in range(len(self.models)) if i not in dropped]
            dropped = sorted(dropped)
            current_for_grad = self._predict_margin(X, indices=kept)
        else:
            current_for_grad = current

        anti_grad = -self.grad_fn(y, current_for_grad)
        hess = self.hess_fn(y, current_for_grad)
        row_indices, row_weights = self._sample(anti_grad)
        feature_count = X.shape[1]
        feature_n = max(1, int(round(self.rsm * feature_count)))
        if feature_n < feature_count:
            features = np.sort(self._rng.choice(feature_count, feature_n, replace=False))
        else:
            features = np.arange(feature_count)
        model = self._make_model(int(self._rng.integers(0, 2**31 - 1)))
        X_fit = X[row_indices][:, features]
        if isinstance(model, _GradientTree):
            model.fit(X_fit, anti_grad[row_indices], hess[row_indices], row_weights)
        else:
            fit_y = anti_grad[row_indices]
            try:
                model.fit(X_fit, fit_y, sample_weight=row_weights)
            except TypeError:
                model.fit(X_fit, fit_y)
        new_predictions = self._predict_model(model, X, features)
        if self.dart and dropped:
            share = 1.0 / (len(dropped) + 1.0)
            for index in dropped:
                self.gammas[index] *= 1.0 - share
            gamma = share if self.l2 != 0 else share * self._find_optimal_gamma(
                y, current_for_grad, new_predictions
            )
        else:
            gamma = 1.0 if self.l2 != 0 else self._find_optimal_gamma(y, current, new_predictions)
        self.models.append(model)
        self.gammas.append(float(gamma))
        self.feature_indices.append(np.asarray(features, dtype=int))
        self._train_predictions = self._predict_margin(X)
        self.history["train_loss"].append(self.loss_fn(y, self._train_predictions))
        self.history["train_roc_auc"].append(roc_auc_score(y == 1, _sigmoid(self._train_predictions)))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        use_best_model: bool = False,
    ):
        self._reset_state()
        y_train_array = np.asarray(y_train)
        self.classes_ = np.unique(y_train_array)
        if len(self.classes_) != 2:
            raise ValueError("Boosting supports exactly two classes")
        y_margin = self._to_margin_targets(y_train_array)
        X_train_transformed = self._fit_preprocessor(X_train, y_margin)
        self._fitted = True
        X_valid_transformed, y_valid_margin = None, None
        if eval_set is not None:
            X_valid_transformed = self._transform(eval_set[0])
            y_valid_margin = self._to_margin_targets(eval_set[1])
        self._train_predictions = np.zeros(X_train_transformed.shape[0], dtype=float)
        self._importance_X = X_train_transformed
        self._importance_y = y_margin
        iterator = range(self.n_estimators)
        if self.verbose:
            iterator = tqdm(iterator, desc="Boosting", leave=False)
        metric_key = self.eval_metric
        if metric_key is None:
            metric_key = "valid_roc_auc" if X_valid_transformed is not None else "train_loss"
        maximize_metric = "auc" in metric_key.lower() or "score" in metric_key.lower()
        best_value = -np.inf if maximize_metric else np.inf
        best_iteration = -1
        stale = 0
        for _ in iterator:
            self._partial_fit_transformed(X_train_transformed, y_margin)
            if X_valid_transformed is not None:
                valid_margin = self._predict_margin(X_valid_transformed)
                self.history["valid_loss"].append(self.loss_fn(y_valid_margin, valid_margin))
                self.history["valid_roc_auc"].append(
                    roc_auc_score(y_valid_margin == 1, _sigmoid(valid_margin))
                )
            if metric_key not in self.history:
                if self.early_stopping_rounds:
                    raise ValueError(f"eval_metric {metric_key!r} is not available in history")
                continue
            if self.early_stopping_rounds is not None and self.early_stopping_rounds > 0:
                value = self.history[metric_key][-1]
                improved = value > best_value + 1e-12 if maximize_metric else value < best_value - 1e-12
                if improved:
                    best_value = value
                    best_iteration = len(self.models) - 1
                    stale = 0
                else:
                    stale += 1
                if stale >= self.early_stopping_rounds:
                    break
        if use_best_model and best_iteration >= 0:
            keep = best_iteration + 1
            self.models = self.models[:keep]
            self.gammas = self.gammas[:keep]
            self.feature_indices = self.feature_indices[:keep]
            for key in self.history:
                self.history[key] = self.history[key][:keep]
        for key in self.history:
            self.history[key] = np.asarray(self.history[key])
        self.best_iteration_ = best_iteration
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Fit the model before prediction")
        X_transformed = self._transform(X)
        margin = self._predict_margin(X_transformed)
        positive = _sigmoid(margin)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using the conventional 0.5 probability cut."""
        probabilities = self.predict_proba(X)[:, 1]
        return self.classes_[(probabilities >= 0.5).astype(int)]

    def _find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(0.0, 1.0, 100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]
        return float(gammas[int(np.argmin(losses))])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        positive_class = self.classes_[1]
        return float(roc_auc_score(np.asarray(y) == positive_class, self.predict_proba(X)[:, 1]))

    def plot_history(self, keys: str | Iterable[str]):
        import matplotlib.pyplot as plt

        if isinstance(keys, str):
            keys = [keys]
        for key in keys:
            if key not in self.history:
                raise KeyError(f"Unknown history key: {key}")
            plt.plot(self.history[key], label=key)
        plt.xlabel("Boosting iteration")
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        return plt.gca()

    def get_feature_importance(self, X=None, y=None, type="split"):
        kind = type.lower()
        if kind not in {"split", "gain"}:
            raise ValueError("type must be 'split' or 'gain'")
        result = np.zeros(self.n_features_in_, dtype=float)
        if kind == "gain":
            if X is not None or y is not None:
                if X is None or y is None:
                    raise ValueError("provide both X and y for gain importance, or neither")
                rows = self._transform(X)
                targets = self._to_margin_targets(y)
            else:
                rows, targets = self._importance_X, self._importance_y
            if rows is None or targets is None:
                raise ValueError("gain importance requires training data or both X and y")
            # A bounded, deterministic sample keeps the per-node loss
            # calculation practical on the full homework dataset.
            if len(rows) > 5000:
                sample = np.linspace(0, len(rows) - 1, 5000, dtype=int)
                rows, targets = rows[sample], targets[sample]
            for index, (model, gamma, features) in enumerate(
                zip(self.models, self.gammas, self.feature_indices)
            ):
                weight = abs(self.learning_rate * gamma)
                if hasattr(model, "feature_importances_gain_"):
                    result[features] += weight * np.asarray(model.feature_importances_gain_)
                    continue
                if not hasattr(model, "tree_"):
                    continue
                margin = self._predict_margin(rows, upto=index)
                anti_grad = -self.grad_fn(targets, margin)
                hess = self.hess_fn(targets, margin)
                tree = model.tree_
                path = model.decision_path(rows[:, features]).tocsc()
                for node_index in range(tree.node_count):
                    feature_index = tree.feature[node_index]
                    if feature_index < 0:
                        continue
                    sample_indices = path.indices[path.indptr[node_index]:path.indptr[node_index + 1]]
                    if sample_indices.size < 2:
                        continue
                    values = rows[sample_indices, features[feature_index]]
                    left_mask = values <= tree.threshold[node_index]
                    if not np.any(left_mask) or np.all(left_mask):
                        continue
                    g = anti_grad[sample_indices]
                    h = hess[sample_indices]
                    gl, hl = float(g[left_mask].sum()), float(h[left_mask].sum())
                    gr, hr = float(g[~left_mask].sum()), float(h[~left_mask].sum())
                    gm, hm = gl + gr, hl + hr
                    gain = (gl * gl / (hl + self.l2 + 1e-12)
                            + gr * gr / (hr + self.l2 + 1e-12)
                            - gm * gm / (hm + self.l2 + 1e-12))
                    result[features[feature_index]] += weight * max(0.0, gain)
        else:
            for model, gamma, features in zip(self.models, self.gammas, self.feature_indices):
                if hasattr(model, "feature_importances_split_"):
                    local = model.feature_importances_split_
                elif hasattr(model, "feature_importances_"):
                    local = np.asarray(model.feature_importances_, dtype=float)
                else:
                    local = np.zeros(len(features), dtype=float)
                result[features] += abs(self.learning_rate * gamma) * local
        total = result.sum()
        return result / total if total > 0 else result


BoostingClassifier = Boosting

__all__ = ["Boosting", "BoostingClassifier"]
