import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.inference.predictability.training.iit_reward_learnability_metrics import iit_reward_learnability_metrics
from tqdm import tqdm


class iit_reward_predictability_logistic_regression:

    SETTING_COLUMN = "IIT_Reward_Settings"
    REWARD_COLUMNS = ["IIT_Reward_Raw", "IIT_Reward"]

    MAX_FEATURE_DIM = 512

    def __init__(
        self,
        dataframe: pd.DataFrame,
        low_high_ratio: float = 0.1,
        test_size: float = 0.2,
        seed: int = 42,
        val_size: float = 0.2,
        C: float = 1.0,
        max_iter: int = 2000,
        solver: str = "lbfgs",
        class_weight=None,
        tol: float = 1e-4,
    ):

        self.df = dataframe.copy()
        self.prompt_column = "Sample_ID"
        self.representation_column = "Representation_For_Training"
        self.low_high_ratio = low_high_ratio
        self.test_size = test_size
        self.val_size = val_size
        self.seed = seed
        self.C = C
        self.max_iter = max_iter
        self.solver = solver
        self.class_weight = class_weight
        self.tol = tol

        # Models are indexed by (reward_setting, reward_column)
        self.models = {}
        self.expected_shape = None

    @staticmethod
    def parse_representation(value):
        if value is None:
            return None
        try:
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0:
                return None
            if not np.isfinite(arr).all():
                return None
            return arr

        except (ValueError, TypeError, OverflowError):
            return None

    def prepare_dataframe(self):
        df = self.df.copy()
        required_columns = [
            self.prompt_column,
            self.SETTING_COLUMN,
            self.representation_column,
            *self.REWARD_COLUMNS,
        ]

        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")

        # Convert reward columns to numeric
        for col in self.REWARD_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        df = df.dropna(
            subset=[
                self.prompt_column,
                self.SETTING_COLUMN,
                self.representation_column,
            ]
        ).copy()

        # Parse numerical representations
        df["_representation"] = df[self.representation_column].apply(self.parse_representation)
        df = df[df["_representation"].notna()].copy()

        if df.empty:
            raise ValueError("No valid samples found.")

        # Validate representation dimensions
        dimensions = df["_representation"].apply(len).unique()

        if len(dimensions) != 1:
            raise ValueError(f"Inconsistent representation dimensions found: {dimensions.tolist()}")

        self.expected_shape = int(dimensions[0])
        if not 1 <= self.expected_shape <= self.MAX_FEATURE_DIM:
            raise ValueError(
                f"Representation dimension must be between 1 and "
                f"{self.MAX_FEATURE_DIM}, but found {self.expected_shape}."
            )

        return df

    def create_reward_labels(self, df, reward_column):
        data = df.dropna(subset=[reward_column]).copy()
        selected_groups = []
        for prompt_id, group in data.groupby(self.prompt_column, sort=False):
            group = group.sort_values(reward_column, ascending=True, kind="stable")

            n = len(group)

            n_low = int(n * self.low_high_ratio)
            n_high = int(n * self.low_high_ratio)

            if n_low < 1 or n_high < 1 or n_low + n_high > n:
                continue

            low = group.iloc[:n_low].copy()
            high = group.iloc[-n_high:].copy()

            low["label"] = 0
            high["label"] = 1

            selected_groups.extend([low, high])

        if not selected_groups:
            raise ValueError("No prompts have enough samples for low/high reward labeling.")

        selected = pd.concat(selected_groups, ignore_index=True)
        return selected.sample(frac=1, random_state=self.seed).reset_index(drop=True)

    def _split(self, X, y, groups, fraction, seed):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        train_idx, holdout_idx = next(splitter.split(X, y, groups))

        if len(set(groups[train_idx]) & set(groups[holdout_idx])):
            raise RuntimeError("Group leakage detected")

        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[holdout_idx])) < 2:
            raise ValueError("Both classes are required in each split; try another seed.")

        return train_idx, holdout_idx

    def _evaluate(self, model, X, y):
        probabilities = model.predict_proba(X)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        accuracy = accuracy_score(y, predictions)
        return float(accuracy), probabilities

    def train_single_reward(self, df, reward_setting, reward_column):
        # Create low/high reward labels
        data = self.create_reward_labels(df, reward_column)
        X = np.stack(data["_representation"].to_numpy()).astype(np.float64)
        y = data["label"].to_numpy(dtype=np.int64)
        groups = data[self.prompt_column].to_numpy()

        # Validate feature dimension
        input_dim = X.shape[1]
        if not 1 <= input_dim <= self.MAX_FEATURE_DIM:
            raise ValueError(f"Invalid feature dimension: {input_dim}")

        # Train / Test split
        trainval_idx, test_idx = self._split(X, y, groups, self.test_size, self.seed)
        # Train / Validation split
        tr_local, val_local = self._split(
            X[trainval_idx],
            y[trainval_idx],
            groups[trainval_idx],
            self.val_size,
            self.seed + 1,
        )

        train_idx = trainval_idx[tr_local]
        val_idx = trainval_idx[val_local]

        assert not (set(groups[train_idx]) & set(groups[val_idx]))
        assert not (set(groups[train_idx]) & set(groups[test_idx]))
        assert not (set(groups[val_idx]) & set(groups[test_idx]))

        # Standardization
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        X_test = scaler.transform(X[test_idx])

        # Logistic Regression
        model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver=self.solver,
            class_weight=self.class_weight,
            tol=self.tol,
            random_state=self.seed,
        )

        model.fit(X_train, y[train_idx])

        # Validation
        val_probabilities = model.predict_proba(X_val)[:, 1]
        val_loss = float(log_loss(y[val_idx], val_probabilities, labels=[0, 1]))

        # Test
        y_true = y[test_idx]

        accuracy, y_prob = self._evaluate(model, X_test, y_true)
        calculator = iit_reward_learnability_metrics(y_true, y_prob)

        # Save model components
        model_key = (reward_setting, reward_column)

        self.models[model_key] = {
            "model": model,
            "scaler": scaler,
            "input_dim": input_dim,
        }

        return {
            "Model": "LogisticRegression",
            "IIT_Reward_Settings": reward_setting,
            "Reward": reward_column,
            "Low_High_Ratio": self.low_high_ratio,
            "Auroc": calculator.calculate_auroc(),
            "R2": calculator.calculate_r2(),
            "Spearman": calculator.calculate_spearman(),
            "pairwise_ranking": calculator.calculate_pairwise_ranking_accuracy(),
            "Accuracy": accuracy,
            "Train_Samples": len(train_idx),
            "Validation_Samples": len(val_idx),
            "Test_Samples": len(test_idx),
            "Train_Prompts": len(set(groups[train_idx])),
            "Validation_Prompts": len(set(groups[val_idx])),
            "Test_Prompts": len(set(groups[test_idx])),
            "Low_Samples": int((y == 0).sum()),
            "High_Samples": int((y == 1).sum()),
            "Feature_Dim": input_dim,
            "Iterations": int(model.n_iter_[0]),
            "Validation_Loss": val_loss,
            "C": self.C,
        }

    def predict_proba(self, reward_setting, reward_column, representations):
        model_key = (reward_setting, reward_column)
        if model_key not in self.models:
            raise ValueError(f"Model not found for {model_key}")

        components = self.models[model_key]
        vectors = [self.parse_representation(r) for r in representations]
        input_dim = components["input_dim"]

        if any(v is None or v.size != input_dim for v in vectors):
            raise ValueError(
                f"Representations must contain exactly "
                f"{input_dim} finite features."
            )

        if not vectors:
            return np.empty((0,), dtype=np.float64)

        X = np.stack(vectors).astype(np.float64)
        X = components["scaler"].transform(X)

        model = components["model"]
        probabilities = model.predict_proba(X)[:, 1]
        return probabilities

    def run(self):
        df = self.prepare_dataframe()
        results = []

        # Train independently for each reward setting
        reward_settings = df[self.SETTING_COLUMN].drop_duplicates().tolist()

        for index, reward_setting in enumerate(tqdm(reward_settings, desc="Logistic Regression Training per Reward Setting")):
            setting_df = df[df[self.SETTING_COLUMN] == reward_setting].copy()

            print(
                f"\n[{index + 1}/{len(reward_settings)}] "
                f"Processing IIT Reward Setting: {reward_setting}"
            )

            for reward_column in self.REWARD_COLUMNS:
                try:
                    result = self.train_single_reward(setting_df, reward_setting, reward_column)
                    results.append(result)
                except (ValueError, RuntimeError) as exc:
                    print(
                        f"Skipped [{reward_setting} | "
                        f"{reward_column}]: {exc}"
                    )

        return results


