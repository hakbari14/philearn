
import copy
import random

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from src.inference.predictability.training.iit_reward_learnability_metrics import iit_reward_learnability_metrics
from tqdm import tqdm


class RewardMLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


class iit_reward_predictability_mlp:

    SETTING_COLUMN = "IIT_Reward_Settings"
    REWARD_COLUMNS = ["IIT_Reward_Raw", "IIT_Reward"]

    MAX_FEATURE_DIM = 512

    def __init__(
        self,
        dataframe: pd.DataFrame,
        low_high_ratio: float = 0.1,
        test_size: float = 0.2,
        seed: int = 42,
        hidden_dim: int = 32,
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        max_epochs: int = 200,
        patience: int = 20,
        val_size: float = 0.2,
        device=None,
    ):

        self.df = dataframe.copy()

        self.prompt_column = "Sample_ID"
        self.representation_column = "Representation_For_Training"

        self.low_high_ratio = low_high_ratio
        self.test_size = test_size
        self.val_size = val_size
        self.seed = seed

        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Models are indexed by (reward_setting, reward_column)
        self.models = {}

        self.expected_shape = None

    @staticmethod
    def parse_representation(value):
        if value is None:
            return None

        try:
            arr = np.asarray(value, dtype=np.float32)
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
            group = group.sort_values(
                reward_column,
                ascending=True,
                kind="stable",
            )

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

        if (len(np.unique(y[train_idx])) < 2 or len(np.unique(y[holdout_idx])) < 2):
            raise ValueError("Both classes are required in each split; try another seed.")

        return train_idx, holdout_idx

    def _evaluate(self, model, X, y):
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(X).to(self.device)).cpu()
            probs = torch.sigmoid(logits).numpy()

        return float(accuracy_score(y, probs >= 0.5)), probs

    def train_single_reward(self, df, reward_setting, reward_column):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        # Create low/high reward labels
        data = self.create_reward_labels(df, reward_column)
        X = np.stack(data["_representation"].to_numpy()).astype(np.float32)
        y = data["label"].to_numpy(dtype=np.int64)
        groups = data[self.prompt_column].to_numpy()

        # Validate feature dimension
        input_dim = X.shape[1]

        if not 1 <= input_dim <= self.MAX_FEATURE_DIM:
            raise ValueError(f"Invalid feature dimension: {input_dim}")

        # Train / Test split
        trainval_idx, test_idx = self._split(X, y, groups, self.test_size, self.seed)

        # Train / Validation split
        tr_local, val_local = self._split(X[trainval_idx], y[trainval_idx], groups[trainval_idx], self.val_size, self.seed + 1)

        train_idx = trainval_idx[tr_local]
        val_idx = trainval_idx[val_local]

        assert not (set(groups[train_idx]) & set(groups[val_idx]))
        assert not (set(groups[train_idx]) & set(groups[test_idx]))
        assert not (set(groups[val_idx]) & set(groups[test_idx]))

        # Standardization
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X[train_idx]).astype(np.float32)
        X_val = scaler.transform(X[val_idx]).astype(np.float32)
        X_test = scaler.transform(X[test_idx]).astype(np.float32)

        # Model: original representation without PCA
        model = RewardMLP(input_dim=input_dim, hidden_dim=self.hidden_dim, dropout=self.dropout).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        criterion = nn.BCEWithLogitsLoss()
        dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y[train_idx].astype(np.float32)))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=torch.Generator().manual_seed(self.seed))

        val_x = torch.from_numpy(X_val).to(self.device)
        val_y = torch.from_numpy(y[val_idx].astype(np.float32)).to(self.device)

        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        stale = 0

        # Training
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            for bx, by in loader:
                bx = bx.to(self.device)
                by = by.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

            # Validation
            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(val_x), val_y).item())

            # Early Stopping
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_epoch = epoch
                stale = 0
                best_state = copy.deepcopy(model.state_dict())

            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is None:
            raise RuntimeError("Model training failed.")

        model.load_state_dict(best_state)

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
            "Model": "MLP",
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
            "Best_Epoch": best_epoch,
            "Validation_Loss": best_loss,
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
            return np.empty((0,), dtype=np.float32)

        X = np.stack(vectors).astype(np.float32)
        X = components["scaler"].transform(X).astype(np.float32)

        model = components["model"]
        model.eval()

        with torch.no_grad():
            logits = model(torch.from_numpy(X).to(self.device))
            probabilities = torch.sigmoid(logits).cpu().numpy()

        return probabilities

    def run(self):
        df = self.prepare_dataframe()

        results = []
        # Train independently for each reward setting
        reward_settings = df[self.SETTING_COLUMN].drop_duplicates().tolist()

        for index, reward_setting in enumerate(tqdm(reward_settings, desc="MLP Training per Reward Setting")):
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
