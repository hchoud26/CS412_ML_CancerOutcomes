import copy

import numpy as np
import pandas as pd
import torch
from torch import nn
from sksurv.metrics import concordance_index_censored


class TabularPreprocessor:
    """
    Turns a DataFrame into model inputs, fit on training data only:
    numeric columns are median-imputed and standardized; categorical columns are
    mapped to integer ids, with id 0 reserved for missing or unseen categories.
    """

    def __init__(self, numeric_features: list[str], categorical_features: list[str]):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

    def fit(self, X: pd.DataFrame) -> "TabularPreprocessor":
        num = X[self.numeric_features].astype(float)
        self.medians_ = num.median()
        filled = num.fillna(self.medians_)
        self.means_ = filled.mean()
        self.stds_ = filled.std().replace(0, 1)
        self.vocab_ = {
            col: {cat: i + 1 for i, cat in enumerate(sorted(X[col].dropna().unique()))}
            for col in self.categorical_features
        }
        return self

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocab_[col]) + 1 for col in self.categorical_features]

    def transform(self, X: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        num = X[self.numeric_features].astype(float).fillna(self.medians_)
        num = (num - self.means_) / self.stds_
        cat = np.stack(
            [X[col].map(self.vocab_[col]).fillna(0).astype(int).to_numpy() for col in self.categorical_features],
            axis=1,
        )
        return torch.tensor(num.to_numpy(), dtype=torch.float32), torch.tensor(cat, dtype=torch.long)


class FTTransformer(nn.Module):
    """
    Feature Tokenizer + Transformer (Gorishniy et al., 2021). Every feature becomes a
    token, self-attention lets features interact non-linearly, and a [CLS] token
    summarizes the patient into a single log-risk score.
    """

    def __init__(self, n_numeric, cat_cardinalities, d_token, n_layers, n_heads, dropout):
        super().__init__()
        self.num_weight = nn.Parameter(torch.randn(n_numeric, d_token) * 0.1)
        self.num_bias = nn.Parameter(torch.zeros(n_numeric, d_token))
        self.cat_embeddings = nn.ModuleList(nn.Embedding(card, d_token) for card in cat_cardinalities)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.1)

        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=2 * d_token,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        num_tokens = x_num.unsqueeze(-1) * self.num_weight + self.num_bias
        cat_tokens = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)], dim=1)
        cls = self.cls_token.expand(x_num.shape[0], -1, -1)
        tokens = torch.cat([cls, num_tokens, cat_tokens], dim=1)
        return self.head(self.encoder(tokens)[:, 0]).squeeze(-1)


def cox_partial_likelihood_loss(log_risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """
    Negative Cox partial log-likelihood (Breslow approximation for ties), averaged over
    deaths. Same objective as the Cox model, but the risk score comes from the network.
    """
    order = torch.argsort(time, descending=True)
    log_risk, event = log_risk[order], event[order]
    # After sorting by descending time, the risk set of patient i is everyone up to i
    log_risk_set = torch.logcumsumexp(log_risk, dim=0)
    return -((log_risk - log_risk_set) * event).sum() / event.sum().clamp(min=1)


class SurvivalTransformer:
    """
    Trains an FT-Transformer with the Cox partial likelihood. predict() returns log-risk
    scores where higher means higher risk, matching the shared evaluation functions.

    With validation data, training stops early on the best validation C-index and
    best_epoch_ records when. Without it, the model trains for exactly n_epochs.
    """

    def __init__(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
        d_token: int = 16,
        n_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        n_epochs: int = 300,
        patience: int = 30,
        random_state: int = 42,
    ):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.d_token = d_token
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_epochs = n_epochs
        self.patience = patience
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y, X_val: pd.DataFrame | None = None, y_val=None) -> "SurvivalTransformer":
        # Single-threaded: on macOS, torch's OpenMP deadlocks once XGBoost has loaded Homebrew's
        # libomp in the same process. The model is small enough that this costs almost nothing.
        torch.set_num_threads(1)
        torch.manual_seed(self.random_state)
        self.preprocessor_ = TabularPreprocessor(self.numeric_features, self.categorical_features).fit(X)
        x_num, x_cat = self.preprocessor_.transform(X)
        # Fields of a structured survival array are strided views; copy them before converting
        time = torch.tensor(np.ascontiguousarray(y["time"], dtype=np.float32))
        event = torch.tensor(np.ascontiguousarray(y["event"], dtype=np.float32))

        self.model_ = FTTransformer(
            n_numeric=len(self.numeric_features),
            cat_cardinalities=self.preprocessor_.cardinalities,
            d_token=self.d_token,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dropout=self.dropout,
        )
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_score, best_state, epochs_without_gain = -np.inf, None, 0
        self.best_epoch_ = self.n_epochs
        for epoch in range(1, self.n_epochs + 1):
            # Full-batch training: the Cox loss needs every patient's risk set at once
            self.model_.train()
            optimizer.zero_grad()
            loss = cox_partial_likelihood_loss(self.model_(x_num, x_cat), time, event)
            loss.backward()
            optimizer.step()

            if X_val is None:
                continue
            score = concordance_index_censored(y_val["event"], y_val["time"], self.predict(X_val))[0]
            if score > best_score:
                best_score, best_state, epochs_without_gain = score, copy.deepcopy(self.model_.state_dict()), 0
                self.best_epoch_ = epoch
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
            self.best_val_score_ = best_score
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            return self.model_(*self.preprocessor_.transform(X)).numpy()
