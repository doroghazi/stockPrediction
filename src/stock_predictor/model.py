"""Model training and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .features import FEATURE_COLUMNS, TARGET_COLUMN

ModelType = Literal["rf", "mlp", "lstm", "ensemble"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelResult:
    model: object
    metrics: dict[str, float]
    predictions: pd.DataFrame
    train_range: tuple[pd.Timestamp, pd.Timestamp] | None = None
    test_range: tuple[pd.Timestamp, pd.Timestamp] | None = None


@dataclass
class WalkForwardReport:
    folds: list[ModelResult]
    aggregate_metrics: dict[str, float]


def train_model(
    dataset: pd.DataFrame,
    model_type: ModelType = "rf",
    feature_columns: Sequence[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    epochs: int | None = None,
    patience: int | None = None,
    verbose: bool = True,
    sequence_length: int = 30,
    lstm_hidden_size: int = 64,
    lstm_num_layers: int = 2,
    lstm_dropout: float = 0.1,
    lstm_embedding_dim: int = 16,
    lstm_batch_size: int = 256,
) -> ModelResult:
    """Train the requested model architecture and report metrics."""

    feature_columns = list(feature_columns or FEATURE_COLUMNS)
    train_df, test_df = _split_dataset(
        dataset,
        feature_columns=feature_columns,
        test_size=test_size,
    )

    return _fit_model(
        train_df=train_df,
        test_df=test_df,
        model_type=model_type,
        feature_columns=feature_columns,
        random_state=random_state,
        epochs=epochs,
        patience=patience,
        verbose=verbose,
        sequence_length=sequence_length,
        lstm_hidden_size=lstm_hidden_size,
        lstm_num_layers=lstm_num_layers,
        lstm_dropout=lstm_dropout,
        lstm_embedding_dim=lstm_embedding_dim,
        lstm_batch_size=lstm_batch_size,
    )


def train_random_forest(
    dataset: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    """Backwards-compatible wrapper for the default random forest flow."""

    return train_model(
        dataset=dataset,
        model_type="rf",
        feature_columns=feature_columns,
        test_size=test_size,
        random_state=random_state,
    )


def _split_dataset(
    dataset: pd.DataFrame,
    feature_columns: Sequence[str],
    test_size: float,
):
    data = dataset.dropna(subset=list(feature_columns) + [TARGET_COLUMN])
    if data.empty:
        raise ValueError("Dataset has no rows after dropping NaNs; expand the date range or features")

    if "ticker" not in data or "date" not in data:
        raise ValueError("Dataset must include 'ticker' and 'date' columns for chronological splitting")

    data = data.sort_values(["ticker", "date"])
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in data.groupby("ticker", group_keys=False):
        if len(group) < 2:
            continue
        split_idx = max(int(round(len(group) * (1 - test_size))), 1)
        if split_idx >= len(group):
            split_idx = len(group) - 1
        train_parts.append(group.iloc[:split_idx])
        test_parts.append(group.iloc[split_idx:])

    if not train_parts or not test_parts:
        raise ValueError("Unable to create chronological train/test split; adjust window or test_size")

    train_df = pd.concat(train_parts)
    test_df = pd.concat(test_parts)
    return train_df, test_df


def walk_forward_backtest(
    dataset: pd.DataFrame,
    model_type: ModelType = "rf",
    feature_columns: Sequence[str] | None = None,
    test_size: float = 0.2,
    folds: int = 5,
    random_state: int = 42,
    epochs: int | None = None,
    patience: int | None = None,
    verbose: bool = True,
    sequence_length: int = 30,
    lstm_hidden_size: int = 64,
    lstm_num_layers: int = 2,
    lstm_dropout: float = 0.1,
    lstm_embedding_dim: int = 16,
    lstm_batch_size: int = 256,
) -> WalkForwardReport:
    feature_columns = list(feature_columns or FEATURE_COLUMNS)
    data = dataset.dropna(subset=feature_columns + [TARGET_COLUMN])
    if data.empty:
        raise ValueError("Dataset has no rows after dropping NaNs; expand the date range or features")
    if "date" not in data or "ticker" not in data:
        raise ValueError("Dataset must include 'ticker' and 'date' columns for chronological splitting")

    data = data.sort_values(["date", "ticker"])
    unique_dates = np.array(sorted(pd.to_datetime(data["date"].unique())))
    if unique_dates.size < 2:
        raise ValueError("Not enough distinct dates for walk-forward evaluation")

    test_window = max(1, ceil(unique_dates.size * test_size))
    if test_window >= unique_dates.size:
        test_window = unique_dates.size - 1

    fold_results: list[ModelResult] = []
    for fold_idx in range(1, folds + 1):
        test_start_idx = fold_idx * test_window
        if test_start_idx >= unique_dates.size:
            break
        test_end_idx = min(test_start_idx + test_window, unique_dates.size)
        train_dates = unique_dates[:test_start_idx]
        test_dates = unique_dates[test_start_idx:test_end_idx]
        if train_dates.size == 0 or test_dates.size == 0:
            continue

        train_df = data[data["date"].isin(train_dates)]
        test_df = data[data["date"].isin(test_dates)]
        if train_df.empty or test_df.empty:
            continue

        result = _fit_model(
            train_df=train_df,
            test_df=test_df,
            model_type=model_type,
            feature_columns=feature_columns,
            random_state=random_state,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
            sequence_length=sequence_length,
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            lstm_dropout=lstm_dropout,
            lstm_embedding_dim=lstm_embedding_dim,
            lstm_batch_size=lstm_batch_size,
        )
        fold_results.append(result)

    if not fold_results:
        raise ValueError(
            "Walk-forward backtest could not create any folds; reduce --walk-forward-folds or increase the date window."
        )

    aggregate_metrics = {
        metric: float(np.mean([fold.metrics[metric] for fold in fold_results]))
        for metric in fold_results[0].metrics
    }

    return WalkForwardReport(folds=fold_results, aggregate_metrics=aggregate_metrics)


def _fit_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_type: ModelType,
    feature_columns: Sequence[str],
    random_state: int,
    epochs: int | None,
    patience: int | None,
    verbose: bool,
    sequence_length: int,
    lstm_hidden_size: int,
    lstm_num_layers: int,
    lstm_dropout: float,
    lstm_embedding_dim: int,
    lstm_batch_size: int,
) -> ModelResult:
    X_train = train_df[feature_columns]
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df[feature_columns]
    y_test = test_df[TARGET_COLUMN]

    if model_type == "rf":
        model, y_pred = _train_random_forest(X_train, y_train, X_test, random_state=random_state)
    elif model_type == "mlp":
        if DEVICE.type != "cuda":
            print("[WARN] CUDA GPU not detected; falling back to random forest.")
            return _fit_model(
                train_df,
                test_df,
                model_type="rf",
                feature_columns=feature_columns,
                random_state=random_state,
                epochs=epochs,
                patience=patience,
                verbose=verbose,
                sequence_length=sequence_length,
                lstm_hidden_size=lstm_hidden_size,
                lstm_num_layers=lstm_num_layers,
                lstm_dropout=lstm_dropout,
                lstm_embedding_dim=lstm_embedding_dim,
                lstm_batch_size=lstm_batch_size,
            )
        model, y_pred = _train_mlp(
            X_train,
            y_train,
            X_test,
            random_state=random_state,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
        )
    elif model_type == "lstm":
        if DEVICE.type != "cuda":
            print("[WARN] CUDA GPU not detected; falling back to random forest.")
            return _fit_model(
                train_df,
                test_df,
                model_type="rf",
                feature_columns=feature_columns,
                random_state=random_state,
                epochs=epochs,
                patience=patience,
                verbose=verbose,
                sequence_length=sequence_length,
                lstm_hidden_size=lstm_hidden_size,
                lstm_num_layers=lstm_num_layers,
                lstm_dropout=lstm_dropout,
                lstm_embedding_dim=lstm_embedding_dim,
                lstm_batch_size=lstm_batch_size,
            )
        model, y_pred, meta = _train_lstm(
            train_df,
            test_df,
            feature_columns,
            sequence_length=sequence_length,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout,
            embedding_dim=lstm_embedding_dim,
            batch_size=lstm_batch_size,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
        )
        y_test = meta["y_true"]
        metrics = _compute_metrics(y_test, y_pred)
        pred_frame = meta.assign(y_pred=y_pred)
        return ModelResult(
            model=model,
            metrics=metrics,
            predictions=pred_frame,
            train_range=_date_range(train_df),
            test_range=_date_range(test_df),
        )
    elif model_type == "ensemble":
        return _train_ensemble(
            train_df=train_df,
            test_df=test_df,
            feature_columns=feature_columns,
            random_state=random_state,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
            sequence_length=sequence_length,
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            lstm_dropout=lstm_dropout,
            lstm_embedding_dim=lstm_embedding_dim,
            lstm_batch_size=lstm_batch_size,
        )
    else:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Expected 'rf', 'mlp', 'lstm', or 'ensemble'."
        )
    metrics = _compute_metrics(y_test, y_pred)
    pred_frame = _build_prediction_frame(test_df, y_pred)
    return ModelResult(
            model=model,
            metrics=metrics,
            predictions=pred_frame,
            train_range=_date_range(train_df),
            test_range=_date_range(test_df),
        )


def _train_random_forest(X_train, y_train, X_test, random_state: int):
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, y_pred


class _MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: Sequence[int] = (128, 64)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for size in hidden_sizes:
            layers.extend([nn.Linear(prev, size), nn.ReLU(), nn.Dropout(p=0.1)])
            prev = size
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_mlp(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    random_state: int = 42,
    epochs: int | None = None,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    patience: int | None = None,
    verbose: bool = True,
):
    epochs = epochs or 50
    patience = patience or 3
    torch.manual_seed(random_state)
    model = _MLPRegressor(input_dim=X_train.shape[1])
    model.to(DEVICE)

    X_train_tensor = torch.from_numpy(X_train.to_numpy(dtype=np.float32))
    y_train_tensor = torch.from_numpy(y_train.to_numpy(dtype=np.float32)).unsqueeze(-1)
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_loss = float("inf")
    patience_counter = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        for features, target in loader:
            features = features.to(DEVICE)
            target = target.to(DEVICE)
            optimizer.zero_grad()
            preds = model(features)
            loss = criterion(preds, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1

        avg_loss = epoch_loss / max(batch_count, 1)
        if verbose:
            print(f"[MLP] epoch={epoch + 1}/{epochs} loss={avg_loss:.6f}")

        if avg_loss + 1e-9 < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print("[MLP] early stopping triggered")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.from_numpy(X_test.to_numpy(dtype=np.float32)).to(DEVICE)
        preds = model(X_test_tensor).cpu().squeeze(-1).numpy()

    return model, preds


class _LSTMRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        num_tickers: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_tickers, embedding_dim)
        lstm_input_dim = input_dim + embedding_dim
        self.lstm = nn.LSTM(
            lstm_input_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        mid_dim = max(hidden_size // 2, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, sequence: torch.Tensor, ticker_idx: torch.Tensor) -> torch.Tensor:
        embed = self.embedding(ticker_idx)
        embed_seq = embed.unsqueeze(1).expand(-1, sequence.size(1), -1)
        lstm_input = torch.cat([sequence, embed_seq], dim=-1)
        output, _ = self.lstm(lstm_input)
        last = output[:, -1, :]
        return self.head(last).squeeze(-1)


class _SequenceDataset(Dataset):
    def __init__(
        self,
        sequences: np.ndarray,
        ticker_indices: np.ndarray,
        targets: np.ndarray,
        meta: list[dict[str, object]],
    ):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.ticker_indices = torch.tensor(ticker_indices, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.meta = meta

    def __len__(self) -> int:
        return self.targets.shape[0]

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.ticker_indices[idx], self.targets[idx]


def _train_lstm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: Sequence[str],
    sequence_length: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    embedding_dim: int,
    batch_size: int,
    epochs: int | None,
    patience: int | None,
    verbose: bool,
):
    epochs = epochs or 50
    patience = patience or 3

    tickers = sorted(set(train_df["ticker"]) | set(test_df["ticker"]))
    ticker_to_idx = {ticker: idx for idx, ticker in enumerate(tickers)}

    train_dataset = _build_sequence_dataset(train_df, feature_columns, sequence_length, ticker_to_idx)
    test_dataset = _build_sequence_dataset(test_df, feature_columns, sequence_length, ticker_to_idx)
    if train_dataset is None or test_dataset is None:
        raise ValueError("Unable to construct LSTM sequences; reduce --sequence-length or expand the date window")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = _LSTMRegressor(
        input_dim=len(feature_columns),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_tickers=len(ticker_to_idx),
        embedding_dim=embedding_dim,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_loss = float("inf")
    patience_counter = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        for sequences, ticker_idx, targets in train_loader:
            sequences = sequences.to(DEVICE)
            ticker_idx = ticker_idx.to(DEVICE)
            targets = targets.to(DEVICE)
            optimizer.zero_grad()
            preds = model(sequences, ticker_idx)
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1

        avg_loss = epoch_loss / max(batch_count, 1)
        if verbose:
            print(f"[LSTM] epoch={epoch + 1}/{epochs} loss={avg_loss:.6f}")

        if avg_loss + 1e-9 < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print("[LSTM] early stopping triggered")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    preds_list: list[float] = []
    with torch.no_grad():
        for sequences, ticker_idx, _ in test_loader:
            sequences = sequences.to(DEVICE)
            ticker_idx = ticker_idx.to(DEVICE)
            outputs = model(sequences, ticker_idx)
            preds_list.extend(outputs.cpu().numpy().tolist())

    y_pred = np.array(preds_list)
    meta = pd.DataFrame(test_dataset.meta)
    meta["y_true"] = test_dataset.targets.cpu().numpy()
    return model, y_pred, meta


def _train_ensemble(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: Sequence[str],
    random_state: int,
    epochs: int | None,
    patience: int | None,
    verbose: bool,
    sequence_length: int,
    lstm_hidden_size: int,
    lstm_num_layers: int,
    lstm_dropout: float,
    lstm_embedding_dim: int,
    lstm_batch_size: int,
) -> ModelResult:
    base_frames: list[tuple[str, pd.DataFrame]] = []
    base_models: dict[str, object] = {}

    def _add_member(name: str, frame: pd.DataFrame, model: object) -> None:
        if "y_pred" not in frame.columns:
            raise ValueError(f"Base learner '{name}' did not supply predictions")
        if "y_true" not in frame.columns:
            raise ValueError(f"Base learner '{name}' predictions missing 'y_true'")
        renamed = frame.copy()
        renamed = renamed.rename(columns={"y_pred": f"y_pred_{name}"})
        base_frames.append((name, renamed))
        base_models[name] = model

    rf_model, rf_pred = _train_random_forest(
        train_df[feature_columns],
        train_df[TARGET_COLUMN],
        test_df[feature_columns],
        random_state=random_state,
    )
    rf_frame = _build_prediction_frame(test_df, rf_pred)
    _add_member("rf", rf_frame, rf_model)

    if DEVICE.type == "cuda":
        try:
            mlp_model, mlp_pred = _train_mlp(
                train_df[feature_columns],
                train_df[TARGET_COLUMN],
                test_df[feature_columns],
                random_state=random_state,
                epochs=epochs,
                patience=patience,
                verbose=verbose,
            )
            mlp_frame = _build_prediction_frame(test_df, mlp_pred)
            _add_member("mlp", mlp_frame, mlp_model)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WARN] Skipping MLP ensemble component: {exc}")
        try:
            lstm_model, lstm_pred, meta = _train_lstm(
                train_df,
                test_df,
                feature_columns,
                sequence_length=sequence_length,
                hidden_size=lstm_hidden_size,
                num_layers=lstm_num_layers,
                dropout=lstm_dropout,
                embedding_dim=lstm_embedding_dim,
                batch_size=lstm_batch_size,
                epochs=epochs,
                patience=patience,
                verbose=verbose,
            )
            lstm_frame = meta[[col for col in ("ticker", "date", "y_true") if col in meta.columns]].copy()
            lstm_frame["y_pred"] = lstm_pred
            _add_member("lstm", lstm_frame, lstm_model)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WARN] Skipping LSTM ensemble component: {exc}")
    else:
        print("[WARN] CUDA GPU not detected; ensemble will omit neural members.")

    if not base_frames:
        raise RuntimeError("Ensemble could not train any base learners")

    join_keys: list[str] | None = None
    for _, frame in base_frames:
        keys = [col for col in ("ticker", "date") if col in frame.columns]
        if join_keys is None:
            join_keys = keys
        else:
            join_keys = [key for key in join_keys if key in keys]
    if not join_keys:
        join_keys = [col for col in ("ticker", "date") if col in base_frames[0][1].columns]
    if not join_keys:
        raise ValueError("Ensemble predictions require at least one of 'ticker' or 'date' columns")

    merged = base_frames[0][1].copy()
    for name, frame in base_frames[1:]:
        pred_col = f"y_pred_{name}"
        if pred_col not in frame.columns:
            continue
        attach_cols = join_keys + [pred_col]
        missing_cols = [col for col in join_keys if col not in frame.columns]
        if missing_cols:
            raise ValueError(f"Base learner '{name}' is missing merge keys: {missing_cols}")
        merged = merged.merge(frame[attach_cols], on=join_keys, how="left")

    pred_cols = [f"y_pred_{name}" for name, _ in base_frames if f"y_pred_{name}" in merged.columns]
    if not pred_cols:
        raise RuntimeError("Ensemble merge produced no prediction columns")

    merged["y_pred_member_count"] = merged[pred_cols].count(axis=1)
    merged["y_pred"] = merged[pred_cols].mean(axis=1, skipna=True)

    metrics = _compute_metrics(merged["y_true"], merged["y_pred"])
    return ModelResult(
        model=base_models,
        metrics=metrics,
        predictions=merged,
        train_range=_date_range(train_df),
        test_range=_date_range(test_df),
    )


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def _build_prediction_frame(test_df: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    meta_cols = [col for col in ("ticker", "date") if col in test_df.columns]
    pred_frame = test_df[meta_cols].reset_index(drop=True) if meta_cols else pd.DataFrame()
    pred_frame["y_true"] = test_df[TARGET_COLUMN].reset_index(drop=True)
    pred_frame["y_pred"] = y_pred
    return pred_frame


def _date_range(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if "date" not in df or df.empty:
        return None
    start = pd.to_datetime(df["date"].min())
    end = pd.to_datetime(df["date"].max())
    return (start, end)


def _build_sequence_dataset(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    sequence_length: int,
    ticker_to_idx: dict[str, int],
):
    sequences: list[np.ndarray] = []
    targets: list[float] = []
    ticker_indices: list[int] = []
    meta: list[dict[str, object]] = []

    for ticker, group in frame.groupby("ticker"):
        group = group.sort_values("date")
        features = group[feature_columns].to_numpy(dtype=np.float32)
        targets_arr = group[TARGET_COLUMN].to_numpy(dtype=np.float32)
        dates = pd.to_datetime(group["date"]).to_list()
        if len(group) < sequence_length:
            continue
        for idx in range(sequence_length - 1, len(group)):
            window = features[idx - sequence_length + 1 : idx + 1]
            target = targets_arr[idx]
            if np.isnan(window).any() or np.isnan(target):
                continue
            sequences.append(window)
            targets.append(target)
            ticker_indices.append(ticker_to_idx[ticker])
            meta.append({"ticker": ticker, "date": dates[idx]})

    if not sequences:
        return None

    return _SequenceDataset(
        sequences=np.stack(sequences),
        ticker_indices=np.array(ticker_indices, dtype=np.int64),
        targets=np.array(targets, dtype=np.float32),
        meta=meta,
    )
