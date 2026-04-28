"""Model architecture definitions for Speech Emotion Recognition."""

from __future__ import annotations

from pathlib import Path

from tensorflow.keras import Model, Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    LSTM,
    BatchNormalization,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling1D,
    SimpleRNN,
)
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.optimizers import Adam


def build_cnn_model(input_shape: tuple, num_classes: int) -> Model:
    """1D CNN model over temporal acoustic features."""
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv1D(64, kernel_size=5, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.25),
            Conv1D(128, kernel_size=5, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            Conv1D(256, kernel_size=3, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            Flatten(),
            Dense(256, activation="relu"),
            Dropout(0.35),
            Dense(num_classes, activation="softmax"),
        ],
        name="cnn_model",
    )
    return model


def build_rnn_model(input_shape: tuple, num_classes: int) -> Model:
    """SimpleRNN-based sequence model."""
    model = Sequential(
        [
            Input(shape=input_shape),
            SimpleRNN(128, return_sequences=True),
            Dropout(0.3),
            SimpleRNN(64),
            Dropout(0.3),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ],
        name="rnn_model",
    )
    return model


def build_lstm_model(input_shape: tuple, num_classes: int, bidirectional: bool = True) -> Model:
    """LSTM or Bidirectional-LSTM model."""
    model = Sequential(name="lstm_model")
    model.add(Input(shape=input_shape))

    if bidirectional:
        model.add(Bidirectional(LSTM(128, return_sequences=True)))
    else:
        model.add(LSTM(128, return_sequences=True))

    model.add(Dropout(0.35))

    if bidirectional:
        model.add(Bidirectional(LSTM(64)))
    else:
        model.add(LSTM(64))

    model.add(Dropout(0.3))
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation="softmax"))

    return model


def build_hybrid_cnn_lstm_model(input_shape: tuple, num_classes: int) -> Model:
    """Hybrid architecture combining CNN temporal filtering and LSTM context modeling."""
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv1D(64, kernel_size=5, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.25),
            Conv1D(128, kernel_size=3, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.35),
            Bidirectional(LSTM(64)),
            Dropout(0.3),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ],
        name="hybrid_cnn_lstm_model",
    )
    return model


def compile_model(model: Model, learning_rate: float = 1e-3) -> Model:
    """Compile model with project-required optimization and metrics."""
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", Precision(name="precision"), Recall(name="recall")],
    )
    return model


def get_model(model_name: str, input_shape: tuple, num_classes: int) -> Model:
    """Factory to build and compile a selected architecture."""
    name = model_name.lower().strip()

    if name == "cnn":
        model = build_cnn_model(input_shape, num_classes)
    elif name == "rnn":
        model = build_rnn_model(input_shape, num_classes)
    elif name == "lstm":
        model = build_lstm_model(input_shape, num_classes, bidirectional=True)
    elif name == "hybrid":
        model = build_hybrid_cnn_lstm_model(input_shape, num_classes)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    return compile_model(model)


def get_callbacks(output_dir: str, model_name: str):
    """Build standard callback set: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint."""
    checkpoint_dir = Path(output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = checkpoint_dir / f"best_{model_name}.h5"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
    ]

    return callbacks, str(best_model_path)
