"""1D-CNN + Transformer architecture for real-time sign language recognition from MediaPipe landmarks."""

from __future__ import annotations

import tensorflow as tf


class PositionalEmbedding(tf.keras.layers.Layer):
    """Learnable positional embedding for sequence frames."""

    def __init__(self, sequence_length: int = 30, embedding_dim: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=sequence_length, output_dim=embedding_dim
        )

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        positions = tf.range(start=0, limit=self.sequence_length, delta=1)
        return inputs + self.position_embedding(positions)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "embedding_dim": self.embedding_dim,
        })
        return config


class TransformerBlock(tf.keras.layers.Layer):
    """Transformer Encoder block with MultiHeadAttention and FeedForward network."""

    def __init__(self, embedding_dim: int = 128, num_heads: int = 4, ffn_dim: int = 256, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.dropout_rate = dropout

        self.att = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embedding_dim // num_heads)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ffn_dim, activation="relu"),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(embedding_dim),
        ])
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(dropout)
        self.dropout2 = tf.keras.layers.Dropout(dropout)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "embedding_dim": self.embedding_dim,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "dropout": self.dropout_rate,
        })
        return config


def build_sign_transformer_model(
    sequence_length: int = 30,
    feature_dim: int = 126,
    num_classes: int = 25,
    embedding_dim: int = 128,
    num_heads: int = 4,
    ffn_dim: int = 256,
    dropout: float = 0.2,
) -> tf.keras.Model:
    """Builds a 1D-CNN + Transformer model for sequence classification."""
    inputs = tf.keras.layers.Input(shape=(sequence_length, feature_dim), name="landmarks_input")

    # Spatial Feature Extraction with 1D Convolutions
    x = tf.keras.layers.GaussianNoise(0.015, name="input_noise")(inputs)
    x = tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv1D(embedding_dim, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout)(x)

    # Positional Embedding + Transformer Encoder Blocks
    x = PositionalEmbedding(sequence_length=sequence_length, embedding_dim=embedding_dim)(x)
    x = TransformerBlock(embedding_dim=embedding_dim, num_heads=num_heads, ffn_dim=ffn_dim, dropout=dropout)(x)
    x = TransformerBlock(embedding_dim=embedding_dim, num_heads=num_heads, ffn_dim=ffn_dim, dropout=dropout)(x)

    # Global Average Pooling & Classification Head
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="sign_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="truvision_sign_transformer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
