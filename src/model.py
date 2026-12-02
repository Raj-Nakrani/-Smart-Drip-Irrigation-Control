"""Model definitions: Focal Loss, sensor baselines, image baselines, and Hybrid MLP-CNN."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


@keras.utils.register_keras_serializable(package="jamun")
class BinarySigmoidFocalLoss(keras.losses.Loss):
    """
    Focal Loss for multi-class / one-hot sigmoid outputs (Paper Eq. 9).

    FL = mean_i [ alpha_c * (1 - p_t)^gamma * BCE(y_true, y_pred) ]
    """

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[Sequence[float]] = None,
        name: str = "binary_sigmoid_focal_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)
        self.class_weights = list(class_weights) if class_weights is not None else None

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        eps = keras.backend.epsilon()
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), eps, 1.0 - eps)

        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        modulating_factor = tf.pow(1.0 - p_t, self.gamma)
        bce = -(y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        loss = modulating_factor * bce

        if self.class_weights is not None:
            cw = tf.constant(self.class_weights, dtype=tf.float32)
            loss = loss * tf.reshape(cw, (1, -1))

        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"gamma": self.gamma, "class_weights": self.class_weights})
        return cfg


def build_classical_sensor_models(seed: int = 42) -> Dict[str, Any]:
    """Build Logistic Regression and RBF-SVM sensor baselines (Paper Fig. 6a)."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=seed,
        ),
    }


def build_sensor_nn(
    arch_type: str,
    input_dim: int = 5,
    num_classes: int = 3,
    learning_rate: float = 1e-3,
    dropout: float = 0.3,
) -> keras.Model:
    """Build neural sensor baselines: FFNN, MLP, LSTM, or GRU (Paper Fig. 6a)."""
    inp = layers.Input(shape=(input_dim,), name="sensor_input")

    if arch_type == "FFNN":
        x = layers.Dense(16, activation="relu")(inp)
        x = layers.Dense(8, activation="relu")(x)
        out = layers.Dense(num_classes, activation="softmax")(x)
    elif arch_type == "MLP":
        x = layers.Dense(8, activation="relu")(inp)
        x = layers.Dense(16, activation="relu")(x)
        x = layers.Dense(32, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(8, activation="relu")(x)
        out = layers.Dense(num_classes, activation="softmax")(x)
    elif arch_type in ("LSTM", "GRU"):
        x = layers.Reshape((input_dim, 1))(inp)
        rnn_cls = layers.LSTM if arch_type == "LSTM" else layers.GRU
        x = rnn_cls(32, return_sequences=True)(x)
        x = rnn_cls(16)(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(8, activation="relu")(x)
        out = layers.Dense(num_classes, activation="softmax")(x)
    else:
        raise ValueError(f"Unknown sensor NN arch_type: {arch_type}")

    model = models.Model(inputs=inp, outputs=out, name=f"Sensor_{arch_type}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_image_baseline(
    arch_name: str,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 3,
    learning_rate: float = 1e-4,
    dropout: float = 0.3,
    use_pretrained: bool = True,
) -> Tuple[keras.Model, Optional[Any]]:
    """
    Build image-only baselines matching Paper Fig. 6(b):
    Xception, MobileNetV2, NASNetMobile, CNN_deeper, CNN_Residual.
    """
    preprocess_fn = None
    weights = "imagenet" if use_pretrained else None

    if arch_name in ("Xception", "MobileNetV2", "NASNetMobile"):
        try:
            if arch_name == "Xception":
                base = keras.applications.Xception(
                    include_top=False, weights=weights, input_shape=input_shape
                )
                preprocess_fn = keras.applications.xception.preprocess_input
            elif arch_name == "MobileNetV2":
                base = keras.applications.MobileNetV2(
                    include_top=False, weights=weights, input_shape=input_shape
                )
                preprocess_fn = keras.applications.mobilenet_v2.preprocess_input
            else:
                base = keras.applications.NASNetMobile(
                    include_top=False, weights=weights, input_shape=input_shape
                )
                preprocess_fn = keras.applications.nasnet.preprocess_input
        except Exception:
            # Fallback to random initialization if offline / download fails
            if arch_name == "Xception":
                base = keras.applications.Xception(
                    include_top=False, weights=None, input_shape=input_shape
                )
                preprocess_fn = keras.applications.xception.preprocess_input
            elif arch_name == "MobileNetV2":
                base = keras.applications.MobileNetV2(
                    include_top=False, weights=None, input_shape=input_shape
                )
                preprocess_fn = keras.applications.mobilenet_v2.preprocess_input
            else:
                base = keras.applications.NASNetMobile(
                    include_top=False, weights=None, input_shape=input_shape
                )
                preprocess_fn = keras.applications.nasnet.preprocess_input

        # Freeze ImageNet feature extractor for stable, fast transfer-learning head training
        if weights == "imagenet":
            base.trainable = False

        x = layers.GlobalAveragePooling2D(name="gap")(base.output)
        x = layers.Dropout(dropout, name="head_drop")(x)
        x = layers.Dense(64, activation="relu", name="head_dense")(x)
        out = layers.Dense(num_classes, activation="softmax", name="head_out")(x)
        model = models.Model(inputs=base.input, outputs=out, name=f"Image_{arch_name}")

    elif arch_name == "CNN_deeper":
        inp = layers.Input(shape=input_shape)
        x = inp
        for filters in [16, 32, 64, 128, 128]:
            x = layers.Conv2D(filters, (3, 3), activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(dropout)(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        out = layers.Dense(num_classes, activation="softmax")(x)
        model = models.Model(inputs=inp, outputs=out, name="Image_CNN_deeper")

    elif arch_name == "CNN_Residual":
        inp = layers.Input(shape=input_shape)
        x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inp)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)

        for filters in [32, 64, 128]:
            shortcut = layers.Conv2D(filters, (1, 1), padding="same")(x)
            shortcut = layers.BatchNormalization()(shortcut)
            y = layers.Conv2D(filters, (3, 3), activation="relu", padding="same")(x)
            y = layers.BatchNormalization()(y)
            y = layers.Conv2D(filters, (3, 3), padding="same")(y)
            y = layers.BatchNormalization()(y)
            x = layers.Add()([shortcut, y])
            x = layers.Activation("relu")(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(dropout)(x)

        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(64, activation="relu")(x)
        out = layers.Dense(num_classes, activation="softmax")(x)
        model = models.Model(inputs=inp, outputs=out, name="Image_CNN_Residual")

    else:
        raise ValueError(f"Unknown image baseline: {arch_name}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, preprocess_fn


def build_hybrid_mlp_cnn(
    sensor_dim: int = 5,
    image_shape: Tuple[int, int, int] = (224, 224, 3),
    mlp_layers: Sequence[int] = (8, 16, 32, 8),
    conv_filters: Sequence[int] = (16, 32, 64, 128),
    cnn_fc_layers: Sequence[int] = (32, 8, 4),
    fusion_mlp_layers: Sequence[int] = (4, 3),
    learning_rate: float = 1e-5,
    dropout: float = 0.3,
    focal_gamma: float = 2.0,
    class_weights: Optional[Sequence[float]] = None,
    use_focal_loss: bool = True,
    model_name: str = "Hybrid_Model_9",
) -> keras.Model:
    """
    Build the Hybrid MLP-CNN fusion model (Paper Section IV, Fig. 5, Table S.I).

    - Sensor MLP branch: ReLU hidden layers, Sigmoid branch output (Eq. 1-2)
    - Image CNN branch: 3x3 valid Conv2D + BatchNorm + 2x2 MaxPool + Dropout,
      Flatten -> ReLU FC layers -> Sigmoid branch output (Eq. 3-5)
    - Fusion: Concatenate [y^m, y^c] -> Final MLP (ReLU hidden + Sigmoid output, Eq. 6-8)
    """
    # 1. Sensor MLP branch
    sensor_input = layers.Input(shape=(sensor_dim,), name="sensor_input")
    xm = sensor_input
    for i, units in enumerate(mlp_layers[:-1]):
        xm = layers.Dense(units, activation="relu", name=f"mlp_dense_{i+1}")(xm)
    # Branch output y^m with sigmoid activation (Paper Eq. 2)
    ym = layers.Dense(mlp_layers[-1], activation="sigmoid", name="mlp_branch_out")(xm)

    # 2. Image CNN branch (valid 3x3 conv + maxpool yields 18432 flatten for [16,32,64,128])
    image_input = layers.Input(shape=image_shape, name="image_input")
    xc = image_input
    for i, filters in enumerate(conv_filters):
        xc = layers.Conv2D(
            filters,
            (3, 3),
            activation="relu",
            padding="valid",
            name=f"cnn_conv_{i+1}",
        )(xc)
        xc = layers.BatchNormalization(name=f"cnn_bn_{i+1}")(xc)
        xc = layers.MaxPooling2D((2, 2), name=f"cnn_pool_{i+1}")(xc)
        xc = layers.Dropout(dropout, name=f"cnn_drop_{i+1}")(xc)

    xc = layers.Flatten(name="cnn_flatten")(xc)
    for i, units in enumerate(cnn_fc_layers[:-1]):
        xc = layers.Dense(units, activation="relu", name=f"cnn_fc_{i+1}")(xc)
        xc = layers.Dropout(dropout, name=f"cnn_fc_drop_{i+1}")(xc)
    yc = layers.Dense(cnn_fc_layers[-1], activation="sigmoid", name="cnn_branch_out")(xc)

    # 3. Feature Fusion & Final Classification MLP
    fused = layers.Concatenate(name="feature_fusion")([ym, yc])
    xf = fused
    for i, units in enumerate(fusion_mlp_layers[:-1]):
        xf = layers.Dense(units, activation="relu", name=f"fusion_dense_{i+1}")(xf)
        xf = layers.Dropout(dropout, name=f"fusion_drop_{i+1}")(xf)
    output = layers.Dense(
        fusion_mlp_layers[-1], activation="sigmoid", name="classification_output"
    )(xf)

    model = models.Model(inputs=[sensor_input, image_input], outputs=output, name=model_name)

    loss_fn: Any
    if use_focal_loss:
        loss_fn = BinarySigmoidFocalLoss(gamma=focal_gamma, class_weights=class_weights)
    else:
        loss_fn = keras.losses.BinaryCrossentropy()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model
