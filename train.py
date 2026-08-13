"""
tiny-intent-classifier - train a small character-level CNN that maps a
short text command (e.g. "turn on the lights") to a fixed intent label
(e.g. LIGHTS_ON), and export it as an INT8-quantized TFLite model small
enough to run on embedded NPUs/microcontrollers.

Why a char-CNN instead of a transformer or word-embedding model: Conv1D /
Dense / GlobalMaxPooling ops are well supported by embedded NPU model
converters (tested against Allwinner's ACUITY toolkit, see
https://github.com/rhiqday/a733-npu-viplite for the runtime side of that
pipeline) - many embedded NPU toolchains handle transformer ops poorly or
not at all. Character-level input also means no tokenizer/vocab file needs
to ship separately - just this script's fixed character set.

Usage:
    python train.py --data data/intents.example.csv
    python train.py --data path/to/your_data.csv --epochs 80 --output-dir out/

Runs fine on CPU in well under a minute for a few dozen intents / a few
hundred phrases; also works unmodified on a free Kaggle/Colab notebook if
you don't want to install TensorFlow locally.

Input CSV format (see data/intents.example.csv):
    intent,phrase
    PLAY_MUSIC,play some music
    PLAY_MUSIC,put a song on
    LIGHTS_ON,turn on the lights
    ...

Any phrases you want the model to actively route elsewhere (e.g. to a
cloud LLM for open-ended queries) should get their own catch-all intent
(conventionally named UNKNOWN) with a variety of out-of-scope example
phrases - the model is only as good as its negative examples.
"""

import argparse
import csv
from collections import defaultdict

import numpy as np
import tensorflow as tf
from tensorflow import keras

MAX_LEN_DEFAULT = 32
VOCAB = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(VOCAB)}  # 0 reserved for padding
VOCAB_SIZE = len(VOCAB) + 1


def load_training_data(csv_path: str) -> dict[str, list[str]]:
    data: dict[str, list[str]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or {"intent", "phrase"} - set(reader.fieldnames):
            raise ValueError(f"{csv_path} must have 'intent' and 'phrase' columns")
        for row in reader:
            intent = row["intent"].strip()
            phrase = row["phrase"].strip()
            if intent and phrase:
                data[intent].append(phrase)
    if not data:
        raise ValueError(f"no rows found in {csv_path}")
    for intent, phrases in data.items():
        if len(phrases) < 2:
            print(f"warning: intent '{intent}' has only {len(phrases)} example(s); "
                  f"more examples per intent (5-15+) gives much better accuracy")
    return dict(data)


def encode(text: str, max_len: int) -> np.ndarray:
    ids = [CHAR_TO_ID.get(c, 0) for c in text[:max_len]]
    ids += [0] * (max_len - len(ids))
    return np.array(ids, dtype=np.int32)


def build_dataset(data: dict[str, list[str]], max_len: int):
    labels = sorted(data.keys())
    label_to_id = {label: i for i, label in enumerate(labels)}

    xs, ys = [], []
    for label, phrases in data.items():
        for phrase in phrases:
            xs.append(encode(phrase.lower(), max_len))
            ys.append(label_to_id[label])

    xs = np.stack(xs)
    ys = np.array(ys, dtype=np.int32)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(xs))
    return xs[perm], ys[perm], labels


class GatherEmbedding(keras.layers.Layer):
    """A plain tf.gather-based embedding lookup.

    keras.layers.Embedding compiles (in recent Keras/TFLite versions) to a
    Less/Add/SelectV2/GatherV2 sequence that guards against negative
    indices. Several embedded NPU toolchains' TFLite importers (ACUITY
    included) can't compute shapes through that SelectV2 op and fail with
    something like `AttributeError: 'NoneType' object has no attribute
    'rank'`. Our indices are always >= 0 (0 is the padding id), so that
    guard is unnecessary - a bare gather avoids the incompatible op
    entirely. If you're only ever deploying to a normal phone/server, you
    can swap this back for keras.layers.Embedding with no other changes.
    """

    def __init__(self, vocab_size: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            shape=(self.vocab_size, self.embed_dim),
            initializer="uniform",
            name="embeddings",
        )

    def call(self, inputs):
        return tf.gather(self.embeddings, inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"vocab_size": self.vocab_size, "embed_dim": self.embed_dim})
        return config


def build_model(num_classes: int, max_len: int, embed_dim: int, conv_filters: int) -> keras.Model:
    inputs = keras.Input(shape=(max_len,), dtype="int32")
    x = GatherEmbedding(VOCAB_SIZE, embed_dim)(inputs)
    x = keras.layers.Conv1D(conv_filters, 3, activation="relu", padding="same")(x)
    x = keras.layers.Conv1D(conv_filters, 3, activation="relu", padding="same")(x)
    x = keras.layers.GlobalMaxPooling1D()(x)
    x = keras.layers.Dense(conv_filters, activation="relu")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/intents.example.csv", help="training CSV (intent,phrase columns)")
    parser.add_argument("--output-dir", default=".", help="where to write the .tflite and labels.txt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=MAX_LEN_DEFAULT, help="max characters per phrase")
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--conv-filters", type=int, default=32)
    parser.add_argument("--val-split", type=float, default=0.15)
    args = parser.parse_args()

    data = load_training_data(args.data)
    xs, ys, labels = build_dataset(data, args.max_len)
    num_classes = len(labels)
    print(f"Loaded {len(xs)} examples across {num_classes} intents: {labels}")

    split = int(len(xs) * (1 - args.val_split))
    x_train, y_train = xs[:split], ys[:split]
    x_val, y_val = xs[split:], ys[split:]

    model = build_model(num_classes, args.max_len, args.embed_dim, args.conv_filters)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val) if len(x_val) else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
    )

    if len(x_val):
        val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
        print(f"\nValidation accuracy: {val_acc:.3f}")
    else:
        print("\n(no validation split - dataset too small; add more examples per intent)")

    def representative_dataset():
        for sample in x_train[:50]:
            yield [sample.reshape(1, args.max_len).astype(np.int32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()

    tflite_path = f"{args.output_dir}/intent_classifier.tflite"
    labels_path = f"{args.output_dir}/labels.txt"
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    with open(labels_path, "w") as f:
        f.write("\n".join(labels))

    print(f"\nWrote {tflite_path} and {labels_path}")
    print("Labels (output index order):", labels)
    print(f"\nInput: int32[{args.max_len}] character-id token array (see encode() for the char set)")
    print(f"Output: int8[{num_classes}] quantized softmax scores - dequantize with the")
    print("scale/zero_point TFLiteConverter chose (inspect with a TFLite interpreter, or")
    print("the nbg_meta.json produced if you convert this further for an embedded NPU).")


if __name__ == "__main__":
    main()
