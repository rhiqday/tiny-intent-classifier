# tiny-intent-classifier

A minimal training script for a tiny character-level CNN intent classifier
- the kind of "does this short voice command match a fixed set of
device actions" model you'd want running fully on-device (phone, embedded
NPU, microcontroller) without a network round-trip, before falling back to
a cloud LLM for anything open-ended.

Give it a CSV of `intent,phrase` examples, get back an INT8-quantized
`.tflite` file (usually well under 50KB) plus a `labels.txt` mapping output
indices to intent names.

```bash
python train.py --data data/intents.example.csv
```

```
Loaded 132 examples across 21 intents: ['BLUETOOTH_OFF', 'BLUETOOTH_ON', ...]
...
Validation accuracy: 0.950

Wrote ./intent_classifier.tflite and ./labels.txt
Labels (output index order): [...]

Input: int32[32] character-id token array (see encode() for the char set)
Output: int8[21] quantized softmax scores - dequantize with the
scale/zero_point TFLiteConverter chose (inspect with a TFLite interpreter, or
the nbg_meta.json produced if you convert this further for an embedded NPU).
```

## Why a char-CNN instead of a transformer / word embeddings

1. **No separate vocabulary/tokenizer artifact to ship.** The model takes
   raw characters (a fixed, hardcoded character set in `train.py`), so
   there's no separate `vocab.json`/tokenizer file to keep in sync with
   the model on-device.
2. **Broad embedded NPU converter support.** `Conv1D` / `Dense` /
   `GlobalMaxPooling1D` are well-supported ops across embedded NPU model
   converters. Transformer attention ops are frequently unsupported or
   poorly supported by these same toolchains. This was built specifically
   to feed into Allwinner's ACUITY NBG conversion pipeline for their
   VIP9000 NPU - see
   [rhiqday/a733-npu-viplite](https://github.com/rhiqday/a733-npu-viplite)
   for the on-device runtime side of that, including the exact conversion
   commands.
3. **Small enough to not need the NPU at all, too.** It also runs fine as
   a plain TFLite model on a phone's CPU if you don't have/need dedicated
   NPU acceleration.

## Using your own data

Replace `data/intents.example.csv` (or point `--data` at your own file)
with `intent,phrase` rows - any language, any domain:

```csv
intent,phrase
LIGHTS_ON,turn on the lights
LIGHTS_ON,switch the lights on
LIGHTS_OFF,turn off the lights
LIGHTS_OFF,lights off please
```

Guidelines that actually affect accuracy:

- **5-15+ phrasing variations per intent**, more for intents with wider
  natural phrasing variety. The example dataset's `Validation accuracy`
  reflects the (small) size of that dataset - accuracy scales with example
  count per intent.
- **Always include a catch-all "everything else" intent** (conventionally
  named `UNKNOWN`) with a wide variety of out-of-scope phrases. Without
  negative examples, the model has no way to learn what *isn't* one of
  your defined intents, and will confidently misclassify anything novel
  into whichever intent it's least unlike.
- Keep individual phrases short - `--max-len` (default 32 characters)
  truncates anything longer, which will hurt accuracy on longer phrasings
  if you don't raise it.

## CLI options

```
--data PATH          training CSV (default: data/intents.example.csv)
--output-dir PATH    where to write intent_classifier.tflite/labels.txt (default: .)
--epochs N           default 60
--batch-size N        default 8
--max-len N          max characters per phrase, default 32
--embed-dim N        character embedding size, default 16
--conv-filters N     Conv1D/Dense width, default 32
--val-split F        validation fraction, default 0.15
```

## Running on Kaggle/Colab instead of locally

1. Create a new notebook, no GPU needed (trains in well under a minute on
   CPU for datasets this size).
2. Upload `train.py` and your CSV, or paste `train.py`'s contents into a
   cell and adjust the `--data` default / call `main()` directly.
3. Run it, then download `intent_classifier.tflite` and `labels.txt` from
   the notebook's output panel.

## Deploying the model

- **On-device NPU (Allwinner A733/VIP9000):** see
  [rhiqday/a733-npu-viplite](https://github.com/rhiqday/a733-npu-viplite)
  for converting the `.tflite` output to NBG format and running it via the
  on-device VIP Lite runtime.
- **Anywhere else TFLite runs** (Android via `Interpreter`, iOS via
  TFLite/Core ML conversion, a Raspberry Pi, `tflite-micro` on an MCU):
  the `.tflite` file this script produces is a completely standard
  INT8-quantized model - use whichever TFLite runtime fits your platform.
  You'll want the same `encode()` character-tokenization logic
  (or a port of it) on the inference side to match training.

## License

MIT - see [LICENSE](LICENSE).
