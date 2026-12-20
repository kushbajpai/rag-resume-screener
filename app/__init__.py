import os

# Windows/Anaconda gotcha: a half-broken TensorFlow install crashes `transformers` on import.
# We only use PyTorch, so tell transformers to ignore TF entirely.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
