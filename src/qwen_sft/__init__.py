"""QLoRA supervised fine-tuning of Qwen2.5 for customer support."""
# Must load before torch: on Windows, importing pyarrow after torch can crash
# Python with an access violation. Every entry point goes through this file.
import pyarrow  # noqa: F401
