"""Research-only loader: copy this directory (with ../spark_shadow.py beside it) into custom_nodes.

Active only when SLRD_SPARK_SHADOW names a JSONL output path. The name sorts after
Scale-Locked, so its krea2_nag module is already loaded when this runs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spark_shadow  # noqa: E402

RECORDER = spark_shadow.install_from_environment()
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
