"""Jetson CV research workbench — evaluation and benchmarking toolkit.

Every metric requires matching ground truth. Missing evidence must surface as
``NOT MEASURED`` / ``NOT AVAILABLE`` / ``BLOCKED`` — never as zero or estimates.
See ``src/jetson_cv/schemas/run_record.py`` for the persisted run-record contract.
"""

__version__ = "0.1.0"
