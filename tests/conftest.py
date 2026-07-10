"""
tests/conftest.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 6: Shared pytest configuration

Adds src/ to sys.path once, for every test module in this directory,
so that `import stats_analysis` / `import modeling` works regardless
of which directory pytest is invoked from.
====================================================================
"""

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TESTS_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
