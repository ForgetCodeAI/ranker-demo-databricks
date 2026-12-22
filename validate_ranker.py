# Databricks notebook source
# MAGIC %md
# MAGIC # Product search • LightGBM ranking
# MAGIC Run this notebook from the project root on CPU compute with Runtime 16.4 LTS.
# MAGIC The first two cells install the library and reset this notebook's Python state.
# MAGIC Training uses the bundled CSV. Output stays in a temporary directory on the driver.

# COMMAND ----------

# MAGIC %pip install lightgbm==4.6.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import tempfile
import unittest
from pathlib import Path

from ranker_demo.__main__ import run
from ranker_demo.data import CSV, FEATURES

print("Dataset", CSV)
print("Features", FEATURES)
output = Path(tempfile.mkdtemp(prefix="ranker-demo-"))
report = run(output)
print(json.dumps(report, indent=2))
print("Temporary outputs", output)

# COMMAND ----------

tests = Path.cwd() / "tests"
assert (tests / "test_ranker.py").exists(), "Open the notebook from the demo root"
suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_ranker.py")
assert suite.countTestCases() >= 5, "Test discovery failed"
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful(), "Check the failed tests above"
print("PASS | Test NDCG@5 = %.4f" % report["test"]["ndcg_at_5"])
