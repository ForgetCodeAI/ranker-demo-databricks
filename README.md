# Product search ranker for Databricks

Train LightGBM LambdaRank on 10,000 synthetic product impressions with a
single CPU process. The demo scores ten products per search, saves and
reloads a model, compares predictions and prints the top five products for
a sample search. You can run it with Python alone. RSI is optional.

## Run the RSI ranker on Databricks

Start here for [onboarding step 5](https://forgetcode.com/account/). This
walkthrough uses the standalone ranker bundled with RSI. It trains on
100 synthetic queries and measures NDCG@3 on 40 held-out queries.
The separate LightGBM example below needs multiple files and a CSV.
The RSI evaluation job accepts a self-contained Python program.

### Setup

Complete the [workspace setup](https://forgetcode.com/rsi/starter.html#databricks)
first. You need active RSI access, Git, a Python 3.10+ environment with
`forgetcode-rsi[tracking]==0.2.11`, a signed-in Codex CLI and a Databricks
profile with access to the App, evaluation job, inbox and MLflow.
Replace `company` with that profile. You can skip the admin steps if the
workspace already has the App.

From this checkout’s root, run the following command beside [ranker.py](ranker.py).
It creates only `rsi.py`. With the `DEFAULT` profile you can omit `--profile company`.

```bash
forgetcode-rsi init --databricks --profile company
```

Compare your generated file with the [public rsi.py example](https://github.com/ForgetCodeAI/forgetcode-website/blob/main/examples/ranker-demo-databricks/reference/rsi.py).
The example uses fictional settings. The CLI gets your job and inbox from
the App. Review the generated file and keep workspace details out of public
commits. If `rsi.py` or `research.py` exists, init stops without replacing it.

Without a checkout, use this alternative where `demo` does not exist.
RSI includes the same standalone ranker automatically.

```bash
forgetcode-rsi init demo --databricks --profile company &&
cd demo
```

### Baseline

Validation sends code to a Databricks job and can incur charges. Even
`run --dry-run` can publish App metadata.

```bash
forgetcode-rsi validate
```

Look for a baseline near 0.8737. Higher is better. Validation checks the
evaluator. It does not call Codex.

### Run with an intent

Check `codex login status` and keep this terminal open.
The generated file defaults to numeric search. Use `--agent codex` for this
intent run. Codex runs on your machine and can send the prompt
and code to your provider. Databricks evaluates the result. Both services
can incur charges. Keep secrets out of the files and intent.

```bash
forgetcode-rsi run --agent codex --intent "Improve NDCG@3 by tuning semantic_scale. Keep the evaluator fixed." --rounds 1 --branches 1 --attempts 1
```

### Review the result

```bash
forgetcode-rsi status
forgetcode-rsi review
```

Compare the best score to the baseline and inspect the proposed change before
using it. One attempt may score lower. Look up the run ID in the App and
check the experiment named after your folder in MLflow. Check for sync
warnings if results are missing.

For numeric search without Codex, replace the run command with
`forgetcode-rsi run --agent local --rounds 1 --branches 1 --attempts 1`.
Omit `--intent` in this mode. Evaluation still runs on Databricks.

## Run LightGBM locally

On macOS or Linux, use Python 3.12 and Git. On a Mac, install OpenMP with
`brew install libomp` if needed. On Debian or Ubuntu the runtime is `libgomp1`.

```bash
git clone https://github.com/ForgetCodeAI/ranker-demo-databricks.git
cd ranker-demo-databricks
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m unittest discover -s tests -v
ranker-demo
```

Expect five passing tests. You can also run `python -m ranker_demo`.
Check `artifacts/ranker.txt` for the trained model and `artifacts/metrics.json`
for the scores and example ranking. To keep earlier results, supply another
output directory with `ranker-demo --output artifacts/run2`.

| Split | Query IDs | Rows | Text match NDCG@5 | LightGBM NDCG@5 |
| --- | --- | ---: | ---: | ---: |
| Training | 0–799 | 8,000 | — | — |
| Validation | 800–899 | 1,000 | 0.7771 | 0.9436 |
| Test | 900–999 | 1,000 | 0.7600 | 0.9596 |

These are local reference results on artificial data. Scores may vary slightly
across platforms. Use validation to select changes and test for the final check.

## How it works

- [products.csv](ranker_demo/products.csv) contains ten consecutive candidates
  per query. Run `python -m ranker_demo.data` from a source checkout to overwrite
  that file with data generated from seed 42.
- Features are text match, category match (binary), price fit, rating (1–5)
  and popularity. Continuous scores other than rating are in [0, 1]. A noisy
  combination of features produces relevance grades from 0 to 3. The model
  cannot use the IDs or relevance grade as features.
- [model.py](ranker_demo/training/model.py) fits 60 trees with LambdaRank.
  All ten products for a query stay in one split.
- [metrics.py](ranker_demo/metrics.py) compares the model with sorting by
  text match. NDCG@5 uses exponential gains, stable ties and zero for a
  group with no relevant results. Each search has equal weight. Use these
  scores for sorting candidates within a query, not as click probabilities.

After training, score two new candidates for the same query in Python.

```python
import lightgbm as lgb
import numpy as np

model = lgb.Booster(model_file="artifacts/ranker.txt")
print(model.feature_name())
x = np.array([[0.8, 1, 0.9, 4.5, 0.6], [0.6, 0, 0.7, 4.8, 0.9]])
scores = model.predict(x, num_threads=2)
print(np.argsort(-scores, kind="stable"), scores)
```

## Validate in Databricks

Use a small CPU cluster with auto-termination and access to a package index
containing LightGBM 4.6.0. The demo uses the driver and bundled CSV.
It does not create tables, registry entries, serving endpoints or jobs.

1. Open **Settings → Linked accounts → Add Git credential → GitHub**.
   Link your Git account and give the Databricks GitHub app access to this
   private repository. An organization admin may need to grant access.
2. Open **Workspace → Create → Git folder** in your home folder. Use
   `https://github.com/ForgetCodeAI/ranker-demo-databricks.git` and select
   `main`. Alternatively, import the source ZIP into your workspace.
3. Open [validate_ranker](validate_ranker.py) at the project root beside
   `ranker_demo/` and `tests/`. Attach CPU compute with Databricks Runtime
   16.4 LTS. Use a fresh notebook session.
4. Choose **Run all**. The first cells install LightGBM and restart Python,
   clearing Python variables. The rest train and reload the model, show
   predictions and run all five tests. Look for approximately
   `PASS | Test NDCG@5 = 0.9596`. Output files are temporary on the driver.
5. If an import fails, check that `Path.cwd()` points at the git folder root
   and that the Python modules and CSV are present. If package installation
   fails, check package index access with your workspace administrator.

See Databricks documentation for [GitHub access](https://docs.databricks.com/aws/en/repos/get-access-tokens-from-git-provider),
[Git folders](https://docs.databricks.com/aws/en/repos/git-operations-with-repos),
[workspace import](https://docs.databricks.com/aws/en/files/workspace-basics)
and [notebook packages](https://docs.databricks.com/aws/en/libraries/notebooks-python-libraries).

## Build a local wheel

The wheel bundles the CSV and training code. Wheels, generated models, the
virtual environment and RSI state are excluded from Git. Nothing is published.

```bash
python -m pip install build
python -m build --wheel
wheel="$PWD/dist/forgetcode_ranker_demo-0.1.0-py3-none-any.whl"
check="$(mktemp -d)"
python -m venv "$check/venv"
"$check/venv/bin/python" -m pip install "$wheel"
(cd "$check" && ./venv/bin/ranker-demo)
```

### Check the wheel separately on Databricks

Upload the wheel into a workspace folder. Open a new notebook outside the
source folder so the installed package is used. Replace the example path
with **Copy path** on your uploaded file. Run these three cells separately.

```python
%pip install /Workspace/Users/YOUR_EMAIL/forgetcode_ranker_demo-0.1.0-py3-none-any.whl
```

```python
dbutils.library.restartPython()
```

```python
import tempfile
from importlib.metadata import version
from ranker_demo.__main__ import run

print(version("forgetcode-ranker-demo"))
report = run(tempfile.mkdtemp())
print(report["test"])
assert report["reload_verified"]
assert report["test"]["ndcg_at_5"] > report["test"]["text_match_ndcg_at_5"]
```

## Optional local RSI validation

Skip this for the standalone model. To run a single offline attempt, use
`python -m pip install forgetcode-rsi==0.2.11` in the activated local environment.
Use a separate checkout without an existing `rsi.py` or `research.py`.
Create the following local `rsi.py` at the project root.

```python
from forgetcode_rsi import Research, LocalRuntime, LocalStateBackend
from ranker_demo.training.model import train
from ranker_demo.metrics import evaluate

research = Research(
    name="Product search demo", target=train, evaluator=evaluate,
    metric="ndcg_at_5", editable_dir="ranker_demo/training",
    agent_runtime=LocalRuntime(agent="local"),
    execution_runtime=LocalRuntime(), state_backend=LocalStateBackend(),
)
research.optimize(rounds=1, branches=1, attempts=1, max_workers=1, budget_hours=0.1)
```

Use a local branch with a committed baseline. This example makes no LLM calls.

```bash
git switch -c local-rsi-demo
git add rsi.py
git commit -m "Configure local ranking experiment"
forgetcode-rsi validate
forgetcode-rsi run --agent local
forgetcode-rsi --web
```

Expect validation NDCG@5 around 0.9436. A candidate can score lower.
The evaluator defaults to validation. Only the training folder is editable.

### Optional publishing to an existing Databricks App

Use this only if your organization has a compatible licensed Forget Code
app with publishing enabled and grants you access to its target project.
With the current Databricks CLI on your laptop, substitute the workspace host.

```bash
python -m pip install 'forgetcode-rsi[publish]==0.2.11'
databricks auth login --host https://YOUR-WORKSPACE-HOST --profile demo
databricks current-user me --profile demo
```

In the local config, import `DatabricksAppStateBackend` from `forgetcode_rsi`
and replace `LocalStateBackend()` with
`DatabricksAppStateBackend(app_name="forget-code", profile="demo")`.
Use the actual app name and add `project_slug="..."` if required. Run
`forgetcode-rsi run --agent local` and compare the run ID and score with
**Past runs**. This sends run metadata and scores to the app. Training
stays local. Keep credentials outside the repo.

For remote evaluation with the standalone ranker, follow
[the RSI walkthrough](#run-the-rsi-ranker-on-databricks) above.
