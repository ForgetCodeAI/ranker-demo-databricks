# ranker-demo-databricks

Run the [ranker-demo XGBoost model](https://github.com/ForgetCodeAI/ranker-demo/tree/cb22bedd596b2d84c7b10bfa24782b9e4dc8cfbe) with ForgetCode RSI on Databricks. The trainer and evaluator are identical in both demos. Codex proposes changes locally, a Databricks job evaluates them, and RSI publishes results to the App and MLflow.

The synthetic data has 100 queries with 10 documents each. [ranker.py](ranker.py) fits 80 trees on the first 80 queries. [evaluator.py](evaluator.py) independently recreates the data and measures mean **NDCG@10** on the last 20 queries. Higher is better.

## Setup and local baseline

Start in this checkout with Python 3.10+, Git and a virtual environment. You can run the baseline without signing in.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ranker.py
```

Expect `ndcg_at_10` near **0.9758**. Scores can vary across library versions. On macOS, XGBoost also needs an OpenMP runtime.

## Databricks onboarding

Follow [your account’s five steps](https://forgetcode.com/account/) in the same terminal. **If your team already has the RSI App, skip steps 2 and 4.** See the [workspace setup guide](https://forgetcode.com/rsi/starter.html#databricks) for permissions, deployment prerequisites and upgrades.

### 1. Sign in to ForgetCode

The requirements include `forgetcode-rsi[tracking]==0.2.11`. Use your account page’s login command if you need to select an organization. Approve your device code in the browser and check for `rsi:use`.

```sh
forgetcode-rsi login
forgetcode-rsi status --account
```

### 2. Get the installer (admin only)

```sh
forgetcode-rsi packages install databricks
```

### 3. Sign in to Databricks

Use the Databricks CLI. Replace the example host with your workspace URL and use your profile name in place of `company` throughout.

```sh
databricks auth login --host https://your-workspace.example.com --profile company
databricks current-user me --profile company
```

### 4. Deploy the App (admin only)

Preview the deployment and check the workspace, operator, resources and costs.

```sh
forgetcode-rsi-databricks install --profile company --dry-run
```

If you approve the plan, apply it. This creates resources and stores a runtime credential in Databricks Secrets. The CPU check submits work and the probe may wake compute. Charges may apply.

```sh
forgetcode-rsi-databricks install --profile company --apply --check
forgetcode-rsi-databricks status --profile company --probe
```

### 5. Initialize this repo and run an experiment

You need App publishing access, permission to run and read the evaluation job, upload and delete access to its inbox, and MLflow write access. The **job environment** also needs compatible NumPy, scikit-learn and XGBoost versions from [requirements.txt](requirements.txt). Local pip installs do not update the worker. The installer’s CPU check does not test XGBoost.

Run these commands once from this repository’s root. Use the existing-repo path in step 5. The CLI’s fresh demo uses a different ranker and metric.

```sh
forgetcode-rsi init --databricks --profile company &&
git apply reference/xgboost.patch
```

Init reads the job and inbox from the App and creates `rsi.py`. The [patch](reference/xgboost.patch) connects the separate evaluator, selects NDCG@10 and Codex, and limits the search to one round, one branch and one attempt with a 30-minute budget. It preserves your workspace settings. Review the result against [the example rsi.py](reference/rsi.py), which contains fictional values. Keep your generated configuration and local run history out of Git.

If you already have `rsi.py` or `research.py`, stop and compare it with the example before making changes. Apply the patch only to a newly generated RSI 0.2.11 file. If it fails, inspect the differences before continuing.

**Validation submits a baseline job.** Validation and runs send Python code to Databricks and can incur charges. Even `run --dry-run` can publish App metadata.

```sh
forgetcode-rsi validate
```

Compare `ndcg_at_10` with the local baseline. A missing module on the job requires a workspace administrator to check the worker environment. Validation does not call Codex.

Use a signed-in Codex CLI with a model your account supports. Code and prompts may go to your provider and incur charges. Keep the terminal open and secrets out of the project.

```sh
codex login status
forgetcode-rsi run --intent "Try stronger regularization"
forgetcode-rsi status
forgetcode-rsi review
```

For another run, try `--intent "Tune tree depth and regularization to improve NDCG@10. Keep the evaluator fixed."` The trainer has no numeric arguments, so use an LLM agent for this demo.

Review the proposed training change against the baseline. One attempt may score lower. Look for the run ID in the RSI App and check the MLflow experiment named after your checkout folder. Check for sync warnings if results are missing. Local checkpoints stay in `.forgetcode-rsi/`.

The [previous LightGBM notebook and wheel example](https://github.com/ForgetCodeAI/ranker-demo-databricks/tree/6c9dc216ba9f09cc8284fe72c6a2a8a762534399) remains available in Git history.
