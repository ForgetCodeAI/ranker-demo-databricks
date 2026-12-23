# Reference only. The job ID, volume and experiment here are examples.
# Generate your workspace settings from the repository root with
# forgetcode-rsi init --databricks --profile company
# Then run git apply reference/xgboost.patch before validation.

from forgetcode_rsi import (
    Research, LocalRuntime, DatabricksRuntime, MLflowTracker, DatabricksAppStateBackend,
)
from evaluator import evaluate
from ranker import train

# Use the same workspace profile for Jobs, MLflow and the App.
profile = 'company'
research = Research(
    name="ranker-demo-databricks",
    target=train,
    evaluator=evaluate,
    metric="ndcg_at_10",
    agent_runtime=LocalRuntime(agent='codex'),
    # Each evaluation sends the standalone candidate and evaluator to this job.
    execution_runtime=DatabricksRuntime(
        profile=profile, job_id=123, compute='cpu',
        volume='/Volumes/example/rsi/evaluations/inbox',
    ),
    tracker=MLflowTracker(
        experiment_name='/Users/example/ranker-demo-databricks', tracking_uri=f"databricks://{profile}",
    ),
    # Keep local checkpoints and publish metrics to the App.
    state_backend=DatabricksAppStateBackend(
        profile=profile, app_name='forget-code', project_slug=None,
    ),
)

research.optimize(
    rounds=1, branches=1, attempts=1,
    max_workers=1, budget_hours=0.5,
)
