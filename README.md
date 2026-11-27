# MLflow on AWS — Experiment Tracking & Model Registry for an ML Pipeline

End-to-end MLOps setup that trains a scikit-learn model locally and logs **parameters, metrics, model
signature and model artifacts** to a **self-hosted MLflow 3 tracking server on AWS EC2**, with artifacts
persisted in **Amazon S3** and models versioned in the **MLflow Model Registry**.

The same training script runs in two modes without code changes:

| Mode | Tracking backend | Artifact store | How it is selected |
|---|---|---|---|
| **Local** | SQLite (`mlflow.db`) | `./mlruns/` | default (no env var) |
| **Remote** | MLflow server on EC2 | S3 bucket | `MLFLOW_TRACKING_URI` env var |

**Tech stack:** Python 3.12 · [uv](https://docs.astral.sh/uv/) · scikit-learn · MLflow 3.x · boto3 ·
AWS (IAM, EC2, S3, AWS CLI v2) · Ruff

---

## Contents

- [Architecture](#architecture)
- [What the pipeline does](#what-the-pipeline-does)
- [Project structure](#project-structure)
- [Quick start (local)](#quick-start-local)
- [Running against the AWS tracking server](#running-against-the-aws-tracking-server)
- [AWS setup — Part A: one-time](#aws-setup--part-a-one-time)
- [AWS setup — Part B: every session](#aws-setup--part-b-every-session)
- [Troubleshooting](#troubleshooting)
- [Security notes](#security-notes)
- [Engineering decisions & lessons learned](#engineering-decisions--lessons-learned)
- [Next steps](#next-steps)

---

## Architecture

```
 Local machine (WSL / VS Code)                     AWS  (region eu-north-1)
┌─────────────────────────────┐   HTTP :5000   ┌───────────────────────────────┐
│ uv run python app.py        │ ─────────────► │ EC2 (Ubuntu, t3.small)        │
│ MLFLOW_TRACKING_URI=http:// │  runs, params, │  mlflow server                │
│   <EC2-PUBLIC-DNS>:5000/    │  metrics,      │  backend store: SQLite        │
│                             │  registry      │  (mlflow.db on instance disk) │
└──────────────┬──────────────┘                └───────────────────────────────┘
               │ model artifacts (boto3, direct upload with local AWS credentials)
               ▼
     ┌────────────────────────────────────┐
     │ S3 bucket: ptobarra-mlflowtracking1│
     └────────────────────────────────────┘
```

- Metadata (experiments, runs, params, metrics, registered models) goes to the **MLflow server** on EC2.
- Artifacts (pickled model, `MLmodel`, `requirements.txt`, signature…) are uploaded **by the client
  directly to S3**, so the local machine needs AWS credentials too.

---

## What the pipeline does

[`src/mlflow_aws_dsproject/app.py`](src/mlflow_aws_dsproject/app.py):

1. **Data ingestion** — downloads the
   [Wine Quality (red) dataset](https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv)
   (`;`-separated; 11 physico-chemical features, target `quality`). If the download or parsing fails
   (`URLError` / `ParserError`), the error is logged and the script exits with code `1`.
2. **Split** — `train_test_split` (75 % train / 25 % test) with a fixed seed (`RANDOM_STATE = 42`), so
   runs are **reproducible** and metric differences between runs come only from the hyperparameters.
3. **Train** — [`ElasticNet`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
   regression; `alpha` and `l1_ratio` come from the command line (default `0.5` / `0.5`), same `RANDOM_STATE`.
4. **Evaluate** — RMSE, MAE and R² on the test set.
5. **Track** — in experiment `wine-quality-elasticnet`:
   - `log_param`: `alpha`, `l1_ratio`, `random_state`, `test_size`
   - `log_metric`: `rmse`, `mae`, `r2`
   - model signature inferred with `mlflow.models.infer_signature`
   - model logged with `mlflow.sklearn.log_model` and **registered as `ElasticnetWineModel`**
     (a new version is created on every run) whenever the tracking store is not a plain file store.

Tracking URI resolution (one line, no hardcoded hosts):

```python
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
```

Example output (identical on every run with the default arguments):

```
Elasticnet model (alpha=0.500000, l1_ratio=0.500000):
    RMSE: 0.7436470916334205
    MAE: 0.6042761768399744
    R2: 0.10601910075094556
Successfully registered model 'ElasticnetWineModel'.
Created version '1' of model 'ElasticnetWineModel'.
```

> The model is intentionally a simple linear baseline: the focus of this project is the **MLOps
> infrastructure** (tracking, artifact storage, registry, cloud deployment), not model accuracy.

---

## Project structure

```
mlflow_aws_dsproject/
├── src/mlflow_aws_dsproject/
│   ├── __init__.py
│   └── app.py            # training + MLflow tracking script
├── pyproject.toml        # uv project (mlflow, scikit-learn, boto3)
├── uv.lock               # locked, reproducible dependency set
├── .python-version       # 3.12
├── .env                  # MLFLOW_TRACKING_URI=... (local only, not committed)
├── mlflow.db             # local SQLite tracking store (generated, not committed)
└── mlruns/               # local artifacts (generated, not committed)
```

---

## Quick start (local)

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.12 for you).

```bash
git clone https://github.com/ptobarra/mlflow_aws_dsproject.git
cd mlflow_aws_dsproject
uv sync                                     # creates .venv from uv.lock
```

Train and log to the local SQLite store:

```bash
uv run python src/mlflow_aws_dsproject/app.py              # alpha=0.5, l1_ratio=0.5
uv run python src/mlflow_aws_dsproject/app.py 0.3 0.7      # custom alpha, l1_ratio
```

Browse the local runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000> and stop the UI with **Ctrl+C** when done.

> Run training and the UI as **separate commands** (or chain them with `&&`). Writing both on one line
> passes `uv run mlflow ui …` to `app.py` as arguments → `ValueError: could not convert string to float: 'uv'`.

Lint / format:

```bash
uv run ruff check --fix
```

---

## Running against the AWS tracking server

With the server running (see [Part B](#aws-setup--part-b-every-session)), point the client at it. No
virtualenv activation is needed — `uv run` uses `.venv` automatically.

**Option 1 — `.env` file (recommended):**

```bash
echo 'MLFLOW_TRACKING_URI=http://<EC2-PUBLIC-DNS>:5000/' > .env
uv run --env-file .env python src/mlflow_aws_dsproject/app.py
```

**Option 2 — export for the current shell session:**

```bash
export MLFLOW_TRACKING_URI=http://<EC2-PUBLIC-DNS>:5000/
uv run python src/mlflow_aws_dsproject/app.py
```

**Option 3 — one single command:**

```bash
MLFLOW_TRACKING_URI=http://<EC2-PUBLIC-DNS>:5000/ uv run python src/mlflow_aws_dsproject/app.py
```

`<EC2-PUBLIC-DNS>` looks like `ec2-<a-b-c-d>.eu-north-1.compute.amazonaws.com` and **changes on every
stop/start** of the instance.

**How to tell where the run went:** a remote run prints links such as
`🏃 View run <name> at: http://<EC2-PUBLIC-DNS>:5000/#/experiments/...`. If those lines are missing, the
run was logged **locally** (`mlflow.db` / `mlruns/`).

Then open `http://<EC2-PUBLIC-DNS>:5000` → experiment `wine-quality-elasticnet` and **Models →
`ElasticnetWineModel`**.

---

## AWS setup — Part A: one-time

> Everything uses region **`eu-north-1` (Stockholm)**. The S3 bucket, the EC2 instance and every
> `aws configure` must use the **same region**.

Resources used in this deployment:

| Resource | Name / value |
|---|---|
| IAM user | `mlflowuser` |
| S3 bucket | `ptobarra-mlflowtracking1` |
| EC2 instance | `mlflowtracking1` (Ubuntu, `t3.small`) |
| EC2 key pair (optional) | `ptobarra-20261127-mlflow1` (`.pem`, kept outside the repo) |
| Region / CLI output | `eu-north-1` / `json` |

### 1. IAM user and access key

*An IAM user is an identity with long-term credentials that is used to interact with AWS in an account.*

1. AWS Console → **IAM → Users → Create user** → name `mlflowuser`.
2. **Permissions:** attach policy directly → `AdministratorAccess` (acceptable for a course; use least
   privilege in real projects — see [Next steps](#next-steps)).
3. Open the user → **Security credentials → Create access key** → use case **Command Line Interface (CLI)**.
4. Click **Download .csv file** before **Done** — the secret is shown only once.
   Store the CSV **outside** any project folder. Never commit it.

> If the user page shows *"Unexpected error … iam:GetLoginProfile … explicit deny in a service control
> policy"*, ignore it: the account's organization blocks console passwords for IAM users. Access keys still work.

### 2. AWS CLI v2 on the local machine (WSL)

```bash
sudo apt update && sudo apt install -y unzip curl
cd /tmp
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip -q awscliv2.zip
sudo ./aws/install
rm -rf aws awscliv2.zip

aws --version                 # shows the installed version
aws configure                 # access key ID, secret access key, region: eu-north-1, output: json
aws sts get-caller-identity   # checks your credentials work
aws s3 ls                     # lists your S3 buckets (empty until you create one)
```

Expected identity (IDs redacted):

```json
{
    "UserId": "AIDA****************",
    "Account": "<12-digit-account-id>",
    "Arn": "arn:aws:iam::<12-digit-account-id>:user/mlflowuser"
}
```

- When `aws configure` asks *"Configure AWS skills and the AWS MCP server for your AI coding agent(s)?"* → answer `n`.
- Running `aws` with no subcommand prints *"the following arguments are required: command"* — that is not an install error.

### 3. S3 bucket

AWS Console → **S3 → Create bucket**

- Name: `ptobarra-mlflowtracking1`. S3 names are **globally unique**: never reuse the course name
  `mlflowtracking1` — it belongs to another AWS account and uploads fail with `AccessDenied`.
- Region: `eu-north-1`.
- Leave defaults (block public access **ON**).

### 4. EC2 instance

AWS Console → **EC2 → Launch instance**

- **Name:** `mlflowtracking1`
- **AMI:** Ubuntu Server (64-bit x86)
- **Instance type:** **`t3.small` (2 GB RAM)**.
  `t3.micro` (1 GB) runs out of memory starting MLflow 3.x (workers die / `Exit 137` / instance freezes).
- **Key pair:** optional (connection is done with EC2 Instance Connect).
- **Security group inbound rules:**

  | Type       | Port | Source |
  |------------|------|--------|
  | SSH        | 22   | Anywhere (needed for EC2 Instance Connect) or restrict to the Instance Connect range of the region |
  | Custom TCP | 5000 | **My IP** (MLflow has no login — do not open to 0.0.0.0/0) |

To change the type of an existing instance: **Instance state → Stop** → **Actions → Instance settings →
Change instance type** → **Start**.

### 5. Connect to the instance

EC2 → select instance → **Connect** (main button, not the shortcut) → tab **EC2 Instance Connect**
→ Public IP → **Username: `ubuntu`** (the default `ec2-user` only works on Amazon Linux) → **Connect**.

### 6. Prepare the instance (run once on EC2)

```bash
sudo apt update

# 2 GB swap as safety margin (persists across reboots)
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h                                  # Swap: 2.0Gi

# uv instead of pip / pipenv / virtualenv
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env              # puts uv on PATH in this session

# Project for the server
mkdir ~/mlflow && cd ~/mlflow
uv init --bare --name mlflow-server      # creates pyproject.toml only; name must NOT be "mlflow"
uv add mlflow awscli boto3               # creates .venv and installs everything

# Credentials on the instance (same key ID / secret, region eu-north-1, json)
uv run aws configure
uv run aws sts get-caller-identity
```

<details>
<summary><b>Mapping from the course's pip / pipenv commands to uv</b></summary>

The original course runs these on the EC2 machine:

```bash
sudo apt update
sudo apt install python3-pip
sudo apt install pipenv
sudo apt install virtualenv
mkdir mlflow
cd mlflow
pipenv install mlflow
pipenv install awscli
pipenv install boto3
pipenv shell
aws configure
mlflow server -h 0.0.0.0 --default-artifact-root s3://mlflowtracking1
```

| Course (pip / pipenv)                            | This project (uv)                                   |
|--------------------------------------------------|-----------------------------------------------------|
| `sudo apt install python3-pip pipenv virtualenv` | `curl -LsSf https://astral.sh/uv/install.sh \| sh`  |
| (pipenv creates the env implicitly)              | `uv init --bare --name mlflow-server`               |
| `pipenv install mlflow awscli boto3`             | `uv add mlflow awscli boto3`                        |
| `pipenv shell`                                   | `source .venv/bin/activate` or prefix with `uv run` |
| `aws configure`                                  | `uv run aws configure`                              |
| `mlflow server …`                                | `uv run mlflow server …`                            |
| `source activate venv/` + `export MLFLOW_TRACKING_URI=…` (local) | `uv run --env-file .env …` (no activation needed) |

Replace `mlflowtracking1` with **your own** bucket name (here `ptobarra-mlflowtracking1`).

</details>

---

## AWS setup — Part B: every session

### 1. Start the instance

EC2 → instance → **Instance state → Start** → wait until **Status and alarms** shows all checks **passed**.

The **Public IPv4 DNS changes after every stop/start**. Copy the new one from the instance details page
(format `ec2-<a-b-c-d>.eu-north-1.compute.amazonaws.com`). The UI is also reachable via the public IP:
`http://<PUBLIC-IP>:5000`.

### 2. Connect and start MLflow in the background

Connect with EC2 Instance Connect (username `ubuntu`), then:

```bash
cd ~/mlflow
nohup uv run mlflow server \
  --host 0.0.0.0 --port 5000 \
  --workers 1 \
  --allowed-hosts "*" \
  --cors-allowed-origins "*" \
  --default-artifact-root s3://ptobarra-mlflowtracking1 \
  > mlflow.log 2>&1 &

tail -f mlflow.log
```

Wait for:

```
Application startup complete.
Uvicorn running on http://0.0.0.0:5000
```

Then press **Ctrl+C** — this only stops `tail`, the server keeps running.

Why these flags:

- `--host 0.0.0.0` — listen on all interfaces, not just localhost.
- `--allowed-hosts "*"` — MLflow 3.x only accepts `localhost` by default; without this, requests to the public DNS are rejected.
- `--cors-allowed-origins "*"` — the UI calls the REST API (e.g. `runs/search`) from the public-DNS origin,
  which MLflow 3.x blocks by default; without this the Runs list shows `INTERNAL_ERROR`. `"*"` is acceptable
  here only because port 5000 is restricted to **My IP** (the DNS changes on every restart, so a fixed origin
  would need updating each session).
- `--workers 1` — keeps memory usage low on small instances.
- `--default-artifact-root s3://…` — artifacts of **new** experiments go to S3.
- `nohup … &` — runs in the background so the terminal stays usable and logs go to `mlflow.log`.

### 3. Verify

```bash
curl -s http://localhost:5000/health     # → OK
pgrep -af "mlflow server"                # process is listed
```

Browser: `http://<EC2-PUBLIC-DNS>:5000` → MLflow UI.

### 4. Point local code to the server

Update `.env` (or `MLFLOW_TRACKING_URI`) with the **new** public DNS and run the pipeline as described in
[Running against the AWS tracking server](#running-against-the-aws-tracking-server).

The local machine also needs AWS credentials (Part A, step 2) because artifacts are uploaded directly to S3 by the client.

### 5. Stop everything when done

On EC2:

```bash
pkill -f "mlflow server"
```

Then in the console: **Instance state → Stop** (not Terminate) to save credits.
Stopped instances still bill for the EBS disk (cents/month); `~/mlflow`, `.venv`, `mlflow.db`, swap and
credentials are kept.

> `mlflow.db` (runs, params, metrics) lives on the instance disk. **Terminating** the instance deletes it.
> Artifacts in S3 are not affected.

---

## Troubleshooting

### Server (EC2)

| Symptom | Cause | Fix |
|---|---|---|
| Log loops `Waiting for child process … / Child process … died`, `Exit 137`, terminal freezes | Out of memory (t3.micro) | Use `t3.small`, add swap, `--workers 1` |
| Browser: `ERR_CONNECTION_RESET` | Server not running / still starting / killed | Check `tail mlflow.log`, `curl localhost:5000/health` |
| Browser: timeout | Security group missing port 5000 for your IP, or your IP changed | Edit inbound rule → Custom TCP 5000 → My IP |
| Log: `Security middleware enabled with default settings (localhost-only)` | Missing `--allowed-hosts` | Restart with `--allowed-hosts "*"` |
| UI Runs list shows `INTERNAL_ERROR`; log shows `Blocked cross-origin request` and `runs/search` → `403` | Missing `--cors-allowed-origins` | Restart with `--cors-allowed-origins "*"` |
| `uv add`: *self-dependencies are not permitted* | Project named `mlflow` | `rm pyproject.toml && uv init --bare --name mlflow-server` |
| Ctrl+C doesn't stop the server, logs print over the prompt | Server runs in background | `pkill -f "mlflow server"` (if needed `pkill -9 -f mlflow`, `sudo fuser -k 5000/tcp`) |
| Shell shows `>` after a command | Unclosed quote | Ctrl+C and retype with both quotes |
| Instance Connect fails | Username `ec2-user` on Ubuntu | Use username `ubuntu` |
| Can't type in terminal / instance unresponsive | Instance frozen (OOM) | EC2 → **Instance state → Reboot**, then fix memory |
| `uv: command not found` in new session | PATH not loaded | `source $HOME/.local/bin/env` |

Useful checks on the instance:

```bash
free -h                                        # memory and swap
sudo dmesg | grep -i -E "killed process|out of memory"
tail -n 50 ~/mlflow/mlflow.log
sudo ss -ltnp | grep 5000                      # who is listening on 5000
```

### Client (local)

| Symptom | Cause | Fix |
|---|---|---|
| `MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode…` | MLflow 3.x rejects the plain file store (e.g. `set_tracking_uri("")`) | Use a database URI (`sqlite:///mlflow.db`) or the remote server URI; set it **before** `start_run()` |
| `S3UploadFailedError … AccessDenied … PutObject` to `mlflowtracking1/...` | Server started with someone else's bucket | Restart server with `--default-artifact-root s3://<your-bucket>` **and** use a new experiment (see below) |
| Still uploading to the old bucket after fixing the server | An experiment's artifact location is fixed when it is created (`Default` / id 0 keeps the old bucket) | `mlflow.set_experiment("<new-name>")` — the script uses `wine-quality-elasticnet` |
| `AccessDenied` with the correct bucket | IAM user lacks S3 permissions | Allow `s3:PutObject`, `s3:GetObject`, `s3:ListBucket` on the bucket |
| Run has no "View run at http://ec2-…" link, `mlflow.db` / `mlruns/` updated | `MLFLOW_TRACKING_URI` not set → local fallback | `uv run --env-file .env …` or `export MLFLOW_TRACKING_URI=…` |
| Runs log to the wrong place / connection refused | Old DNS after stop/start | Update `MLFLOW_TRACKING_URI` / `.env` with the new public DNS |
| `ValueError: could not convert string to float: 'uv'` | Two commands written on one line | Run them separately or chain with `&&` |
| Warning `` `artifact_path` is deprecated `` | Old `log_model(model, "model")` API | Use `log_model(model, name="model")` |

---

## Security notes

- Never commit access keys (`.csv`, `~/.aws/credentials`), `.env` or `.pem` files to Git/GitHub/DagsHub.
  Never show them in screenshots.
- If a key is exposed: IAM → user → **Security credentials** → create a new key → `aws configure` →
  **Deactivate** and **Delete** the old one.
- Keep port 5000 restricted to **My IP**; MLflow has no authentication.
- `mlflowuser` has `AdministratorAccess`: delete the user or its keys when the course section is finished.
- Better practice: attach an **IAM role** with S3 access to the EC2 instance instead of running
  `aws configure` with keys on it.

---

## Engineering decisions & lessons learned

- **Environment-driven configuration** — the tracking URI is read from `MLFLOW_TRACKING_URI` with a
  SQLite fallback, so the same code runs locally and against the cloud server with no edits.
- **Reproducibility & fail-fast** — fixed seed for both the data split and the model (logged as run
  params), and explicit handling of download/parse errors with a non-zero exit code.
- **uv instead of pip / pipenv / virtualenv** — one tool for Python versions, virtualenvs and a lockfile,
  used both locally and on the EC2 server for reproducible environments.
- **MLflow 3.x migration** — adapted the course code (written for MLflow 2.x) to MLflow 3: database backend
  instead of the deprecated file store, `log_model(name=...)`, model signatures, and the new
  `--allowed-hosts` / `--cors-allowed-origins` security middleware on the server.
- **Right-sizing the server** — diagnosed OOM kills (`Exit 137`) on `t3.micro`; fixed with `t3.small`,
  2 GB swap and a single worker.
- **Artifact store debugging** — traced an S3 `AccessDenied` to a globally-unique bucket name owned by
  another account, and to experiments pinning their artifact location at creation time.
- **Cost & security hygiene** — stop (not terminate) the instance after each session, port 5000 limited to
  one IP, keys kept out of the repository.

---

## Next steps

- Replace access keys on EC2 with an **IAM instance role**; least-privilege S3 policy for the client.
- Move the backend store from SQLite on the instance disk to **Amazon RDS (PostgreSQL)**.
- Put the server behind a reverse proxy with **authentication / HTTPS** (or MLflow's basic auth app).
- Elastic IP or DNS record so the tracking URI does not change on restart.
- Hyperparameter sweep over `alpha` / `l1_ratio`, unit tests and a CI pipeline (Ruff + pytest) with GitHub Actions.
- Containerize the training job and the server (Docker) and serve the registered model with `mlflow models serve`.

---

## License

Released under the [MIT License](LICENSE) © 2026 Pedro Tobarra.
