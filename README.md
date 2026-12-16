# FedGuard

**Privacy-Preserving Federated Fraud Detection Across Banks**

Several banks train one shared fraud-detection model without sharing raw transaction data. Each bank trains locally and only sends model updates, protected by differential privacy and secure aggregation, to a central server that also detects malicious banks. A dashboard shows training live.

See [PLAN.md](PLAN.md) for the full build plan.

| Module | Folder |
|---|---|
| 1. Data Preprocessing & Bank Partitioning | `fedguard/data/` |
| 2. Local Model Training (client banks) | `fedguard/client/`, `fedguard/models/` |
| 3. Federated Aggregation Server (FedAvg / FedProx) | `fedguard/server/` |
| 4. Privacy Layer (DP + Secure Aggregation) | `fedguard/privacy/` |
| 5. Malicious Client Detection | `fedguard/defense/` |
| 6. Monitoring & Analytics Dashboard | `api/`, `dashboard/` |

**Tech stack:** Python, PyTorch, Flower, Opacus, Scikit-learn, Pandas, FastAPI, PostgreSQL, React + Tailwind + Chart.js, Docker.

---

## Setup (Phase 0)

### Requirements
- Linux / macOS (Windows: use WSL)
- **Python 3.10, 3.11 or 3.12** (3.13 is not yet supported by Opacus/Flower). Check with `python3 --version`.
- ~5 GB free disk (libraries + datasets)
- Node.js 18+ and Docker are needed later (Phases 6 and 7), not now.

### 1. Install Python dependencies
From the `FedGuard` folder:
```bash
bash setup.sh            # auto-detects an NVIDIA GPU
# or
bash setup.sh --cpu      # force the smaller CPU-only PyTorch
```
This creates a `.venv` virtual environment, installs PyTorch and everything in `requirements.txt`, creates `.env` from `.env.example`, and runs the setup check.

If your system Python is 3.13 or newer, install Python 3.11 with uv (it doesn't touch the system Python):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc          # or open a new terminal
uv python install 3.11
bash setup.sh             # now picks up 3.11 automatically
```

### 2. Activate the environment (every new terminal)
```bash
source .venv/bin/activate
```

### 3. Get a Kaggle API token (for datasets)
1. Sign in at kaggle.com → profile picture → **Settings** → **API** → create a new token and copy it.
2. Save it (replace `YOUR_TOKEN`; never commit or share it):
   ```bash
   mkdir -p ~/.kaggle
   echo "YOUR_TOKEN" > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```
   Older Kaggle accounts may download a `kaggle.json` file instead; put that in `~/.kaggle/kaggle.json`.
3. Check it works: `kaggle datasets list -s paysim` (inside the activated `.venv`).

### 4. Download datasets
```bash
bash scripts/download_data.sh          # PaySim + Kaggle Credit Card (default)
bash scripts/download_data.sh ieee     # optional: IEEE-CIS (accept competition rules on Kaggle first)
```
Files land in `data/raw/paysim/`, `data/raw/creditcard/`, `data/raw/ieee/`.

### 5. Verify
```bash
python scripts/check_setup.py
pytest
```
Every line of the check should be `[ OK ]` (IEEE-CIS may show `[WARN]` if skipped).

---

## Phase 1: Prepare the data (Module 1)
```bash
python -m fedguard.data.prepare --both          # PaySim: IID and non-IID splits into 5 banks
python -m fedguard.data.prepare --dataset creditcard --both   # optional second dataset
pytest                                          # all tests should pass
```
This samples 1,000,000 PaySim rows (same fraud rate; change `FG_MAX_ROWS` in `.env`, 0 = all 6.3M), engineers features, holds out 20% as the server's test set, splits the rest across the banks, and scales the data using only per-bank summary statistics (federated scaling). Outputs:
- `data/partitions/<dataset>/<iid|non_iid>/bank_1.csv ... bank_5.csv` and `stats.csv`
- `data/processed/<dataset>/test.csv`, `meta.json`, `scaler.json`
- `experiments/results/partition_<dataset>_<scheme>.png` (chart for the report)

EDA for the report: `jupyter notebook notebooks/01_eda_paysim.ipynb` (saves figures to `experiments/results/`).

## Phase 2: Model and baselines (Module 2)
```bash
python -m fedguard.baselines.centralized                 # non-IID split, 10 epochs
python -m fedguard.baselines.centralized --scheme iid    # same on the IID split
```
Trains `FraudNet` (a small neural network, `fedguard/models/fraud_net.py`) two ways and tests both on the server's test set:
- **Centralized:** all banks' data pooled. Upper bound (what you could do if privacy didn't matter).
- **Local-only:** each bank trains alone on its own data. What banks do today; federated learning should beat this.

Results: `experiments/results/baseline_<dataset>_<scheme>.csv / .json / .png`.
The federated client for each bank is `fedguard/client/bank_client.py` (used from Phase 3).

## Phase 3: Federated learning (Module 3)
```bash
python -m fedguard.server.server_app                         # one run: FedAvg, non-IID, 20 rounds
python -m fedguard.server.server_app --strategy fedprox      # FedProx instead
python -m experiments.fl_comparison                          # FedAvg vs FedProx on IID and non-IID (4 runs)
```
Runs a Flower simulation: each bank is a Flower client holding only its own data; the server (`fedguard/server/strategies.py`) only receives model weights, averages them (FedAvg, weighted by bank size), and tests the new global model on its test set after each round. FedProx adds a term that stops banks with very different data from pulling the model apart.

By default the banks run one after another in one process (`--engine local`, works on any machine). `--engine ray` uses Flower's Ray simulation with one process per bank; Ray can fail to start workers on some setups (e.g. project paths containing an apostrophe).

Each run is logged to `experiments/results/runs/<run>/` (`rounds.csv` = global test metrics per round, `clients.csv` = each bank's loss and update size per round, `run.json` = settings + final result). The comparison writes `experiments/results/fl_comparison.csv` and `fl_comparison.png` (federated vs centralized vs local-only).

## Phase 4: Privacy layer (Module 4)
```bash
python -m experiments.secure_agg_demo                     # shows what the server sees (masked) vs the real update
FG_DP_ENABLED=true FG_SECURE_AGG_ENABLED=true python -m fedguard.server.server_app   # one private run
python -m experiments.privacy_tradeoff                    # no privacy vs secure agg vs DP at epsilon 10, 5, 3, 1
```
- **Differential privacy** (`fedguard/privacy/dp.py`, Opacus DP-SGD): each transaction's gradient is clipped and Gaussian noise is added, so the model barely depends on any single transaction. Noise is calibrated so each bank spends at most `FG_DP_TARGET_EPSILON` over all rounds; the epsilon spent is logged every round.
- **Secure aggregation** (`fedguard/privacy/secure_agg.py`): banks agree on pairwise secrets (Diffie-Hellman) and add masks that cancel in the sum. The server can only recover the total, never one bank's update. Exact (fixed-point, mod 2^64).
- DP settings were tuned on PaySim: clipping bound 20 and learning rate 0.01 (`FG_DP_MAX_GRAD_NORM`, `FG_DP_LEARNING_RATE`). A clipping bound of 1 cuts every fraud example's gradient down to the size of a genuine one, which cancels the class weighting and the model stops detecting fraud.

Outputs: `experiments/results/privacy_tradeoff.csv`, `privacy_tradeoff.png`, `privacy_budget.png`, `secure_agg_demo.txt`.

## Phase 5: Malicious bank detection (Module 5)
```bash
python -m experiments.attack_defense          # 4 attacks x 7 defences, one malicious bank (bank_2), 10 rounds each
FG_ATTACK_TYPE=scaling FG_DEFENSE=fedguard python -m fedguard.server.server_app   # one run
```
- **Attacks** (`fedguard/client/attacks.py`): `label_flip` (trains with fraud/genuine swapped), `noise` (sends random weights), `scaling` (label-flipped update boosted 10x and claims 10x more data, i.e. model replacement).
- **Defences** (`fedguard/defense/`): `norm` (update more than 3x the median size), `cosine` (update points away from the median direction), `krum`, `trimmed_mean`, `median`, and **`fedguard`**: norm + cosine checks feeding a per-bank **trust score** (halves when flagged, recovers +0.1 per clean round, excluded below 0.5).
- Defences need to see individual updates, so they cannot be combined with secure aggregation (the run stops with an explanation). This is a known open problem in federated learning and is discussed in the report.

Outputs: `experiments/results/attack_defense.csv` (F1, detection rate, false-alarm rate per attack x defence), `attack_defense.png`, `attack_rounds.png`, `attack_trust.png`. Per-bank decisions for every round are in each run's `clients.csv` (`norm_ratio`, `cosine`, `flagged`, `included`, `trust`).

## Phase 6: Monitoring dashboard (Module 6)
One-time setup:
```bash
pip install -r requirements.txt                  # adds httpx / websockets
sudo apt install nodejs npm                      # Node.js 18+ for the dashboard
cd dashboard && npm install && npm run build && cd ..
```
Every time:
```bash
docker compose up -d db                          # PostgreSQL in Docker (port 5433)
python -m api.import_runs                        # load your Phase 3-5 experiment runs into the database
python -m api.main                               # API + dashboard on http://localhost:8000
```
Open **http://localhost:8000**. API docs (all endpoints, try them live): http://localhost:8000/docs.

Pages: **Overview** (federation stats, latest run, recent alerts) · **Training** (start a run with any settings and watch it live; per-round F1/precision/recall/PR-AUC and loss) · **Banks** (data per bank, each bank's loss and update size per round) · **Privacy** (privacy vs accuracy across DP runs, epsilon spent per bank) · **Security** (trust scores, update size/direction per bank, alert log, attack x defence table) · **Predict** (score one transaction with a trained global model, with red-flag explanations).

With `FG_DB_LOGGING=true` in `.env`, every training run (command line, experiments or dashboard) writes its rounds to PostgreSQL as it trains. If the database is not running, training still works and logs to CSV only.

Developing the dashboard with hot reload: `cd dashboard && npm run dev` → http://localhost:5173 (API must be running).

Database tables (`api/models.py`): `runs`, `round_metrics`, `client_metrics`, `alerts`, `predictions`.

## Phase 7: Everything in Docker (each bank is its own container)
```bash
docker compose up --build               # first time builds the image (~5-10 min), then trains once
```
Open **http://localhost:8000** (or the `API_PORT` in your `.env`) and watch the run on the Training page.

What starts (`docker-compose.yml`):

| Container | Runs | Can see |
|---|---|---|
| `fedguard-db` | PostgreSQL | dashboard data only |
| `fedguard-api` | FastAPI + React dashboard | all data, read-only (for the dashboard's simulation runs) |
| `fedguard-server` | Flower aggregation server (`--engine grpc`) | only the global test set |
| `fedguard-bank-1` … `fedguard-bank-5` | one bank each (`fedguard/client/run_bank.py`) | **only its own `bank_<n>.csv`** |

Banks talk to the server over the Docker network (`fl-server:8080`); only model weights travel. The server and banks exit when training ends; the database and dashboard keep running.

Train again without restarting the database and dashboard (any `.env` setting can be put in front):
```bash
./scripts/docker_fl.sh
FG_NUM_ROUNDS=10 ./scripts/docker_fl.sh
FG_ATTACK_TYPE=scaling FG_MALICIOUS_BANKS=2 FG_DEFENSE=fedguard ./scripts/docker_fl.sh
FG_DP_ENABLED=true FG_DP_TARGET_EPSILON=5 ./scripts/docker_fl.sh
FG_SECURE_AGG_ENABLED=true ./scripts/docker_fl.sh
```

Prove data isolation (for the report):
```bash
docker compose run --rm --no-deps bank-3 ls -R /app/data      # bank 3 sees only bank_3.csv
docker compose run --rm --no-deps fl-server ls -R /app/data   # server sees no bank files
```

Useful commands: `docker compose ps` (status) · `docker compose logs -f fl-server` (server log) · `docker compose logs bank-2` · `docker compose down` (stop all; `down -v` also deletes the database).

The same networked mode works without Docker: `python -m fedguard.server.server_app --engine grpc` in one terminal, then `FG_BANK_ID=1 FG_SERVER_ADDRESS=127.0.0.1:8080 python -m fedguard.client.run_bank` (and 2..5) in others.

Notes: containers use the CPU build of PyTorch (the GPU is used by the non-Docker runs), so a 20-round run takes a few minutes longer. Files written to `experiments/results/` stay owned by your user.

## Phase 8: Bank portal (each bank's own dashboard)
The dashboard now has logins. Accounts are created the first time the API starts:

| Username | Password (default) | Sees |
|---|---|---|
| `admin` | `admin123` | the federation view (Phases 6-7) + every bank's portal |
| `bank1` … `bank5` | `bank123` | **only its own bank** |

Change the defaults in `.env` before the first start (`FG_ADMIN_PASSWORD`, `FG_BANK_PASSWORD`, `FG_SECRET_KEY`), or later via http://localhost:8000/docs → `POST /api/auth/password`.

Bank portal pages:
- **Home:** the bank's numbers at a glance and what needs attention.
- **Upload & scan:** upload a CSV of transactions (PaySim columns, optional `isFraud`). The global model scores every row and shows the suspicious ones with the reasons (top features + red flags), where fraud concentrates (type, amount, hour), and **prevention tips**. Download the flagged rows as CSV. With `isFraud`, **Train with this data** fine-tunes a copy of the global model locally, shows before/after, and adds the data to this bank's next federated round.
- **My data:** data-quality checks and how this bank's data differs from the federation (from shared averages only).
- **My training:** this bank's loss, update size, ε and trust per round, next to the other banks' average.
- **My security:** trust score, times flagged/excluded, why, and what to check if an honest bank gets flagged.
- **My privacy:** the bank's own DP choice (follow the federation / always on with its own ε / off). Applied by that bank's client from the next run.
- **My logs:** one timeline of the bank's rounds, alerts and uploads.

Demo files for the upload page (transactions that were not used for training):
```bash
python -m scripts.make_sample_upload        # -> data/samples/bank_upload_labelled.csv and bank_upload_unlabelled.csv
```

Access rules (enforced by the API, `api/auth.py`): a bank's login token carries its bank id, and every `/api/bank/...` request uses that id, so a bank can never ask for another bank's data; all federation pages (`/api/runs`, `/api/overview`, …) are admin-only. Uploaded files stay in `data/uploads/bank_<n>/`, which in Docker is mounted only into that bank's container (read-only) and the portal API.

New tables: `users`, `bank_settings`, `uploads`. Tests: `tests/test_bank_portal.py`.

After updating: `pip install -r requirements.txt` is not needed (no new packages). Rebuild the dashboard (`cd dashboard && npm run build`) or, with Docker, `docker compose up -d --build api`.

## Phase 8b: Operations & reporting
- **Model versions:** after every round the global model is saved to `experiments/results/runs/<run>/versions/round_XXX.pt` with a **SHA-256 checksum**. Training page → *Model versions*: see F1 per version and **Make active** to roll back (the file's checksum is checked first; a changed file is refused). The active model is used by Predict and the bank scans, and a new run can start from it (tick *continue from the active model*, or `FG_START_FROM_ACTIVE=true`).
- **Model check at the banks:** the checksum is sent with the model each round; every bank recomputes it and reports `checksum ok` (Banks page, bank portal *My training*).
- **Communication cost:** bytes each bank sent, bytes sent to the banks, time per round (Training page) and per bank per round (Banks page, bank portal).
- **Bank status (live):** each bank reports online/offline, round, CPU, RAM and GPU every 5 s (Banks page; the bank's own status on its portal home). Try it with `./scripts/docker_fl.sh` and watch the Banks page.
- **Reports:** Training page → *Download*: **PDF report** (settings, charts, alerts, model checksums) and CSV files (rounds, banks, alerts).
- **What stays in the bank vs what is sent:** see [docs/data_boundary.md](docs/data_boundary.md).

New API (admin only): `/api/runs/{id}/versions`, `/api/models/active` (GET/POST/DELETE), `/api/banks/status`, `/api/runs/{id}/cost`, `/api/runs/{id}/export/{rounds|clients|alerts}.csv`, `/api/runs/{id}/report.pdf`; bank: `/api/bank/status`. New table `bank_heartbeats`; new columns in `round_metrics` and `client_metrics` are **added automatically** to your existing database when the API starts. Tests: `tests/test_ops.py`.

After updating: `pip install psutil` (CPU/RAM readings; optional), rebuild the dashboard (`cd dashboard && npm run build`) or, with Docker, `docker compose build && docker compose up -d api`.

## Phase 8c: Extras
| Feature | Where to see it |
|---|---|
| **Smaller updates (fp16)** | Banks send the *change* to the model in float16, about half the bytes (`FG_COMPRESS=fp16`, `none` to turn off; secure aggregation always sends full precision). Comm cost column on the Training page. |
| **Live training console** | Bank portal → *My logs*: the bank's own lines live while a run trains (model received + checksum, rows trained, loss, ε, bytes sent). |
| **Pause / resume / stop** | Training page, while a run is live. The run waits between rounds; *Stop* ends it cleanly with status "stopped". |
| **Sessions that expire** | Login tokens last `FG_ACCESS_MINUTES` (30); the dashboard renews them silently with a refresh token (`FG_TOKEN_HOURS`). Changing a password ends old sessions. |
| **Light / dark theme** | Moon/sun button at the bottom of the sidebar (remembers your choice). |
| **"Why was this flagged?" (SHAP)** | Bank portal → *Upload & scan* → **Why? (SHAP)** on a flagged row: each feature's push up or down, Shapley values computed by permutation sampling (`api/shapley.py`). |
| **Who gains from joining?** | Admin → *Banks* page, finished run → **Compute**: each bank's PR-AUC alone vs with the federation. Each bank sees its own line on its Home page. |
| **Alerts + email** | Bell icon: attacker flagged, model checksum mismatch, run failed. Email too if the `FG_SMTP_*` settings in `.env` are filled in. |
| **Drift warning** | Upload & scan: warns when a file looks unlike the bank's usual transactions (PSI per feature). |

Also: run names and badges now show the dataset. Tests: `tests/test_extras.py`. New database tables/columns are created automatically on the API's next start.

## Phase 8d: More datasets
Besides PaySim and the ULB credit-card set, FedGuard now trains on three more datasets. Pick one with `FG_DATASET` in `.env`, `--dataset` on the command line, or the **Dataset** box in the dashboard's *Start a training run*.

| `FG_DATASET` | Data | Rows | Natural bank split (`--partition natural`) |
|---|---|---|---|
| `paysim` | PaySim mobile money | 6.3M | – |
| `creditcard` | ULB European cards (PCA features) | 284k | – |
| `sparkov` | Sparkov US card payments | 1.85M | 5 regional banks: Northeast, Southeast, Midwest, Southwest, West (other bank counts: states shared out evenly) |
| `baf` | Bank Account Fraud (NeurIPS 2022), Base variant: fake account openings | 1M | each bank gets different months |
| `synthetic` | FedGuard's own generator (PaySim columns) | you choose | each bank has its own customers **and its own kinds of fraud** |

Every dataset also has the usual `iid` and `non_iid` splits.

```bash
source .venv/bin/activate
bash scripts/download_data.sh more                      # Sparkov + BAF from Kaggle (about 400 MB zipped)
python -m fedguard.data.prepare --dataset sparkov --all  # iid + non_iid + natural
python -m fedguard.data.prepare --dataset baf --all

python -m scripts.generate_synthetic                     # 1M rows, 5 banks (--banks 10 --rows 2000000 for more)
python -m fedguard.data.prepare --dataset synthetic --all --max-rows 0

python -m fedguard.server.server_app --dataset sparkov --scheme natural --rounds 20
FG_DATASET=sparkov FG_PARTITION=natural ./scripts/docker_fl.sh   # same in Docker
```

**Synthetic fraud patterns** (`scripts/generate_synthetic.py`): account takeover (full balance drained), mule fan-out (money to fresh accounts), card testing (tiny night payments, then over-limit ones), balance manipulation (balance unchanged after a cash-out), night bursts. Default banks: 1 large retail (takeover + card testing), 2 business (mules + takeover), 3 digital-only (takeover + night), 4 card issuer (card testing + manipulation), 5 small cooperative (manipulation + mules + night).
First result on the natural split (1M rows): a bank trained **alone** reaches PR-AUC 0.39 to 0.65, because it never sees the other banks' kinds of fraud; all data pooled reaches 0.95; FedAvg after 15 rounds reaches 0.61 to 0.67. Closing that gap (FedProx, more rounds and local epochs) is part of the Phase 10 experiments.

Bank-portal demo files: `python -m scripts.generate_synthetic --upload-for 4 --rows 5000` (add `--drift` for a file unlike that bank's usual customers).

Notes: features drop personal data (names, street, card number, account ids). Sparkov's card-history features (time since the card's last transaction, amount vs the card's usual amount) use only earlier transactions. Predict, the bank portal's upload/scan and model rollback stay on PaySim (they need PaySim's columns), so roll-back is only offered for PaySim runs. Tests: `tests/test_datasets.py` (uses small fake files, no download needed).

## Phase 9: Production on AWS (Terraform)
One `terraform apply` builds the whole system on AWS; `terraform destroy` removes all of it.

```
 internet ──HTTPS 443──> Caddy ──> API + dashboard ──> RDS PostgreSQL (private subnet)
                          (Let's Encrypt)   │
                                            └─ Flower server <──TLS── bank-1 … bank-5
 EC2 server (Docker)   S3: data, results, model checkpoints   ECR: image   Secrets Manager: passwords
 CloudWatch: container logs + alarms        Budget: email at 50/80/100% of $20
 GitHub Actions: tests ─> build image ─> push to ECR ─> deploy (no AWS keys stored in GitHub)
```

| File | What it does |
|---|---|
| `infra/terraform/*.tf` | VPC, firewall (only 80/443 open, no SSH), EC2 + Elastic IP, RDS, S3, ECR, Secrets Manager, CloudWatch, budget, GitHub OIDC role |
| `deploy/docker-compose.aws.yml` | AWS version of the stack: ECR image, RDS with SSL, Caddy HTTPS, Flower TLS, CloudWatch logs |
| `deploy/deploy.sh`, `deploy/train.sh` | run on the server: (re)deploy, one federated training run |
| `deploy/make_tls_certs.sh` | CA + server certificate for the bank ↔ server TLS link |
| `infra/scripts/push_data.sh` | copy your prepared datasets (and runs) to S3 |
| `infra/scripts/remote.sh` | run commands on the server from your laptop (deploy, train, logs, status) |
| `.github/workflows/deploy.yml` | tests on every push and PR; build + deploy on push to `main` |

**Cost:** about $2.50 a day while it runs (EC2 m7i-flex.large ~$2.15, RDS db.t4g.micro ~$0.45, IP, disk, secrets). Run `terraform destroy` when you are not using it; `terraform apply` brings it back in ~15 minutes.

### First deploy, step by step
You need: the AWS CLI with the `fedguard` profile (`aws sts get-caller-identity --profile fedguard` works) and Terraform ≥ 1.6.

```bash
# 0. Terraform (once)
wget -O- https://apt.releases.hashicorp.com/gpg | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp.gpg
echo "deb [signed-by=/usr/share/keyrings/hashicorp.gpg] https://apt.releases.hashicorp.com $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/hashicorp.list
sudo apt update && sudo apt install terraform

# 0b. GitHub workflow (once; a copy is kept in infra/github/)
mkdir -p .github/workflows && cp infra/github/deploy.yml .github/workflows/deploy.yml

# 1. Settings
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars      # put your email in alert_email
terraform init

# 2. Create everything (shows the plan first; type yes). Takes ~10-15 minutes (RDS is slow).
terraform apply

# 3. Confirm the "AWS Notification - Subscription Confirmation" email.

# 4. GitHub: repo > Settings > Secrets and variables > Actions > Variables > New repository variable,
#    one for each line of:
terraform output github_variables

# 5. Data to S3 (from the FedGuard folder)
cd ../..
WITH_RESULTS=1 bash infra/scripts/push_data.sh

# 6. GitHub > Actions > test-build-deploy > Run workflow (or just push to main).
#    ~10 minutes: tests, image build, deploy. Then:
cd infra/terraform && terraform output url
terraform output -raw admin_password; echo       # login: admin
terraform output -raw bank_password; echo        # login: bank1 ... bank5
```

### Everyday use
```bash
git push                                                    # tests + build + deploy automatically
bash infra/scripts/remote.sh train FG_NUM_ROUNDS=5          # federated run on AWS (5 banks, TLS)
bash infra/scripts/remote.sh train FG_NUM_ROUNDS=5 FG_ATTACK_TYPE=scaling FG_DEFENSE=fedguard
bash infra/scripts/remote.sh train-log                      # how it is going
bash infra/scripts/remote.sh status                         # containers, disk, memory
bash infra/scripts/remote.sh logs api                       # or caddy, server, bank-3 ...
cd infra/terraform && terraform destroy                     # stop ALL charges
```
Logs are also in the AWS console: CloudWatch > Log groups > `/fedguard/containers`.
Training on the server's CPU is slower than your laptop's GPU (a few minutes per round): use 5-10 rounds for demos, or set `instance_type = "t3.xlarge"` for a while.

**A bank outside AWS (optional demo):** put your laptop's public IP in `bank_cidrs` in `terraform.tfvars` and `terraform apply`. Then download the CA certificate with `aws s3 cp s3://$(terraform output -raw bucket)/public/ca.crt certs/ca.crt --profile fedguard` and run a bank against the cloud server:
`FG_BANK_ID=3 FG_SERVER_ADDRESS=<domain>:8080 FG_TLS_CA=certs/ca.crt python -m fedguard.client.run_bank` (the other 4 banks run on AWS with `train`).

**Security notes for the report:** no SSH port (Systems Manager instead); IMDSv2 only; disk, database and bucket encrypted; database in a private subnet, reachable only from the server; passwords generated by Terraform and kept in Secrets Manager; GitHub deploys through a short-lived OIDC role that only `main` of this repo can use; bank ↔ server traffic is TLS; the dashboard is HTTPS only.

## Configuration
All settings live in `fedguard/config.py` and can be changed in `.env` without touching code: number of banks, rounds, FedAvg/FedProx, IID/non-IID split, DP on/off and target ε, attack type, defence method, and database credentials.

## Project structure
```
fedguard/        core Python package (modules 1-5)
api/             FastAPI backend (module 6)
dashboard/       React frontend (module 6)
scripts/         setup check, dataset download
data/            raw / processed / partitions (not committed)
experiments/     experiment scripts and results
notebooks/       EDA notebooks
tests/           pytest tests
docs/            UML diagrams, report, screenshots
```

## Troubleshooting
- **`setup.sh` says wrong Python version:** install Python 3.11 with uv (see step 1) and rerun `bash setup.sh`.
- **`kaggle: 403 Forbidden` on IEEE-CIS:** open the competition page on Kaggle and click *Join / I Understand and Accept* under Rules.
- **`psycopg2` fails to install:** `sudo apt install libpq-dev` then rerun `bash setup.sh`.
- **Start over:** `rm -rf .venv && bash setup.sh`.
- **Docker: `port is already allocated`:** another program uses that port. Set a different `API_PORT` (or `POSTGRES_PORT`) in `.env`, or stop the old container with `docker compose down`.
- **Docker: `permission denied` on docker.sock:** `sudo usermod -aG docker $USER`, then log out and back in.
- **Docker: `Permission denied` writing `experiments/results`:** your user id is not 1000. Run `export FG_UID=$(id -u) FG_GID=$(id -g)` before `docker compose up`.
- **Docker: a bank says `bank_N.csv not found`:** run `python -m fedguard.data.prepare --both` first; containers read the same `data/` folder.
