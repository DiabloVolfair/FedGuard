# FedGuard: Build Plan

**Privacy-Preserving Federated Fraud Detection Across Banks**

This is the step-by-step plan for building FedGuard from an empty folder to a finished, demo-ready major project. The documentation (report, UML diagrams, PPT) comes after the build, but each phase below notes what to capture for it as you go, so the report writes itself later.

---

## 1. What we are building (in one paragraph)

Several banks each hold their own transaction data and cannot share it. FedGuard lets them train **one shared fraud-detection model** without any raw data leaving a bank. Each bank (a Docker container) trains locally, sends only model updates to a central **aggregation server** (Flower, FedAvg/FedProx). Updates are protected with **differential privacy** (Opacus) and **secure aggregation** (pairwise masking), and the server **detects malicious banks** that send poisoned updates. A **React dashboard** shows training rounds, accuracy, privacy budget and flagged clients in real time.

---

## 2. Final folder structure

```
FedGuard/
├── README.md                  # how to install & run
├── PLAN.md                    # this file
├── docker-compose.yml         # server + N bank containers + db + api + dashboard
├── .env.example
├── requirements.txt
│
├── data/
│   ├── raw/                   # downloaded datasets (git-ignored)
│   ├── processed/             # cleaned, scaled data
│   └── partitions/            # bank_1.csv ... bank_N.csv
│
├── fedguard/                  # core Python package
│   ├── config.py              # all settings in one place (rounds, clients, epsilon...)
│   ├── data/                  # MODULE 1: preprocessing & partitioning
│   │   ├── loader.py          # load PaySim / Kaggle CC / IEEE-CIS
│   │   ├── preprocess.py      # cleaning, encoding, scaling
│   │   ├── balance.py         # SMOTE / class weights for imbalance
│   │   └── partition.py       # IID & non-IID split into banks
│   ├── models/
│   │   └── fraud_net.py       # PyTorch MLP (shared model architecture)
│   ├── client/                # MODULE 2: local training at banks
│   │   ├── bank_client.py     # Flower NumPyClient
│   │   ├── trainer.py         # train / evaluate loops
│   │   └── attacks.py         # simulated malicious behaviour (for testing)
│   ├── server/                # MODULE 3: aggregation server
│   │   ├── server_app.py      # Flower server entry point
│   │   ├── strategies.py      # FedAvg, FedProx, robust strategy
│   │   └── round_logger.py    # writes round metrics to PostgreSQL
│   ├── privacy/               # MODULE 4: privacy layer
│   │   ├── dp.py              # Opacus PrivacyEngine wrapper, epsilon tracking
│   │   └── secure_agg.py      # pairwise-mask secure aggregation
│   ├── defense/               # MODULE 5: malicious client detection
│   │   ├── detectors.py       # norm check, cosine similarity, Krum, trimmed mean
│   │   └── reputation.py      # trust score per bank across rounds
│   └── baselines/
│       └── centralized.py     # non-federated model for comparison
│
├── api/                       # MODULE 6 (backend): FastAPI
│   ├── main.py
│   ├── db.py                  # SQLAlchemy + PostgreSQL
│   ├── models.py              # tables: runs, rounds, clients, alerts
│   ├── schemas.py
│   └── routes/                # /runs, /rounds, /clients, /alerts, /predict, /ws
│
├── dashboard/                 # MODULE 6 (frontend): React + Tailwind + Chart.js
│   └── src/
│       ├── pages/             # Overview, Training, Clients, Privacy, Security, Predict
│       └── components/
│
├── experiments/               # scripts that produce results for the report
│   ├── run_experiment.py
│   └── results/               # CSVs + PNG plots
│
├── notebooks/                 # EDA notebook (data exploration, plots for report)
├── tests/                     # pytest unit tests per module
└── docs/                      # documentation phase
    ├── uml/                   # use case, class, sequence, activity, deployment
    ├── report/
    └── screenshots/
```

---

## 3. Phases and milestones

Each phase ends with something that **runs** and can be shown. Phases 1 to 5 are the ML core; Phase 6 adds the web layer; Phase 7 packages it; Phase 8 adds a portal for each bank; Phase 9 deploys to AWS; Phase 10 is experiments, which feed the report.

### Phase 0: Setup (half a day)
- Create the folder structure above, `requirements.txt`, Python virtual env, git repo.
- Download datasets: **PaySim** first (main dataset), Kaggle Credit Card second. IEEE-CIS is optional (large; use only if time allows, as a "generalisation" experiment).
- **Milestone:** `python -c "import torch, flwr, opacus"` works; datasets in `data/raw/`.

### Phase 1: Module 1, Data Preprocessing & Bank Partitioning (2 days)
- EDA notebook: fraud ratio, transaction types, amount distribution (save plots for report).
- Clean, one-hot encode transaction type, scale amounts, drop leakage columns (e.g. PaySim's `isFlaggedFraud`, account names).
- Handle class imbalance (fraud is ~0.1%): class-weighted loss as default, SMOTE as an option.
- Split into **N banks (default 5)**, two ways:
  - **IID:** random equal split.
  - **Non-IID:** Dirichlet split so banks differ in size and fraud rate (more realistic, and the interesting case).
- Hold out a global test set the server uses for evaluation.
- **Milestone:** `data/partitions/bank_1..5.csv` + a stats table (rows and fraud % per bank).

### Phase 2: Module 2, Local Model Training (2 days)
- Define `FraudNet` (small MLP: e.g. 64-32-1 with dropout).
- Build a **centralized baseline** first: train on all data in one place. This is the "upper bound" every federated result is compared to.
- Write the train/evaluate loop; metrics: **Precision, Recall, F1, ROC-AUC, PR-AUC** (accuracy alone is misleading with imbalanced data).
- Wrap it as a Flower `NumPyClient` (`get_parameters`, `fit`, `evaluate`).
- **Milestone:** baseline F1/AUC recorded; one bank client can train on its own partition.

### Phase 3: Module 3, Federated Aggregation Server (2 days)
- Flower server with **FedAvg**, then **FedProx** (proximal term helps on non-IID data).
- Run in **simulation mode** first (all banks in one process, fast to debug).
- Log every round (loss, F1, AUC, participating clients) to a CSV (PostgreSQL comes in Phase 6).
- **Milestone:** 5 banks × 20 rounds federated run; FL accuracy close to the centralized baseline. First comparison plot: FedAvg vs FedProx, IID vs non-IID.

### Phase 4: Module 4, Privacy Layer (3 days)
- **Differential Privacy:** attach Opacus `PrivacyEngine` to each client's optimizer (per-sample gradient clipping + noise). Track **epsilon (ε)** per round.
- **Secure Aggregation:** each pair of banks shares a random mask; bank *i* adds it, bank *j* subtracts it, so the server sees only masked updates, and the masks cancel out in the sum. Implemented in `secure_agg.py` (simplified version of the Bonawitz et al. protocol; clearly explained in report).
- Settings switchable from `config.py` (DP on/off, noise multiplier, target ε).
- **Milestone:** Privacy vs accuracy trade-off graph (F1 at ε = 1, 3, 5, 10, ∞). Demo showing server cannot read an individual bank's update.

### Phase 5: Module 5, Malicious Client Detection (3 days)
- Simulate attackers in `attacks.py`: **label flipping**, **random/noise updates**, **scaled (boosted) updates**. Configure e.g. 1 of 5 banks as malicious.
- Detection at server before aggregation:
  - Update-norm outlier check (z-score).
  - Cosine similarity to the median update.
  - Robust aggregation options: **Krum**, **Trimmed Mean**, **Median**.
- **Reputation score** per bank that drops when flagged; low-trust banks are excluded from aggregation.
- **Milestone:** graph showing accuracy *without* defence (drops under attack) vs *with* defence (stays near baseline); detection precision/recall for attackers.

### Phase 6: Module 6, Monitoring & Analytics Dashboard (4 days)
- **PostgreSQL schema:** `runs`, `rounds`, `client_metrics`, `alerts`, `predictions`.
- **FastAPI:** REST endpoints for runs, rounds, clients, alerts; `/predict` to score a single transaction with the global model; WebSocket `/ws` for live round updates; endpoint to start a training run with chosen settings.
- **React + Tailwind + Chart.js pages:**
  1. Overview: current run, round, global F1/AUC, number of banks.
  2. Training: loss/F1/AUC per round (line charts).
  3. Banks: per-bank data size, fraud rate, local metrics, trust score.
  4. Privacy: ε spent over rounds, DP settings.
  5. Security: flagged clients, alert log.
  6. Predict: enter a transaction, get fraud probability.
- **Milestone:** start a run from the dashboard and watch the charts update live.

### Phase 7: Dockerization & Integration (2 days)
- Dockerfiles for server, bank client, API, dashboard.
- `docker-compose.yml`: 1 server + 5 bank containers (each mounts only its own partition, proving data isolation) + PostgreSQL + API + dashboard.
- One command to run everything: `docker compose up`.
- **Milestone:** full system runs end-to-end in containers.

### Phase 8: Bank Portal, a dashboard for each bank (4 days)
Today's dashboard is the **central server's** view. Phase 8 adds a portal for each bank, so a bank can see only its own side of the federation.
- **Login and roles:** `server_admin` sees everything; `bank_admin` sees only their own bank (JWT login, passwords hashed, every API query filtered by bank id).
- **Bank pages:**
  1. My data: rows, fraud rate, missing values, feature drift against the federation average (data-quality checks that catch bugs in the bank's own pipeline).
  2. My training: local loss/F1 per round, compared with the global model.
  3. My security: own trust score, whether its updates were flagged and why, so an honest bank can find a bug (e.g. a mis-scaled column looks like an attack).
  4. My privacy: choose own DP setting (ε target), see budget spent.
  5. My logs: training logs and alerts for this bank only.
- **Upload and scan a dataset:** the bank uploads a CSV; it is validated (schema, types, missing values) and scaled with the federated scaler; the **global model scores every transaction** and returns:
  - flagged transactions with fraud probability and the top reasons (feature contributions),
  - a summary (fraud by transaction type, amount range, time) and **prevention tips** (e.g. "most fraud is TRANSFER then CASH_OUT emptying the account: add a hold on full-balance transfers").
- **Train with it:** optionally fine-tune locally on the uploaded data and join the next federated round, so the bank both benefits from and contributes to the shared model.
- **Privacy rule:** uploaded raw data stays inside that bank's container/volume; only scores shown to the bank and model updates leave it.
- **Milestone:** log in as bank_3, upload a CSV, see its flagged frauds and tips, start local + federated training, and confirm bank_3 cannot see any other bank's data.

### Phase 8b: Operations & reporting (2 days)
Ideas borrowed from a reference federated-learning project (reviewed 2026-12-03), adapted to FedGuard:
- **Model version history:** every round's global model saved as a version with a **SHA-256 checksum**; the admin can see the history and **roll back** to an earlier version (e.g. after a poisoned round). Banks can check the checksum of the model they received.
- **Communication cost tracking:** per bank per round, the size of the update sent (bytes) and how long training + upload took; shown on the dashboard (total MB moved, per-bank cost), useful for the report's scalability discussion.
- **Bank health and heartbeat:** each bank container reports online/offline, CPU, RAM and GPU use every few seconds; the admin's Banks page shows a live status board.
- **Run reports:** download any run as **CSV** (rounds, banks, alerts) and as a **PDF** report (settings, charts, defence summary) for the report appendix.
- **Data boundary table (docs):** a clear table of what stays inside each bank (raw transactions, uploads, labels) and what is sent (model weights, metrics, aggregate scaler statistics, heartbeat), for the report and viva.
- **Milestone:** roll back to an earlier model from the dashboard; download a PDF report of a run; see all 5 banks online with their CPU/RAM during a Docker run.

### Phase 8c: Extras (done 2026-12-16)
- fp16 compressed model updates (about half the bytes per round).
- Live training console in each bank's portal.
- Pause / resume / stop a run from the dashboard.
- Login sessions that expire, renewed by a refresh token.
- Light / dark theme.
- SHAP "why was this flagged" for each flagged transaction in a bank's upload.
- Per-bank fairness view: each bank's result alone vs with the federation.
- Alerts on the dashboard (attacker flagged, checksum mismatch, run failed) plus optional email.
- Drift warning when a bank uploads a file unlike its usual transactions.

### Phase 8d: More datasets (done 2026-12-03, run on the laptop 2026-12-16)
- Sparkov (banks split by US region), BAF Base variant (banks split by month), FedGuard's own synthetic generator (each bank has its own kinds of fraud).
- First results (10 rounds, natural split): Sparkov F1 0.60 / PR-AUC 0.64; BAF F1 0.18 / PR-AUC 0.16.

### Phase 9: Production deployment on AWS (3 days) (code done 2026-12-16)
- **Hosting:** one EC2 instance running the Docker Compose stack (simple and cheap for a demo); ECS Fargate described in the report as the scale-up path.
- **Infrastructure as code:** the AWS setup (VPC, security groups, EC2, RDS, S3, IAM, CloudWatch alarm, billing alert) written in **Terraform**, so `terraform apply` creates it and `terraform destroy` removes it (no forgotten paid resources).
- **Database and storage:** Amazon RDS PostgreSQL; S3 for model checkpoints and experiment results (uploaded bank data stays in the bank's own storage).
- **Security:** HTTPS via Nginx + Let's Encrypt (or an ALB with ACM), TLS between banks and the Flower server, secrets in AWS Secrets Manager, security groups that expose only 443.
- **CI/CD:** GitHub Actions runs `pytest`, builds the images, pushes to ECR and deploys on every push to `main`.
- **Monitoring:** CloudWatch logs and alarms; an AWS billing alert so the free tier is not exceeded.
- **Milestone:** the dashboard and bank portal live on a public HTTPS URL; a push to GitHub redeploys automatically.

### Phase 10: Experiments, Testing & Results (2 days)
- `pytest` unit tests for each module (partitioning, secure-agg masks cancel, detectors flag a known attacker, API endpoints, bank-portal access rules, upload validation).
- Final experiment set (all results saved to `experiments/results/`):
  1. Centralized vs FedAvg vs FedProx.
  2. IID vs non-IID.
  3. Privacy budget ε vs F1.
  4. Attack with and without defence.
  5. Scaling: 3, 5, 10 banks.
  6. (Optional) repeat on Kaggle Credit Card dataset.
- **Milestone:** results tables + plots ready to paste into the report.

**Total build time: roughly 5-6 weeks** of steady work (Phases 8, 8b and 9 added on 2026-12-03).

---

## 4. Order of work and why

```
Phase 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 8b → 8d → 8c → 9 → 10 → Documentation
 setup   data  local  FL   privacy defence dashboard docker bank-portal ops aws results
```

- The **ML core (Phases 1 to 5) comes first** because it is the actual research contribution; the dashboard only displays it.
- Every feature is built in **Flower simulation mode first**, then moved into Docker in Phase 7. Debugging 6 containers at once is slow.
- Each phase leaves a **working, demo-able checkpoint**, so if time runs short, an earlier phase is still a complete project.
- Minimum viable submission = Phases 0 to 5 + a basic dashboard. If time runs short, trim in this order: IEEE-CIS, AWS (Phase 9), then the bank portal upload feature.

---

## 5. Documentation phase (after the build)

Since the approach is **OOAD/UML**, we'll prepare:

| Diagram | Shows |
|---|---|
| Use case | Actors: Server Admin, Bank Admin (bank portal: upload data, scan for fraud, train, view own logs), Analyst, Malicious Client; use cases per module |
| Class | Classes from the code: `BankClient`, `FraudNet`, `FedGuardStrategy`, `PrivacyEngine`, `SecureAggregator`, `AnomalyDetector`, `ReputationManager`, API models |
| Sequence | One federated round: server → clients → local DP training → masked update → detection → aggregation → dashboard |
| Activity | Detection and aggregation flow per round |
| Deployment | Docker containers, network, PostgreSQL, dashboard; AWS (EC2, RDS, S3, CloudWatch) |
| ER diagram | PostgreSQL tables (incl. users, banks, uploads, scan results, model versions, heartbeats) |

Then: project report (abstract, intro, literature survey, SRS, design, implementation, testing, results, conclusion, references), PPT, and README / user manual.

**Capture while building:** screenshots of each milestone, the result plots from each phase, and short notes on design decisions. These go into `docs/`.

---

## 6. Tech stack (as on the submitted form)

Python 3.11 · PyTorch · Flower · Opacus · Scikit-learn · Pandas · FastAPI · PostgreSQL · React + Tailwind + Chart.js · Docker · AWS (EC2, RDS, S3, ECR, CloudWatch) · GitHub Actions
Datasets: PaySim (primary), Kaggle Credit Card Fraud, IEEE-CIS (optional)

---

## 7. Next step

Once this plan is approved, start **Phase 0 (setup) and Phase 1 (data)**: create the structure, install dependencies, and build the preprocessing and bank-partitioning code on PaySim.
