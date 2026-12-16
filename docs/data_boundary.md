# What stays inside a bank and what leaves it

FedGuard's core promise is that **no bank's raw transactions ever leave that bank**. This table lists every
piece of data in the system, where it lives, and what (if anything) crosses the network. It is for the report's
privacy section and the viva.

## Stays inside the bank (never sent)

| Data | Where it lives | Notes |
|---|---|---|
| Raw transactions (amounts, balances, types, times, account ids) | `data/partitions/<dataset>/<split>/bank_<n>.csv`, mounted only into `bank-<n>` | The server container never mounts a bank file (checked by `tests/test_docker.py`). |
| Fraud labels (`is_fraud`) | same file | Used only for local training. |
| Files uploaded in the bank portal | `data/uploads/bank_<n>/` | Mounted read-only into that bank's container; scanned by the portal API for that bank only. |
| Local model state between rounds, optimiser state | bank process memory | Thrown away after each round. |
| Gradients of individual transactions | bank process memory | With DP on, they are clipped and noised before they influence the update. |

## Sent from the bank to the server

| Data | When | Size (PaySim model) | Protection |
|---|---|---|---|
| Model update (weights after local training) | once per round | about 13 KB | DP-SGD noise (Opacus) when on; **pairwise masks** under secure aggregation, so the server only sees the sum of all banks. |
| Number of training examples | once per round | a few bytes | Needed for weighted averaging (FedAvg). |
| Training metrics: local loss, ε spent, train time, update size in bytes | once per round | a few bytes | Aggregate numbers only. |
| Model checksum check result (`model_verified`) | once per round | 1 value | Proves the bank trained on the exact model the server published. |
| Secure-aggregation public key | once per round (SA on) | 256 bytes | Diffie-Hellman public value; the private key never leaves. |
| Heartbeat: online status, round, CPU %, RAM, GPU memory, host name | every 5 s | under 200 bytes | No transaction data. |
| Feature scaling statistics (count, sum, sum of squares per feature) | once, during data preparation | 1 count + 2 numbers per feature | Aggregates only, combined into the shared ("federated") scaler. |
| Dataset counts shown on the Banks page (rows, fraud count) | on request | a few bytes | Counts only. |

## Sent from the server to the banks

| Data | When | Protection |
|---|---|---|
| Global model weights | once per round | SHA-256 checksum sent with it; the bank recomputes and reports it. |
| Round settings (local epochs, learning rate, DP settings, checksum) | once per round | none needed (no private data). |
| Other banks' SA public keys | once per round (SA on) | public values only. |

## Shown in the dashboards

| Who | Sees | Never sees |
|---|---|---|
| Server admin | global model metrics, each bank's update size / trust / flags (not under SA), heartbeats, communication cost, bank counts | any bank's transactions or uploads (except in a demo where the admin also opens a bank portal) |
| Bank admin (`bank<n>`) | its own data quality, its own training, trust, privacy, logs, uploads and scan results; federation averages | other banks' data, metrics, uploads or alerts |

## Known limits (honest notes for the report)

* Model updates can still leak a little information about training data; DP-SGD bounds that leak (ε).
* Without secure aggregation the server sees each bank's individual update (needed for attack detection),
  so SA and the defences cannot be used at the same time.
* In the all-in-one simulation (`--engine local`, dashboard "Start a run") all banks run in one process for
  convenience; the Docker setup (Phase 7) is the one that enforces the separation.
