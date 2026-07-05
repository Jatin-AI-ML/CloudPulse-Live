# CloudPulse Live

CloudPulse Live is an AI-powered anomaly detection dashboard for cloud resource monitoring.  
It analyzes CPU, memory, disk I/O, and network I/O metrics using:

- Supervised Random Forest classifier (primary, F1 >= 0.9 on held-out test)
- Isolation Forest (fast unsupervised baseline)
- LSTM autoencoder (sequence-aware anomaly scoring)

The app is built with Python, Pandas, NumPy, scikit-learn, TensorFlow/Keras, and Streamlit.

## Dataset

The project uses:

- `cloud_dataset.csv` (minute-level multi-user cloud telemetry)

Columns:

- `Timestamp`
- `CPU_Usage`, `Memory_Usage`, `Disk_IO`, `Network_IO`
- `Workload_Type`
- `User_ID`
- `Anomaly_Label` (ground truth for evaluation)

## Project Structure

- `streamlit_app.py` - Streamlit entry point
- `pages/` - multipage dashboard (Overview, Time Series, Models, Evaluation, Spike Lab, Alerts)
- `src/cloudpulse/` - data pipeline, models, evaluation, simulation, alerts
- `scripts/train_models.py` - trains and persists Isolation Forest + LSTM artifacts
- `scripts/agent_simulator.py` - simulated monitoring agent stream writer
- `artifacts/` - saved model/scaler/evaluation outputs

## Setup

1) Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies:

```bash
pip install -r requirements.txt
```

## Train Models

From the project root:

```bash
python3 scripts/train_models.py --epochs 25 --window-size 30
```

Artifacts written to `artifacts/`:

- `scaler.joblib`
- `classifier.joblib` (best accuracy)
- `iforest.joblib`
- `lstm_autoencoder.keras`
- `lstm_metadata.json`
- `evaluation.json`

## Run Streamlit Dashboard

Use a non-5000 port:

```bash
streamlit run streamlit_app.py --server.port 3001
```

## Simulated Monitoring Agent

Emit metrics as JSONL for local monitoring integration:

```bash
python3 scripts/agent_simulator.py --max-rows 200 --tick-seconds 0.05
```

Output file:

- `artifacts/agent_stream.jsonl`

## AI Workflow and Monitoring Integration

1. Load and validate telemetry data.
2. Engineer numerical + contextual workload/time features.
3. Split by user and time for robust evaluation.
4. Train Isolation Forest and LSTM autoencoder.
5. Score data, threshold anomaly probabilities/reconstruction error.
6. Trigger alert events from model and static threshold rules.
7. Visualize KPIs, anomalies, confusion matrices, and spike tests in Streamlit.

More details are in `docs/workflow.md`.

## Cloud Deployment

### Option A: Streamlit Community Cloud

- Push repository to GitHub
- Set app entrypoint to `streamlit_app.py`
- Keep `requirements.txt` at repository root

### Option B: VM or container

- Build/install Python dependencies
- Run `streamlit run streamlit_app.py --server.port 3001`
- Reverse proxy with Nginx/Caddy if public exposure is needed

## Mapping to Real Cloud Monitoring

Current repository includes a local agent simulator. In production:

- `scripts/agent_simulator.py` -> CloudWatch Agent / Prometheus Node Exporter / OpenTelemetry Collector
- `alerts.py` output -> webhook / incident tooling (PagerDuty, Opsgenie, Slack)
- model scoring service -> periodic batch or streaming consumer
