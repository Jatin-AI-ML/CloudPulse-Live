# CloudPulse Live AI Workflow

```mermaid
flowchart LR
  rawData[cloud_dataset.csv] --> dataLoad[DataLoadValidation]
  dataLoad --> featureBuild[FeatureEngineering]
  featureBuild --> splitStage[UserAndTimeSplit]
  splitStage --> scaleStage[RobustScalerFit]
  scaleStage --> ifTrain[IsolationForestTraining]
  scaleStage --> seqBuild[SequenceWindowBuilder]
  seqBuild --> lstmTrain[LSTMAutoencoderTraining]
  ifTrain --> scoreStage[AnomalyScoring]
  lstmTrain --> scoreStage
  scoreStage --> evalStage[PrecisionRecallF1FPR]
  scoreStage --> alertStage[AlertTriggerRules]
  evalStage --> dashboardStage[StreamlitDashboard]
  alertStage --> dashboardStage
```

## Pipeline Notes

- The scaler is fit on normal training samples (`Anomaly_Label = 0`) to reduce leakage.
- Isolation Forest anomaly score is `-decision_function`.
- LSTM anomaly score is sequence reconstruction MSE.
- Alerting combines dynamic model thresholds and static CPU threshold rules.
