# 💡 Rationale for Heatwave Detection Workflow

## Overall Workflow Description

The workflow for heatwave detection follows a multi-stage pipeline designed to collect, process, and analyze ERA5 meteorological data for identifying extreme weather events. 

It leverages Kubeflow Pipelines for orchestration, progressing from unsupervised anomaly detection to supervised classification for improved accuracy and inference efficiency.

### 📝 Phase 1: Data Collection and Preprocessing
- **Data Fetching**: ERA5 data is downloaded from a public URL as a CSV file containing raw variables (temperature, dewpoint, wind components) across spatial locations and time.
- **Preprocessing**: The data is aggregated to daily maximum values per location (latitude/longitude), computing derived features like temperature in Celsius, relative humidity, and wind speed. This results in a dataset with columns: `latitude`, `longitude`, `valid_time`, `max_temp`, `max_humidity`, `max_wind_speed`.
- **Storage**: Processed data is pushed to LUMI-O object storage for access by training components.

### ⚙️ Phase 2: Unsupervised Anomaly Detection (Autoencoder)
- **Model Training**: An autoencoder neural network is trained on the scaled features to learn normal patterns in the data.
- **Anomaly Scoring**: Reconstruction errors (MSE) are computed for each sample. Samples above the 95th percentile are labeled as anomalies ("extreme_weather").
- **Labelled Dataset Generation**: The original dataset is augmented with `anomaly_score` and `extreme_weather` columns, then saved back to object storage.

### 🦾 Phase 3: Supervised Classification (XGBoost)
- **Model Training**: Using the pseudo-labels from Phase 2, an XGBoost classifier is trained to predict "extreme_weather" based on the same features.
- **Evaluation**: Performance is assessed with metrics like precision, recall, and F1-score, focusing on anomaly detection accuracy.
- **Model Logging**: Both models are logged to MLflow for tracking and versioning.

### 🔎 Phase 4: Inference with KServe
- **Model Serving**: The trained XGBoost model is deployed via KServe for real-time predictions on new ERA5 data.
- **Integration**: Incoming data is preprocessed similarly, and the model outputs anomaly probabilities or binary classifications.
- **Scope**: here KServe is only an example. It runs on CPUs, so it suits small models like this one (see the main README).

## Reason for Two-Phase Approach

The two-phase approach (unsupervised followed by supervised) is chosen for several key reasons:

- **Data Availability**: True labeled data for heatwaves is often scarce or subjective, making supervised learning from scratch challenging. The unsupervised phase bootstraps labels from data-driven anomaly detection.
- **Iterative Improvement**: Starting with autoencoder-based detection allows exploration of data patterns without assumptions. The supervised phase refines these into a more accurate, interpretable model.
- **Robustness**: Unsupervised methods are less prone to human bias in labeling. Combining phases mitigates weaknesses—autoencoders may miss subtle patterns, while supervised models can overfit to noisy labels.
- **Practicality**: This semi-supervised pipeline is efficient for real-world scenarios where initial labels are generated algorithmically, then improved through supervised tuning.
- **Evaluation**: It enables comparison between phases, ensuring the supervised model outperforms the baseline before deployment.

## Reason for XGBoost

XGBoost is selected as the supervised method due to its superior performance on tabular, imbalanced datasets like this one:

- **Handling Imbalance**: Heatwave events are rare (e.g., 5% of samples), and XGBoost's built-in weighting (via `scale_pos_weight`) effectively addresses class imbalance without complex resampling.
- **Non-Linearity and Interactions**: Weather features (temperature, humidity, wind) have complex relationships; XGBoost's tree-based boosting captures these better than linear models.
- **Efficiency and Scalability**: It trains quickly on medium-sized datasets (e.g., location-day samples) and provides fast inference, crucial for KServe deployment.
- **Interpretability**: Feature importance scores help explain predictions (e.g., temperature's role in heatwaves), aiding stakeholders.
- **Robustness**: Less sensitive to outliers and missing data compared to neural networks, with strong generalization via regularization.
- **Ecosystem Fit**: Integrates seamlessly with MLflow for logging and KServe for serving, aligning with the MLOps workflow.