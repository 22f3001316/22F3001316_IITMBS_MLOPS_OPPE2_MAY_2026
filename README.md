# 22F3001316_IITMBS_MLOPS_OPPE2_MAY_2026


# 22F3001316 IITM BS MLOps OPPE-2 May 2026

Production-ready, explainable, observable, scalable, and maintainable heart disease prediction deployment on Google Cloud Platform (GCP).

## 1. Project Overview

This project converts the provided heart disease prediction notebook into a production-style ML API deployed on Google Kubernetes Engine (GKE).

The solution includes:

- Model training
- SHAP explainability
- Fairlearn fairness analysis
- FastAPI prediction API
- Docker containerization
- Google Artifact Registry
- Google Kubernetes Engine (GKE)
- Kubernetes Horizontal Pod Autoscaling
- Per-sample prediction logging
- GCP Cloud Logging
- High-concurrency stress testing using wrk
- Input drift detection
- GitHub Actions CI/CD
- GitHub OIDC and Google Cloud Workload Identity Federation

## 2. Architecture

```text
Training Dataset
      |
      v
Model Training
      |
      +--> SHAP Explainability
      |
      +--> Fairlearn Fairness Analysis
      |
      v
Serialized Model
      |
      v
FastAPI Application
      |
      v
Docker Image
      |
      v
Artifact Registry
      |
      v
GKE Autopilot
      |
      +--> LoadBalancer
      |
      +--> HPA (1-3 pods)
      |
      +--> Cloud Logging
      |
      v
Prediction API
````

### CI/CD Architecture

```text
Git Push to main
       |
       v
GitHub Actions
       |
       v
GitHub OIDC
       |
       v
Google Cloud Workload Identity Federation
       |
       v
GitHub Deploy Service Account
       |
       +-------------------+
       |                   |
       v                   v
 Docker Build        GKE Authentication
       |                   |
       v                   v
Artifact Registry     Kubernetes Deploy
                           |
                           v
                      Rollout Verify
```

## 3. GCP Resources

| Resource             | Value                   |
| -------------------- | ----------------------- |
| GCP Project ID       | `f3001316-mlops-oppe2`  |
| Region               | `asia-south1`           |
| Artifact Registry    | `mlops-oppe2`           |
| GKE Cluster          | `mlops-oppe2`           |
| Kubernetes Namespace | `mlops-oppe2`           |
| Deployment           | `heart-disease-api`     |
| Service              | `heart-disease-service` |
| HPA                  | `heart-disease-api-hpa` |
| HPA Minimum Pods     | `1`                     |
| HPA Maximum Pods     | `3`                     |

## 4. Dataset and Model

The production model uses the following 13 features:

```text
age
gender
cp
trestbps
chol
fbs
restecg
thalach
exang
oldpeak
slope
ca
thal
```

The original `sno` column is treated as an identifier and excluded from the production model features.

The target column is:

```text
target
```

## 5. Model Training

The training pipeline is implemented in:

```text
src/train.py
```

The pipeline:

1. Loads the official dataset.
2. Encodes the gender feature.
3. Removes missing values.
4. Removes the identifier `sno` from model features.
5. Splits the data into training and test sets.
6. Performs hyperparameter search using `RandomizedSearchCV`.
7. Trains a Logistic Regression model.
8. Saves the trained model to `artifacts/model.pkl`.

### Test Performance

Final model accuracy:

```text
81.36%
```

Confusion matrix:

```text
[[28, 4],
 [ 7,20]]
```

## 6. Model Explainability - SHAP

SHAP was used to understand feature contributions to model predictions.

Implementation:

```text
src/explain.py
```

Artifacts:

```text
artifacts/shap_feature_importance.csv
artifacts/shap_summary.png
```

### Feature Impact

| Feature  | Mean Absolute SHAP |
| -------- | -----------------: |
| cp       |             0.7461 |
| oldpeak  |             0.5842 |
| ca       |             0.5744 |
| gender   |             0.5571 |
| thalach  |             0.4341 |
| exang    |             0.4124 |
| thal     |             0.3247 |
| slope    |             0.2818 |
| chol     |             0.2066 |
| restecg  |             0.1587 |
| trestbps |             0.1429 |
| fbs      |             0.0640 |
| age      |             0.0127 |

### Plain-English Interpretation

The feature with the least impact on the model's predictions was:

`age`

followed by:

`fbs`

In the evaluated dataset, age contributed the least to the model's predictions compared with the other features.

This describes the model's learned behavior and does not mean that age is medically unimportant.

## 7. Fairness Testing - Fairlearn

Fairness analysis was implemented using Fairlearn.

Implementation:

```text
src/fairness.py
```

The sensitive attribute required by the OPPE-2 Deliverable is:

```text
age
```

Age was divided into:

```text
<40
40-59
60+
```

The following metrics were evaluated:

* Accuracy
* Selection rate
* True positive rate
* False positive rate
* Demographic parity difference
* Equalized odds difference

Artifact:

```text
artifacts/fairness_report.json
```

### Observed Results

| Age Group | Accuracy | Selection Rate |   TPR |   FPR |
| --------- | -------: | -------------: | ----: | ----: |
| `<40`     |    1.000 |          0.000 | 0.000 | 0.000 |
| `40-59`   |    0.825 |          0.375 | 0.700 | 0.050 |
| `60+`     |    0.750 |          0.563 | 0.857 | 0.333 |

Overall:

```text
Accuracy: 0.8136
Selection Rate: 0.4068
TPR: 0.7407
FPR: 0.1250
```

The analysis shows measurable differences between age groups. These disparities are reported transparently rather than claiming that the model is perfectly fair.

The `<40` group has a small sample representation, so its metrics should not be over-interpreted.

## 8. FastAPI Prediction Service

The API implementation is:

```text
app/main.py
```

The model is loaded once when the application starts.

### Health Endpoint

```http
GET /live_check
```

Example response:

```json
{
  "status": "alive"
}
```

### Readiness Endpoint

```http
GET /ready_check
```

Example response:

```json
{
  "status": "ready",
  "model_loaded": true
}
```

### Prediction Endpoint

```http
POST /predict
```

Example request:

```json
{
  "age": 55,
  "gender": 1,
  "cp": 2,
  "trestbps": 130,
  "chol": 250,
  "fbs": 0,
  "restecg": 1,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 1.0,
  "slope": 2,
  "ca": 0,
  "thal": 2
}
```

Example response:

```json
{
  "prediction": 0,
  "probability": 0.11412341906278194
}
```

## 9. Structured Prediction Logging

Each `/predict` request is logged individually.

The structured log contains:

* Timestamp
* Endpoint
* All input features
* Predicted output
* Prediction probability

This provides request-level observability.

## 10. Dockerization

The application is containerized using:

```text
Dockerfile
```

Build command:

```bash
docker build -t heart-disease-api:v1 .
```

The Docker container runs Uvicorn on port `8080`.

The image contains:

* FastAPI application
* Python dependencies
* Serialized model

## 11. Artifact Registry

The production Docker image is stored in Google Artifact Registry.

Repository:

```text
mlops-oppe2
```

Region:

```text
asia-south1
```

Image:

```text
asia-south1-docker.pkg.dev/f3001316-mlops-oppe2/mlops-oppe2/heart-disease-api
```

## 12. GKE Deployment

Kubernetes manifests are located in:

```text
k8s/
```

Files:

```text
k8s/deployment.yaml
k8s/service.yaml
k8s/hpa.yaml
```

The application is deployed to:

```text
Namespace: mlops-oppe2
Deployment: heart-disease-api
```

The deployment uses:

* GKE Autopilot
* LoadBalancer Service
* Liveness probe
* Readiness probe
* Resource requests and limits
* Horizontal Pod Autoscaling

## 13. Kubernetes Autoscaling

The Horizontal Pod Autoscaler is configured as:

```text
Minimum replicas: 1
Maximum replicas: 3
CPU target: 60%
```

During stress testing:

```text
CPU: 118%
Target: 60%
Replicas: 3
```

The deployment automatically scaled from:

```text
1 pod -> 3 pods
```

All three pods reached:

```text
READY: 1/1
RESTARTS: 0
```

This demonstrates horizontal scaling under load.

## 14. 100-Row Prediction Dataset

A 100-row random prediction dataset was generated using:

```text
src/generate_100.py
```

Output:

```text
artifacts/random_100.csv
```

Each row was sent individually to the deployed `/predict` API using:

```text
src/batch_predict.py
```

Prediction results were saved to:

```text
artifacts/predictions.csv
```

All:

```text
100 / 100
```

prediction requests completed successfully.

## 15. GCP Cloud Logging

Prediction logs were verified using GCP Cloud Logging.

Example command:

```bash
gcloud logging read \
'resource.type="k8s_container" AND resource.labels.namespace_name="mlops-oppe2" AND labels.k8s-pod/app="heart-disease-api" AND textPayload:"predicted_output"' \
--limit=10
```

The logs contain individual prediction records with:

* timestamp
* input features
* predicted output
* probability

This demonstrates per-request observability in GCP.

## 16. Stress Testing with wrk

The API was stress tested using `wrk`.

The required concurrency was greater than 2,000 connections.

Test configuration:

```text
Concurrent connections: 2,001
Threads: 4
Duration: 30 seconds
Timeout: 10 seconds
```

### 16.1 Health Endpoint Stress Test

Endpoint:

```text
GET /live_check
```

Results:

| Metric                 |       Result |
| ---------------------- | -----------: |
| Concurrent connections |        2,001 |
| Duration               |      30.02 s |
| Requests               |       11,666 |
| Throughput             | 388.61 req/s |
| Average latency        |       959 ms |
| p50                    |    616.45 ms |
| p75                    |       1.02 s |
| p90                    |       2.18 s |
| p99                    |       7.77 s |
| Maximum latency        |       9.98 s |
| Read errors            |        3,234 |
| Write errors           |      233,307 |
| Timeouts               |          220 |

### 16.2 Prediction Endpoint Stress Test

Endpoint:

```text
POST /predict
```

Results:

| Metric                 |       Result |
| ---------------------- | -----------: |
| Concurrent connections |        2,001 |
| Duration               |      30.09 s |
| Requests               |        3,537 |
| Throughput             | 117.54 req/s |
| Average latency        |       4.92 s |
| p50                    |       4.79 s |
| p75                    |       5.79 s |
| p90                    |       6.74 s |
| p99                    |       8.99 s |
| Maximum latency        |       9.98 s |
| Read errors            |        1,282 |
| Write errors           |      107,961 |
| Timeouts               |          237 |

### Stress-Test Analysis

The `/predict` endpoint is computationally more expensive than the health endpoint.

At 2,001 concurrent connections:

* Throughput was 117.54 requests/sec.
* Median latency was 4.79 seconds.
* p90 latency was 6.74 seconds.
* p99 latency was 8.99 seconds.
* 237 requests timed out.

The observed errors and timeouts indicate saturation under extreme concurrency.

These results are reported transparently rather than hiding failed requests.

The Kubernetes HPA responded to increased CPU utilization by scaling the application from 1 to 3 replicas.

Stress-test artifacts:

```text
artifacts/wrk_health_2001.txt
artifacts/wrk_predict_2001.txt
artifacts/stress_test_report.md
scripts/predict.lua
```

## 17. Input Drift Detection

Input drift was evaluated by comparing the training-data distribution with the 100-row prediction dataset.

Training data:

```text
303 original rows
293 rows after cleaning
```

Prediction dataset:

```text
100 rows
```

The following 13 production features were compared:

```text
age
gender
cp
trestbps
chol
fbs
restecg
thalach
exang
oldpeak
slope
ca
thal
```

### Detection Methods

#### Numerical Features

The Kolmogorov-Smirnov (KS) test was used.

Threshold:

```text
p-value < 0.05
```

indicates drift.

#### Categorical/Integer Features

Total variation distance was used.

Threshold:

```text
TV distance > 0.20
```

indicates drift.

### Result

```text
Drifted features: 0 / 13
```

Therefore, no input drift was detected under the selected thresholds.

Artifacts:

```text
src/drift.py
artifacts/drift_report.json
artifacts/drift_report.md
```

## 18. GitHub Actions CI/CD

CI/CD is implemented in:

```text
.github/workflows/deploy.yaml
```

The workflow is triggered by:

```text
push to main
```

It can also be triggered manually using:

```text
workflow_dispatch
```

### Pipeline Steps

```text
1. Checkout repository
2. Authenticate to Google Cloud
3. Configure Docker authentication
4. Build Docker image
5. Push image to Artifact Registry
6. Get GKE credentials
7. Apply Kubernetes manifests
8. Update deployment image
9. Wait for rollout
10. Verify deployment
```

## 19. Secure GitHub Authentication

GitHub Actions uses:

```text
GitHub OIDC
+
Google Cloud Workload Identity Federation
```

The pipeline does not store a long-lived Google Cloud service-account JSON key in GitHub.

The configured identity provider is restricted to:

```text
22f3001316/22F3001316_MLOPS_OPPE2_MAY_2026
```

The deployment service account has permissions for:

* Artifact Registry
* GKE deployment

## 20. CI/CD Verification

The GitHub Actions workflow was successfully executed after commit:

```text
4143eb8
```

Workflow:

```text
Build and Deploy to GKE
```

Result:

```text
Success
```

Duration:

```text
2 minutes 25 seconds
```

This confirms that the automated build and deployment pipeline is operational.

## 21. GCP Project Access for MLOps Course Team

The MLOps Course Team should be given access to the GCP project.

Execute the following script in the GCP Console CLI:

```bash
PROJECT_ID=f3001316-mlops-oppe2

for ROLE in roles/viewer roles/container.viewer; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="user:da5014_1@study.iitm.ac.in" \
    --role="$ROLE"
done
```

Verify the access using:

```bash
gcloud projects get-iam-policy f3001316-mlops-oppe2 \
  --flatten="bindings[].members" \
  --filter="bindings.members:user:da5014_1@study.iitm.ac.in" \
  --format="table(bindings.role)"
```

Expected roles:

```text
roles/viewer
roles/container.viewer
```

## 22. Repository Structure

```text
22F3001316_IITMBS_MLOPS_OPPE2_MAY_2026/
|
+-- .github/
|   +-- workflows/
|       +-- deploy.yaml
|
+-- app/
|   +-- main.py
|
+-- artifacts/
|   +-- model.pkl
|   +-- shap_feature_importance.csv
|   +-- shap_summary.png
|   +-- fairness_report.json
|   +-- random_100.csv
|   +-- predictions.csv
|   +-- wrk_health_2001.txt
|   +-- wrk_predict_2001.txt
|   +-- stress_test_report.md
|   +-- drift_report.json
|   +-- drift_report.md
|
+-- data/
|   +-- data.csv
|
+-- k8s/
|   +-- deployment.yaml
|   +-- service.yaml
|   +-- hpa.yaml
|
+-- scripts/
|   +-- predict.lua
|
+-- src/
|   +-- train.py
|   +-- explain.py
|   +-- fairness.py
|   +-- generate_100.py
|   +-- batch_predict.py
|   +-- drift.py
|
+-- .dockerignore
+-- .gitignore
+-- Dockerfile
+-- README.md
+-- requirements.txt
```

## 23. OPPE-2 Deliverables Checklist

### Deliverable 1 - Private Git Repository

* [x] Private GitHub repository
* [x] Correct repository name
* [x] IITMBSMLOps collaborator added
* [x] Collaborator verified in repository access list

### Deliverable 2 - Model Explainability

* [x] SHAP implemented
* [x] SHAP feature importance generated
* [x] Least-impact features identified
* [x] Plain-English interpretation provided

### Deliverable 3 - Fairness Testing

* [x] Fairlearn implemented
* [x] `age` used as sensitive attribute
* [x] Multiple age groups evaluated
* [x] Accuracy, selection rate, TPR and FPR reported
* [x] Fairness disparities reported

### Deliverable 4 - Dockerized GKE Deployment

* [x] FastAPI API
* [x] Dockerized application
* [x] Artifact Registry
* [x] GKE deployment
* [x] Kubernetes LoadBalancer
* [x] Kubernetes health checks
* [x] HPA configured
* [x] Maximum 3 pods
* [x] GitHub Actions CI/CD
* [x] Secure OIDC/WIF authentication

### Deliverable 5 - Prediction Logging and Observability

* [x] 100-row random dataset
* [x] Individual API predictions
* [x] 100 successful predictions
* [x] Input features logged
* [x] Predicted output logged
* [x] Timestamp logged
* [x] GCP Cloud Logging verified

### Deliverable 6 - Stress Testing

* [x] `wrk` installed
* [x] 2,001 concurrent connections
* [x] Throughput measured
* [x] Latency distribution measured
* [x] Timeout behavior measured
* [x] Results saved
* [x] Stress-test analysis documented

### Deliverable 7 - Input Drift

* [x] Training distribution loaded
* [x] 100-row prediction distribution loaded
* [x] 13 production features compared
* [x] Statistical drift tests performed
* [x] Drift report generated
* [x] Result: 0/13 features flagged

## 24. Final Submission Verification

Before leaving the exam, verify the following:

```text
Private GitHub repository: YES
IITMBSMLOps collaborator: ACCEPTED
GCP Course Team access: VERIFIED
SHAP analysis: COMPLETE
Fairlearn analysis: COMPLETE
Docker image: BUILT
Artifact Registry: COMPLETE
GKE deployment: RUNNING
HPA maximum: 3 pods
100 predictions: COMPLETE
Cloud Logging: VERIFIED
wrk 2,001 concurrency test: COMPLETE
Input drift analysis: COMPLETE
GitHub Actions CI/CD: SUCCESS
```

Final Git status should be clean:

```bash
git status
```

Expected:

```text
nothing to commit, working tree clean
```

EOF

````

After pasting it, **do not commit yet**. First run:

```bash
git status --short
````

Then, if `README.md` is the only new file, we'll commit and push it.
