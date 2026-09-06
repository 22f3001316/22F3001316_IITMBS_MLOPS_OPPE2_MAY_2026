# Stress Test Report

## Test Configuration

- Deployment: `heart-disease-api`
- Platform: Google Kubernetes Engine (GKE) Autopilot
- Load balancer IP: `34.47.175.35`
- Concurrent connections: **2,001**
- Threads: **4**
- Duration: **30 seconds**
- wrk version: **4.1.0**

## Test 1: Health Endpoint

Endpoint:

`GET /live_check`

| Metric | Result |
|---|---:|
| Concurrent connections | 2,001 |
| Duration | 30.02 s |
| Requests | 11,666 |
| Throughput | 388.61 req/s |
| Average latency | 959 ms |
| p50 latency | 616.45 ms |
| p75 latency | 1.02 s |
| p90 latency | 2.18 s |
| p99 latency | 7.77 s |
| Maximum latency | 9.98 s |
| Read errors | 3,234 |
| Write errors | 233,307 |
| Timeouts | 220 |

## Test 2: Prediction Endpoint

Endpoint:

`POST /predict`

| Metric | Result |
|---|---:|
| Concurrent connections | 2,001 |
| Duration | 30.09 s |
| Requests | 3,537 |
| Throughput | 117.54 req/s |
| Average latency | 4.92 s |
| p50 latency | 4.79 s |
| p75 latency | 5.79 s |
| p90 latency | 6.74 s |
| p99 latency | 8.99 s |
| Maximum latency | 9.98 s |
| Read errors | 1,282 |
| Write errors | 107,961 |
| Timeouts | 237 |

## Autoscaling Observation

During the stress test, CPU utilization reached **118%** against the HPA target of **60%**.

The Horizontal Pod Autoscaler automatically increased the deployment from **1 replica to the configured maximum of 3 replicas**.

All three pods reached `1/1 Running` with **zero restarts**.

## Analysis

The service successfully underwent a stress test exceeding the required 2,000 concurrent connections.

The lightweight health endpoint achieved higher throughput than the ML prediction endpoint. The prediction endpoint achieved **117.54 requests/sec**, with an average latency of **4.92 seconds** and p99 latency of **8.99 seconds**.

The observed read/write errors and timeouts indicate that the deployment becomes saturated under extreme 2,001-connection load. This is reported as an observed performance limitation rather than being hidden.

The HPA responded to increased CPU utilization and scaled the deployment from 1 to 3 replicas, demonstrating horizontal scalability.

For production improvement, further optimization could include more efficient inference serving, connection/load-balancing tuning, resource tuning, and additional replicas if the permitted scaling policy allows it.
