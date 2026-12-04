# RetailSense AI — Retail Demand Forecasting & Inventory Optimization

**Project 04 / 60 · Data Science & ML Engineering · Portfolio prototype**

## Executive summary
RetailSense AI forecasts daily unconstrained demand across 10 stores and 30 products, supports inventory replenishment and promotion planning, and exposes a Gradio decision-support application and authenticated FastAPI service. The project uses 219,000 synthetic observations over 730 days and a fixed 30-day future schedule. It is not a live retailer deployment.

## Business requirements
- **BR-01** — 30-day SKU-store demand forecast
- **BR-02** — Temporal model selection
- **BR-03** — Price and promotion planning
- **BR-04** — Stockout and excess stock risk
- **BR-05** — Safety stock and reorder point
- **BR-06** — Economic order quantity
- **BR-07** — Budget-constrained replenishment
- **BR-08** — Explainable AI
- **BR-09** — Business KPI simulation
- **BR-10** — Reusable model and reference outputs

## Architecture and process
```mermaid
flowchart LR
 A[Synthetic retail panel] --> B[Temporal feature engineering]
 B --> C[Five forecasting methods]
 C --> D[Rolling validation and holdout]
 D --> E[Saved XGBoost bundle]
 E --> F[Recursive forecasts and SHAP]
 F --> G[Inventory and business simulation]
 G --> H[Gradio 10 tabs]
 G --> I[FastAPI and Swagger]
 I --> J[Tests and evidence exports]
```
The two interfaces reuse the saved model; neither retrains it. The feature pipeline uses lagged demand (1, 7, 14, 28 days), shifted rolling means and standard deviations, calendar cycles, product/store identifiers, prices and promotions. Future prices and promotions are assumed known. Recursive forecasts feed predictions back into the history within each 30-day window.

## Dataset and temporal evaluation
| Split | Day range (end exclusive) | Rows |
|---|---|---:|
| Training | 0–580 | 174,000 |
| Usable training after lag warmup | 28–580 | 165,600 |
| Validation | 580–670 | 27,000 |
| Independent test | 670–730 | 18,000 |

Three validation and two test windows of 30 days use actual history available before each origin. XGBoost was selected on validation WAPE, not test performance. Future demonstration dates are 31 December 2025–29 January 2026, not a current live forecast.

## Model comparison
| Model | Validation WAPE | Test WAPE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| CatBoost | 17.48% | 16.61% | 8.81 | 12.01 | 0.8517 |
| XGBoost | 17.28% | 16.63% | 8.81 | 12.10 | 0.8495 |
| LightGBM | 17.61% | 16.77% | 8.89 | 12.11 | 0.8492 |
| Moving Average | 22.86% | 22.01% | 11.67 | 17.17 | 0.6969 |
| Seasonal Naive | 26.84% | 25.74% | 13.64 | 19.69 | 0.6016 |

Selected model test SMAPE 18.03%, bias +0.63%. Relative test WAPE reduction versus seasonal naive: 35.4%. WAPE = sum absolute errors / sum actual demand × 100. R² is not classification accuracy.

## Inventory decision engine
Safety stock uses a normal approximation to lead-time forecast residuals. Reorder point = forecast lead-time demand + safety stock. EOQ balances assumed ordering and holding costs. The budget allocator is a greedy risk-margin heuristic; it respects the purchasing cap but does not guarantee a global optimum.

## Verified business scenarios
| Scenario | Observed output |
|---|---:|
| Hyderabad Rice 30-day demand | 1,585.31 units |
| Potential revenue (full fulfillment) | INR 564,261.57 |
| Stock 100, lead time 7, service 95%: reorder point | 406.92 units |
| Recommended purchase | 693 units |
| INR 1,000,000 budget: spent | INR 999,971.47 |
| Unused budget / orders | INR 28.53 / 9 |
| Manual what-if baseline / alternative | 1,585.31 / 3,685.70 units |
| Simulated incremental contribution | INR 924,680.77 |
| Fill rate without / with replenishment | 27.54% / 28.64% |

The manual what-if response does not record the requested discount; no discount is inferred. Financial results are simulated, not realized profit. Low fill rates highlight the need for improved stock policy and multi-period replenishment.

## Explainable AI
Global mean absolute SHAP leaders: 28-day rolling mean (10.706), 7-day rolling mean (6.313), discount (3.662), 14-day rolling mean (3.545), lag 1 (3.029). Manual local explanation: baseline 53.673935, raw prediction 47.413437. SHAP contributions sum to the difference within tolerance. SHAP and what-if outputs are associative, not causal.

## Gradio application
Ten tabs: Executive Dashboard, Demand Forecast, Inventory Intelligence, Budget Optimizer, What-if Analysis, Model Performance, Explainable AI, Retail Analytics, Business Simulator, Reports & Downloads. Twelve original screenshots document the application. Orange input and violet output panels distinguish the workflow.

## REST API
| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Health and reference parity |
| GET | `/model/info` | Model metadata |
| POST | `/forecast` | Single forecast |
| POST | `/forecast/batch` | Batch forecast |
| POST | `/inventory/analyze` | Replenishment analysis |
| POST | `/inventory/optimize` | Budget allocation |
| POST | `/what-if` | Scenario comparison |
| POST | `/explain` | Local SHAP |
| POST | `/business/simulate` | Financial simulation |
| GET | `/analytics` | Store/category/weekday/promotion analytics |
| GET | `/metrics` | Model evaluation |
| GET | `/reports/download` | Report archive |
| GET | `/docs` | Swagger UI |

Protected routes require `X-API-Key`; health and documentation are public. Keys are generated at runtime. Never publish keys, Colab logs containing keys, or untrusted joblib files.

## Verification and performance
- 41/41 automated tests passed in Colab; positive, negative, authentication, validation, budget and SHAP checks.
- 9,000/9,000 reference rows verified; maximum error 0.0000076172, tolerance 0.0001.
- Mean latency 6.87 ms; P95 8.39 ms; 20 sequential in-process HTTP requests for cached baseline forecasts, excluding network. Not a production load test.
- Ten manual Swagger JSON responses preserved; batch response contains one item, while automated tests cover batch behavior.

## Reproduce in Google Colab
Upload the scripts and trusted `RetailSense_Project_04.zip` to `/content`. CPU is sufficient. Install dependencies:
```python
!pip -q install gradio==6.5.1 xgboost==3.1.3 catboost lightgbm joblib scipy matplotlib pandas scikit-learn fastapi uvicorn httpx 'pydantic>=2'
```
Phase 1 (optional regeneration): `!python /content/RetailSense_Phase1.py`. Original training package versions are in `Package_Versions.json` inside the Phase 1 archive; exact regeneration across versions is not guaranteed. The tested inference environment used XGBoost 3.1.3 with reference parity despite serialization version differences.

Phase 2: `%run /content/RetailSense_Phase2_Fast.py --zip /content/RetailSense_Project_04.zip` and use the printed temporary login.

Phase 3: run as a separate process to avoid notebook event-loop conflicts:
```python
!python -u /content/RetailSense_Phase3.py --zip /content/RetailSense_Project_04.zip --port 8004
```
Open the Colab proxy Swagger link, authorize with the generated key, and test `/forecast` with `{"store_id":1,"product_id":1,"horizon":30,"discount":-1}`. Stop the server after testing. If the proxy window is blocked, use Colab's `serve_kernel_port_as_iframe` or `serve_kernel_port_as_window` from another cell after starting the server in a background process. For automated checks only, add `--check`.

## Repository layout (recommended)
```text
README.md
RetailSense_Phase1.py
RetailSense_Phase2_Fast.py
RetailSense_Phase3.py
RetailSense_Project_04.zip
RetailSense_Phase2_Reports.zip
RetailSense_API_Reports.zip
manual_api_responses/
screenshots/
RetailSense_Full_Report.html
```
The Phase 1 archive includes dataset, model, split reports, forecasts, business KPIs, SHAP, and 11 charts. Phase 2 includes session history and module reports. Phase 3 includes test CSV, latency samples, reference verification, OpenAPI schema and automated responses. The manual JSONs are separate evidence.

## Limitations and next improvements
Synthetic unconstrained demand does not model censored sales; future schedules are assumed known. Stockout risk is not calibrated. Greedy allocation is not globally optimal. Single replenishment yields low fill rates. Improve with real ERP/POS data, stockout-aware demand estimation, probabilistic forecasts, multi-period constrained optimization, promotion experiments, drift monitoring, persistent audit storage and production-grade identity management. Public demo links are temporary; no production deployment or load testing is claimed.

## Author
**Narendra Nandyala — Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India)**

Portfolio: https://naren-profile2027.netlify.app/ · GitHub: https://github.com/narenmrkp
