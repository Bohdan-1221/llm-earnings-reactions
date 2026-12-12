# Explaining Post-Earnings Returns with Large Language Models

## Project Overview

Traditional financial models use quantitative indicators, such as earnings surprise, to explain stock price reactions following corporate earnings announcements. However, earnings releases and earnings calls contain additional qualitative information that may not be fully captured by conventional financial metrics.

This project investigates whether Large Language Models can extract economically meaningful information from corporate disclosures and provide incremental explanatory power beyond traditional earnings surprise measures.

This project extends the Explaining Markets baseline with open Mistral models and GEPA prompt optimization in DSPy.

## Key findings

1. **Pre-release expectations matter more than the model or the prompt.** The paper gives models only
   the call itself. With the organizers' earnings preview in context, the same OpenAI baseline rises
   from 7.2% to 16.1% R² in 2026Q4, the largest single gain in this project.
2. **GEPA's validation gain does not survive a new quarter.** Selecting the prompt on 2026Q3 and testing
   on 2026Q4, R² rises from 15.0% to 21.5% on validation but only from 9.8% to 10.0% on the test
   (+0.2 p.p., 95% CI [−1.2; +1.6]). The paper evaluates within a single quarter.
3. **An open 14B model matches the organizers' Gemini baseline.** ministral-14b reaches 13.6% combined
   R² versus 13.5% for Gemini (difference +0.1 p.p., CI [−1.4; +1.6]).
4. **Diminishing returns to model size.** 3B → 8B adds +1.7 p.p. (significant), 8B → 14B +0.6 p.p.
   (CI [−0.6; +1.9], not significant), using a paired bootstrap of R² differences.

### LLM Benchmark Comparison

![R² by model, 2026Q4](results/figures/04_r2_by_model.png)

### GEPA: Temporal Generalization

![GEPA: validation vs test](results/figures/05_gepa_val_vs_test.png)

### Earnings Surprise Specifications

The following specifications are evaluated against abnormal return percentiles using a common sample of 11,122 observations.

| Specification                |   R² |
| ---------------------------- | ----: |
| Raw Earnings Surprise        | 0.06% |
| Winsorized Earnings Surprise | 2.31% |
| Ranked Earnings Surprise     | 6.58% |

### LLM Benchmark Comparison

The following results are obtained using a common evaluation sample of 2,676 earnings events from 2026Q4.

| Model                  | Combined R² |
| ---------------------- | -----------: |
| OpenAI Preview         |       17.89% |
| Ministral 14B          |       13.60% |
| Gemini                 |       13.47% |
| Moonshot AI            |       13.01% |
| Ministral 8B           |       13.00% |
| DeepSeek               |       12.83% |
| Z AI                   |       12.68% |
| OpenAI                 |       11.79% |
| Ministral 3B           |       11.32% |
| Earnings Surprise Only |        6.79% |

Ministral 14B achieves the highest observed combined explanatory power among the evaluated Ministral models, approximately doubling the R² of the earnings surprise baseline.

### Model Size Analysis

| Model         | Standalone LLM R² | Combined R² | Incremental R² |
| ------------- | -----------------: | -----------: | --------------: |
| Ministral 3B  |              7.03% |       11.32% |      +4.52 p.p. |
| Ministral 8B  |              9.12% |       13.00% |      +6.20 p.p. |
| Ministral 14B |              9.88% |       13.60% |      +6.81 p.p. |

A paired bootstrap comparison between Ministral 8B and Ministral 14B produces an observed combined R² improvement of approximately 0.60 percentage points, with a 95% confidence interval ranging from −0.63 to +1.91 percentage points.

These results motivate further investigation of prompt optimization as a potentially more computationally efficient alternative to increasing model size.

## Research Objectives

The project addresses five primary research questions:

1. How much of the abnormal return around earnings calls does the earnings surprise explain,
   and how sensitive is this to extreme observations?
2. Do LLM predictions explain abnormal returns beyond the earnings surprise?
3. How much does pre-release information (the earnings preview) add to an LLM's explanatory power?
4. How does model size affect explanatory power within one model family (Ministral 3B, 8B, 14B)?
5. Can automatic prompt optimization (GEPA) improve explanatory power without changing model weights?

## Dataset

The data is obtained from the Explaining Markets historical earnings event archive.

### Dataset Overview

| Attribute          | Description        |
| ------------------ | ------------------ |
| Data source        | Explaining Markets |
| Event type         | Earnings Release   |
| Period             | 2025Q4 – 2026Q4   |
| Frequency          | Event-level        |
| Raw observations   | 11,468             |
| Clean observations | 11,462             |
| Raw format         | Compressed JSONL   |
| Processed format   | Parquet            |

The dataset contains structured financial information, corporate disclosures, realized stock returns, and existing LLM benchmark predictions.

### Key Variables

| Variable              | Description                                   |
| --------------------- | --------------------------------------------- |
| `event_id`          | Unique earnings event identifier              |
| `ticker`            | Stock ticker                                  |
| `source_quarter`    | Archive quarter                               |
| `event_datetime`    | Earnings event timestamp                      |
| `knowledge_cutoff`  | Information cutoff timestamp                  |
| `r_i`               | Realized stock return                         |
| `r_m`               | Realized market return                        |
| `car1`              | Market-adjusted abnormal return               |
| `earnings_surprise` | Quantitative earnings surprise                |
| `earnings_facts`    | Key facts extracted from earnings disclosures |
| `earnings_preview`  | Pre-earnings preview report                   |
| `baseline_*`        | Existing LLM-derived predictions              |

### Data Processing

The preprocessing pipeline includes:

- Historical archive acquisition.
- Consolidation of quarterly datasets.
- Extraction of nested JSON structures.
- Data quality assessment.
- Missing-value and duplicate analysis.
- Financial variable validation.
- Filtering of invalid observations.
- Export of the analytical dataset to Parquet.

## Methodology

### Abnormal Returns

The target variable is the market-adjusted abnormal return:

$$
CAR_i = r_i-r_m
$$

where $r_i$ represents the realized stock return and $r_m$ represents the corresponding market return.

To reduce the influence of extreme observations, abnormal returns and earnings surprise are transformed into within-quarter percentile ranks for the primary regression analysis.

### Earnings Surprise Baseline

The traditional quantitative baseline is estimated using Ordinary Least Squares:

$$
y_i=\alpha+\beta_{ES}ES_i+\varepsilon_i
$$

where $y_i$ denotes the abnormal return percentile and $ES_i$ denotes the earnings surprise signal.

Raw, winsorized, and percentile-ranked earnings surprise specifications are compared to assess sensitivity to extreme observations.

### LLM-Derived Predictions

The language models receive two primary textual inputs:

- Key facts discussed in the earnings call.
- Pre-earnings preview report, when available.

The prediction program generates:

- Predicted abnormal return percentile.
- Predicted return classification.
- Supporting rationale.

The implementation follows the original Explaining Markets prediction framework and uses DSPy to structure model inputs and outputs.

### Econometric Evaluation

Three regression specifications are considered.

**Earnings Surprise Only**

$$
y_i=\alpha+\beta_{ES}ES_i+\varepsilon_i
$$

**LLM Only**

$$
y_i=\alpha+\beta_{LLM}LLM_i+\varepsilon_i
$$

**Combined Model**

$$
y_i=\alpha+\beta_{ES}ES_i+\beta_{LLM}LLM_i+\varepsilon_i
$$

The incremental explanatory power of the LLM signal is measured as:

$$
\Delta R^2=R^2_{Combined}-R^2_{ES}
$$

All model comparisons within an experiment use identical observations whenever possible.

## Language Models

The project evaluates three models from the Ministral family:

| Model         | Model Identifier       |
| ------------- | ---------------------- |
| Ministral 3B  | `ministral-3b-2512`  |
| Ministral 8B  | `ministral-8b-2512`  |
| Ministral 14B | `ministral-14b-2512` |

Existing benchmark predictions from OpenAI, Gemini, DeepSeek, Moonshot AI, and Z AI are also evaluated.

The inference pipeline supports parallel API requests and incremental prediction caching to reduce redundant computation and facilitate reproducibility.

## Automatic Prompt Optimization

The project investigates Genetic-Pareto (GEPA), a reflection-based prompt optimization algorithm implemented within DSPy.

Unlike conventional fine-tuning, GEPA modifies natural-language instructions while keeping the underlying model weights unchanged.

The optimization process includes:

1. Generating predictions using the original prompt.
2. Evaluating prediction errors.
3. Reflecting on model performance.
4. Generating alternative prompt instructions.
5. Evaluating candidate prompts.
6. Selecting an optimized program.

### Optimization Objectives

Two optimization objectives are considered, inspired by the methodology presented in Koijen and Levy (2026).

**MSE with a Covariance-Based Term**

$$
Score=1+(p-0.5)(a-0.5)-(p-a)^2
$$

where $p$ is the predicted abnormal return percentile and $a$ is the realized abnormal return percentile.

The second objective represents an event-level adaptation of the MSE-minus-covariance loss rather than an exact replication of the original paper's residual-based optimization framework.

**Difference from the paper.** The paper first regresses returns on the earnings surprise in the training set and optimizes predictions of the residual (the part of the return the surprise does not explain). We optimize the return percentile directly, as the residuals would be noisy with 300 training events.

### Experimental Design

A chronological split is used to separate prompt optimization from subsequent evaluation.

| Dataset    | Period       | Purpose                                     |
| ---------- | ------------ | ------------------------------------------- |
| Training   | Early 2026Q3 | Prompt optimization                         |
| Validation | Late 2026Q3  | Candidate prompt selection                  |
| Evaluation | 2026Q4       | Original versus optimized prompt comparison |

Training and validation observations are sampled from their respective periods using a fixed random seed.

The optimization experiment focuses on events with available earnings preview reports.

## Evaluation Metrics

The project considers several complementary performance measures:

| Metric                         | Purpose                                              |
| ------------------------------ | ---------------------------------------------------- |
| R²                            | Explanatory power                                    |
| Incremental R²                | Additional information beyond earnings surprise      |
| Spearman Correlation           | Ranking performance                                  |
| Regression Coefficients        | Direction and magnitude of statistical relationships |
| Bootstrap Confidence Intervals | Uncertainty in model performance differences         |

Paired bootstrap resampling is used to compare competing models on identical observations.

## Repository Structure

The intended modular repository structure is:

```text
earnings_prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_earnings_surprise.ipynb
│   ├── 03_llm_benchmarks.ipynb
│   ├── 04_mistral_baseline.ipynb
│   ├── 05_gepa_ministral14b.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── api_client.py
│   ├── extractors.py
│   ├── preprocessing.py
│   ├── predictor.py
│   ├── evaluation.py
│
├── results/
│   ├── figures/
│   ├── optimized_instruction.txt
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Notebooks

| Notebook                  | Description                                                                  |
| ------------------------- | ---------------------------------------------------------------------------- |
| 01 — Data Exploration    | Data extraction, quality assessment, preprocessing, and exploratory analysis |
| 02 — Earnings Surprise   | Econometric analysis and comparison of earnings surprise specifications      |
| 03 — LLM Benchmarks      | Evaluation of existing LLM-derived predictions                               |
| 04 — Mistral Baseline    | Comparison of Ministral models and model size effects                        |
| 05 — Prompt Optimization | GEPA configuration, optimization objectives, and prompt analysis             |

## Technology Stack

| Category            | Tools                                                                                              |
| ------------------- | -------------------------------------------------------------------------------------------------- |
| Language            | Python 3.12                                                                                        |
| Data processing     | pandas, NumPy, PyArrow (Parquet)                                                                   |
| Econometrics        | statsmodels (OLS with HC3 standard errors)                                                         |
| LLM programs        | DSPy 3.5 (`ChainOfThought`, signatures, caching)                                                 |
| Prompt optimization | GEPA via `dspy.GEPA`                                                                             |
| Language models     | Mistral API (Ministral 3B / 8B / 14B, Mistral Large for reflection), called through DSPy / LiteLLM |
| Data access         | requests (Explaining Markets API)                                                                  |
| Visualization       | Matplotlib, seaborn                                                                                |
| Concurrency         | `concurrent.futures.ThreadPoolExecutor`, tqdm                                                    |
| Configuration       | python-dotenv                                                                                      |
| Environment         | Jupyter, VS Code, Git / GitHub                                                                     |

## Limitations

Several limitations should be considered when interpreting the results.

- Reported regression R² values primarily measure explanatory power rather than independently validated out-of-sample predictive performance.
- The fourth-quarter evaluation sample was previously examined during baseline model comparison and therefore does not represent a completely untouched holdout dataset.
- Earnings preview availability differs substantially across quarters.
- Retrospective textual data may introduce information leakage if information cutoff requirements are not satisfied.
- Event-level bootstrap resampling may not fully account for dependence across companies or earnings announcement dates.
- API-based inference introduces computational costs and potential reproducibility constraints.

## Project Status

The data processing, earnings surprise analysis, benchmark evaluation, and Ministral baseline experiments have been developed.

GEPA prompt optimization and the final comparative evaluation constitute the subsequent research stages. Their results will be incorporated into this README once the experimental pipeline and evaluation samples have been finalized.

## References

- Koijen, R. S. J., and Levy (2026). [*Assessing the Benefits of Optimized Agentic AI Systems for Asset Pricing*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6474601).
- [Explaining Markets — Baseline Earnings Summary](https://github.com/explaining-markets/baseline-earnings-summary).
- [Explaining Markets — Historical Archive Examples](https://github.com/explaining-markets/examples).
- [Explaining Markets — Earnings Previews](https://explainingmarkets.ai/blog/earnings-previews).
- [DSPy Documentation](https://dspy.ai/).
- [Mistral AI Documentation](https://docs.mistral.ai/).

## Acknowledgements

This project builds upon the publicly available Explaining Markets research framework, historical earnings event data, and baseline prediction methodology.

It is an independent research and portfolio project intended for educational and analytical purposes.

AI assistance. Claude was used as an assistant throughout the project: explaining
statistical and DSPy concepts, drafting parts of the code
and editing the documentation. The research design, experiments,
decisions and verification of all results are my own.
