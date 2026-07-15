[README.md](https://github.com/user-attachments/files/30053252/README.md)
# bank-term-deposit-prediction
EDA + Logistic Regression on 41K+ bank marketing records to predict term deposit subscriptions — 91% accuracy, 0.94 AUC. Includes actionable campaign insights.  Suggested topics/tags: data-science machine-learning logistic-regression eda python pandas scikit-learn bank-marketing classification data-visualization
# Bank Term Deposit Marketing — Exploratory & Predictive Analysis

Analysis of a Portuguese bank's telemarketing campaign for term deposit subscriptions. The goal: understand which customers subscribe, what drives them to say "yes," and build a model that predicts subscription likelihood.

**Dataset:** 41,188 customer records × 21 features (demographics, contact history, and macroeconomic indicators), based on the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).

**Tools:** Python · pandas · seaborn/matplotlib · scikit-learn (Logistic Regression)

---

## 1. Data Overview

- **41,188 rows, 21 columns** — no missing values in any column.
- Target variable `y`: whether the customer subscribed to a term deposit (`yes`/`no`).
- Class imbalance: **36,548 "no" vs. 4,640 "yes"** (~11.3% subscription rate) — typical of marketing campaigns and something the model has to work around.
- Features span customer demographics (age, job, marital status, education), financial info (default, housing/personal loans), campaign contact details (channel, month, day, number of contacts), and macroeconomic context (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`).

## 2. Customer Demographics

**Age distribution** — the customer base skews toward working-age adults, with a strong concentration between 30–40 years old and a long tail into retirement age.

![Age Distribution](images/age_distribution.png)

**Job distribution** — administrative, blue-collar, and technician roles make up the bulk of contacts, while retirees and students are smaller but (as later analysis shows) disproportionately valuable segments.

![Job Distribution](images/job_distribution.png)

## 3. Economic Context & Deposit Trends

Consumer Price Index (CPI) at the time of contact shows a modest but consistent relationship with subscription outcomes — customers contacted during periods of slightly lower CPI were marginally more likely to subscribe (avg. 93.35 vs. 93.60 for non-subscribers).

![CPI by Deposit Subscription](images/cpi_by_deposit_bar.png)
![CPI Distribution by Deposit Subscription](images/cpi_by_deposit_box.png)

## 4. Campaign Effectiveness

**Number of contacts:** Subscribers were, on average, contacted *fewer* times during the campaign than non-subscribers — repeated cold-calling doesn't help, and likely hurts conversion.

![Contacts vs Deposit Subscription](images/campaign_by_deposit.png)
![Campaign Contact Distribution](images/campaign_histogram.png)

**Contact channel:** Most customers were reached via **cellular** (26,144) rather than **telephone** (15,044).

![Contact Method Distribution](images/contact_method_dist.png)

This channel choice matters a lot — cellular outreach converts **nearly 3x better** than landline calls:

| Contact Method | Subscription Rate |
|---|---|
| Cellular | **14.74%** |
| Telephone | 5.23% |

![Subscription Rate by Contact Method](images/subscription_by_contact.png)
![Subscription Rate by Contact Method (Stacked)](images/subscription_by_contact_stacked.png)

**Call duration:** One of the strongest behavioral signals in the data — successful subscribers consistently had **longer calls** than those who declined, suggesting engagement during the call itself is a leading indicator of interest.

![Call Duration vs Subscription](images/duration_by_subscription.png)

**Prior campaign outcome:** If a customer said "yes" in a previous campaign, they're dramatically more likely to say "yes" again — a **65.1% subscription rate** for past successes, vs. 14.2% for past failures and 8.8% for customers never previously contacted.

![Subscription Rate by Previous Outcome](images/subscription_by_poutcome.png)

## 5. Correlation Analysis

The macroeconomic indicators are highly inter-correlated (`emp.var.rate`, `euribor3m`, and `nr.employed` move together, correlations of 0.9+), which makes sense — they all track the broader economic cycle. `previous` (number of prior contacts) is negatively correlated with `pdays` and with the macro indicators, reflecting how campaign timing shifted across the observation window.

![Correlation Heatmap](images/correlation_heatmap.png)

## 6. Predictive Model — Logistic Regression

Categorical features were label-encoded, numeric features standardized, and the data split 80/20 (stratified on the target) into train/test sets.

### Performance

| Metric | Score |
|---|---|
| Accuracy | **91.39%** |
| Precision (Yes) | 70.0% |
| Recall (Yes) | 41.3% |
| F1 Score (Yes) | 51.9% |
| **AUC** | **0.937** |

The model is strong at ranking customers by likelihood to subscribe (AUC 0.94), and precise when it does predict "yes" (70%). Recall is the weak point — it misses over half of actual subscribers — a direct consequence of the ~11% class imbalance. In a real deployment, adjusting the decision threshold or using class weighting would trade some precision for materially better recall.

![Confusion Matrix](images/confusion_matrix.png)
![ROC Curve](images/roc_curve.png)

### What drives the prediction?

![Feature Importance](images/feature_importance.png)

Top positive predictors: **call duration**, **euribor3m** (interest rate environment), and **CPI**.
Top negative predictors: **emp.var.rate** and **nr.employed** — when employment is strong and rates are rising, customers are less inclined to lock money into a term deposit (opportunity cost of other options).

## 7. Key Takeaways

1. **Age & Job** — Customers aged 30–40 and 55+, and those in management, retired, or student roles, subscribe at above-average rates.
2. **Contact Channel** — Cellular outreach converts nearly 3x better than telephone. Prioritize mobile contact lists.
3. **Call Quality over Quantity** — Longer, more engaged calls correlate with subscription; excessive repeat contacts correlate with lower conversion. Fewer, better calls beat more calls.
4. **Past Success Predicts Future Success** — Customers who converted in a prior campaign are ~4.5x more likely to convert again than those who declined before.
5. **Macroeconomic timing matters** — Falling interest rates and softer employment conditions align with higher subscription rates, since term deposits become more attractive relative to other options.

**Recommendation:** Focus outreach on cellular channels, prioritize re-engaging past converters, and treat call duration as a live signal — the longer a prospect stays engaged on the call, the more likely they are to convert.

---

## Repository Contents

```
├── README.md                              — this report
├── Advanced_Bank_Term_Deposit.ipynb       — full analysis notebook (EDA + model)
└── images/                                — exported charts referenced above
```

## Reproducing this analysis

```bash
pip install pandas numpy seaborn matplotlib scikit-learn jupyter
jupyter nbconvert --to notebook --execute Advanced_Bank_Term_Deposit.ipynb
```

