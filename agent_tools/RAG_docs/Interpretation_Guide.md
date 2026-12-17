## 1. Clinical Feature Correlation Matrix

The correlation matrix heatmap evaluates the linear relationships between continuous clinical variables.

* **Scale Interpretation:** Values range from -1.0 to 1.0. A value of 1.0 indicates a perfect positive correlation, -1.0 indicates a perfect negative correlation, and 0 indicates no linear relationship.


* **Identifying Collinearity:** Look for deep red (highly positive) or deep blue (highly negative) squares. Highly correlated variables (e.g., above 0.8 or below -0.8) may introduce multicollinearity if included together in the Cox model, potentially skewing hazard ratio estimates.

## 2. Data Quality Control (QC) Summaries

The ingestion node provides deterministic QC metrics for the dataset.

* **Missing Data Profile:** Reviews the percentage of missing values per feature. High missingness in non-critical columns may require imputation, while records missing critical endpoints (time, status) are dropped.


* **Outlier Detection (1.5x IQR):** Identifies extreme values that fall below the lower bound or above the upper bound of the interquartile range. Clinicians should review these specific records to determine if they represent data entry errors or genuine physiological anomalies.



## 3. Kaplan-Meier Overall Survival Curve

This non-parametric plot estimates the probability of patient survival over time.

* **Axes:** The x-axis represents the observation time (e.g., days), and the y-axis represents the survival probability (from 1.0 down to 0.0).


* **Curve Dynamics:** The curve steps down each time an observed event (death) occurs.


* **Median Survival Time:** To find the median survival time for the cohort, locate 0.5 on the y-axis and trace horizontally to where it intersects the curve, then read the corresponding time on the x-axis.

## 4. Cox Proportional Hazards Model Summary Table

This table quantifies the impact of specific covariates on the risk of the survival event.

* **Hazard Ratio (`exp(coef)`):** Indicates the relative risk associated with a one-unit increase in the covariate. A value greater than 1 signifies an increased risk of mortality, while a value less than 1 signifies a decreased risk (a protective effect). A value exactly equal to 1 indicates no effect.


* **P-value (`p`):** Measures the statistical significance of the covariate's effect. A standard threshold of `p < 0.05` is typically used to confirm that the covariate is a significant predictor of survival.


* **95% Confidence Interval (`exp(coef) lower 95%` to `exp(coef) upper 95%`):** Provides the range in which the true hazard ratio falls with 95% confidence. If this interval includes 1.0 (e.g., 0.95 to 1.15), the covariate's effect is not statistically significant, corroborating a high p-value.

## Clinical Variable Interpretation: Ranges, Implications, and References

### 1. ECOG Performance Status (`ph.ecog`)

* **Normal Range:** A score of `0` indicates the patient is fully active and able to carry on all pre-disease performance without restriction.
* **Abnormal Range:** Scores of `1` to `4` represent increasing levels of disability, from restricted in physically strenuous activity (`1`) to completely disabled and totally confined to a bed or chair (`4`). A score of `5` denotes death.
* **Potential Consequences:** Higher ECOG scores strongly predict poorer overall survival, decreased tolerance to aggressive chemotherapy, and a higher likelihood of treatment-related toxicity in lung cancer patients.
* **External Reference:** Oken, M. M., et al. (1982). *Toxicity and response criteria of the Eastern Cooperative Oncology Group*. American Journal of Clinical Oncology, 5(6), 649-655.

### 2. Karnofsky Performance Status (`ph.karno`, `pat.karno`)

* **Normal Range:** Scores of `90` to `100` indicate normal activity with minor or no evidence of disease.
* **Abnormal Range:** Scores of `80` or below indicate the patient is unable to carry on normal activity or do active work. Scores below `50` indicate the patient requires considerable assistance and frequent medical care.
* **Potential Consequences:** Declining Karnofsky scores correlate with a progressive inability to care for oneself, requiring institutional or palliative care, and are robust indicators of shorter survival times in advanced malignancies.
* **External Reference:** Karnofsky, D. A., et al. (1948). *The use of the nitrogen mustards in the palliative treatment of carcinoma*. Cancer, 1(4), 634-656.

### 3. Unintentional Weight Loss (`wt.loss`)

* **Normal Range:** Stable weight, typically defined as losing less than 2% to 5% of total body weight over a 6-month period.
* **Abnormal Range:** Clinically significant involuntary weight loss is generally defined as losing >5% of baseline body weight over 6 months, often indicative of cancer cachexia.
* **Potential Consequences:** Severe weight loss in lung cancer patients leads to muscle wasting (sarcopenia), severe fatigue, diminished immune response, impaired response to antineoplastic therapies, and significantly reduced overall survival.
* **External Reference:** Dewys, W. D., et al. (1980). *Prognostic effect of weight loss prior to chemotherapy in cancer patients*. The American Journal of Medicine, 69(4), 491-497.

### 4. Caloric Intake (`meal.cal`)

* **Normal Range:** Adequate caloric intake to meet Resting Energy Expenditure (REE), typically ranging from 25–30 kcal/kg of body weight per day for cancer patients (roughly 1800 to 2500 calories, depending on baseline size).
* **Abnormal Range:** Sustained caloric intake significantly below metabolic demands (e.g., < 1500 kcal/day), often driven by tumor-induced anorexia or gastrointestinal toxicity.
* **Potential Consequences:** Chronic caloric deficits exacerbate cachexia, accelerate lean muscle loss, increase susceptibility to infections, and further degrade the patient's ECOG and Karnofsky performance statuses.
* **External Reference:** Arends, J., et al. (2017). *ESPEN guidelines on nutrition in cancer patients*. Clinical Nutrition, 36(1), 11-48.