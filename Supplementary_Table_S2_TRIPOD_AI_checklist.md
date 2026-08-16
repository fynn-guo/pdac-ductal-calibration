# Supplementary Table S2. TRIPOD+AI checklist

Working checklist for development and external validation of the PDAC8 prognostic score. Final page and line numbers should be updated after PDF typesetting and checked against the journal's required TRIPOD+AI version.

| Item | Reporting requirement | Current manuscript location | Status |
|---|---|---|---|
| Title | Identify development/validation and prediction-model focus | Title; Abstract | Partial: explicitly add “development and external validation” if required by journal instructions |
| Abstract | Report objectives, data, participants, predictors, outcome, model, performance, and conclusion | Abstract | Partial: add cohort-level sample/event counts if space permits |
| Background | Explain clinical context and rationale | Introduction | Covered |
| Objectives | State prediction-model objectives | Introduction; Results 5–6 | Covered |
| Data source | Describe source, provenance, and accessions | Data availability; Methods | Covered |
| Participants | Describe eligibility, exclusions, and flow | Methods; Results | Partial: add explicit flow and exclusion counts |
| Outcome | Define outcome, time horizon, and assessment | External validation; Figure 6 | Partial: state the exact survival endpoint and censoring rule |
| Predictors | Define all predictors and preprocessing | Methods; PDAC8 score definition | Covered |
| Sample size/events | Report sample size and outcome events | Results, Figure 6 | Covered for current cohorts |
| Missing data | Describe missingness and handling | Methods | Partial: add variable-level missingness and handling details |
| Model development | Describe feature selection and model training | Machine Learning Model Construction and Feature Selection | Covered |
| AI/ML specification | Report algorithm, hyperparameters, random seed, and software | Methods | Partial: add full software environment and complete hyperparameter list |
| Leakage control | Describe participant/sample-aware splitting and prevention of information leakage | Methods; Limitations | Partial: expand patient/sample-level split details |
| Model output | Define the final model/score and how it is calculated | PDAC8 score definition | Covered |
| External validation | Describe independent cohort and application without refitting | Cross-Cohort Clinical Validation; Methods | Covered |
| Performance measures | Report discrimination, calibration, and clinical utility | Results, Figure 6 | Covered for reported analyses |
| Uncertainty | Provide confidence intervals or other uncertainty measures | Results, Figure 6 | Partial: add CIs for C-index, ROC, and calibration where available |
| Model updating | Report whether model updating was performed | Methods | Covered: no cohort-specific refitting |
| Clinical interpretation | Explain potential use and decision context | Discussion | Partial: avoid clinical deployment claims without prospective validation |
| Limitations | Discuss bias, generalisability, missingness, and dataset limitations | Discussion, Limitations | Covered/partial: add calibration and transportability limitations |
| Registration/protocol | Provide protocol or registration information if applicable | Not applicable to current retrospective reanalysis | State explicitly if no protocol/registration exists |
| Data availability | State how data and code can be accessed | Data and Code Availability | Partial: provide code repository URL before submission |
| AI transparency | Report model provenance, reproducibility, and human oversight | Methods; Data and Code Availability | Partial: add software versions, repository commit, and reproducibility manifest |
