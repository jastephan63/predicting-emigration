# Predicting Plans to Emigrate

Final project for the Statistical Learning course at ETH Zürich, done as a
prediction competition. Joint work by Kyzym and Stephan.

## The task

The course team built a **synthetic dataset of 8,400 respondents**, designed on
the structure of Arab Barometer Wave IV (Algeria, Egypt, Jordan, Lebanon,
Morocco, Palestine, Tunisia, 2016-17) but with artificial statistical
properties, so the holdout cannot be reconstructed from the real survey.

The task: predict whether a respondent reports **any plan to emigrate**
(`emig`) from the survey items. Teams got an 80 percent training sample (6,721
observations); the instructors kept 20 percent (1,679) for evaluation.
Grading was half the report, half the model's AUC on that hidden holdout.

## Our approach

The final pipeline (`training.R`):

1. Drop identifier-like items, then impute missing values with
   **missForest** (random-forest imputation).
2. Recode the five paired-statement aid items to a common three-level scale.
3. A tidymodels recipe: dummy-code, drop zero-variance predictors, normalise,
   and drop one of each pair of predictors correlated above 0.9.
4. **Gradient boosted trees (xgboost)**, 500 trees, tuning `tree_depth`,
   `learn_rate` and `min_n` over a 48-combination grid with five-fold
   cross-validation, selected on ROC AUC, in parallel via doParallel.
5. Fit the winning configuration on the full training set and save it as
   `final_model.Rdata`. In-sample AUC: 0.862.

The boosted model was chosen after a comparison documented in
`notebooks/model_development.Rmd`: lasso-penalised logistic regression, random
forests (including upsampling and ROSE for the class imbalance), gradient
boosting, and an attempted keras neural network. The written report in
`report/` covers the comparison and the choice.

## Repository structure

```
.
├── training.R                    Full training pipeline; saves final_model.Rdata
├── evaluation.R                  Loads the saved model, preprocesses the
│                                 evaluation set identically, and computes AUC
├── final_model.Rdata             The submitted model
├── data/
│   ├── AB4x_train.Rdata          Training sample (course-provided, synthetic)
│   ├── AB4x_eval_mock.Rdata      Structure-identical mock of the holdout
│   └── AB4x_codebook.txt         Variable definitions
├── notebooks/
│   └── model_development.Rmd     The model comparison behind the final choice
└── report/report.pdf             The written report (report.docx alongside)
```

## Reproducing

```r
source("training.R")     # slow: missForest + 48-combination xgboost tuning
source("evaluation.R")
```

One thing to know: `AB4x_eval_mock.Rdata` was produced by shuffling each
variable independently, which deliberately destroys all correlation with the
outcome. Running `evaluation.R` against it checks that the pipeline runs end to
end; the AUC it prints is meaningless by construction. The real evaluation set
stayed with the instructors.

## Data and credits

The datasets are course-provided and synthetic; they contain no real Arab
Barometer responses. The real survey lives at
[arabbarometer.org](https://www.arabbarometer.org). Course: Statistical
Learning, ETH Zürich; the project template and data are the course team's.

Code is released under the MIT Licence, see `LICENSE`.
