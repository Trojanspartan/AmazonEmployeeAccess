library(tidymodels)
library(dplyr)
library(tidymodels)
library(embed)

trainData = vroom::vroom("train.csv")
testData = vroom::vroom("test.csv")
submission = vroom::vroom("sampleSubmission.csv")

my_recipe <- recipe(ACTION ~ ., data = trainData) %>%
  step_mutate(ACTION = factor(ACTION), skip = TRUE) %>%
  step_mutate_at(all_predictors(), fn = as.factor) %>%
  #step_other(all_nominal_predictors(), threshold = 0.001, other = "OTHER") %>%  
  step_lencode_mixed(all_nominal_predictors(), outcome = "ACTION") %>%     
  #step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors()) %>%
  step_pca(all_predictors(), threshold=.9)   

my_mod <- logistic_reg(mixture=tune(), penalty=tune()) %>% #Type of model3
  set_engine("glmnet")

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

## Grid of values to tune over10
# tuning_grid <- grid_regular(penalty(),
#                             mixture(),
#                             levels = 30)

## L^2 total tuning possibilities13

tuning_grid <- grid_regular(
  penalty(range = c(-6, 0)),  # 1e-6 … 1; tighter than the default
  mixture(range = c(0,1)),        # 0, .2, .4, .6, .8, 1
  levels = 10                 # 40 penalties × 6 mixtures = 240 configs
)

## Split data for CV15x
folds <- vfold_cv(trainData, v = 5, repeats=1)

## Run the CV18
CV_results <- amazon_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc)) #Or leave metrics NULL

## Find Best Tuning Parameters1
bestTune <- CV_results %>%
  select_best()

## Finalize the Workflow & fit it5
final_wf <-
  amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=trainData)

## Predict11
amazon_predictions = final_wf %>%
  predict(new_data = testData, type="prob")

submission_out <- tibble(
  Id = testData$id,
  Action = amazon_predictions$.pred_1
)

# write a new file (recommended)
readr::write_csv(submission_out, "my_submission_penalizedPCA.csv")
