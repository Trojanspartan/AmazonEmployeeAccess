library(dplyr)
library(tidymodels)
library(embed)
library(kknn)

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

## knn model3
knn_model <- nearest_neighbor(neighbors=tune()) %>% # set or tune4
  set_mode("classification") %>%
  set_engine("kknn")

knn_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(knn_model)

tuning_grid <- grid_regular(
  neighbors(),
  levels = 10
)

## Split data for CV15
folds <- vfold_cv(trainData, v = 5, repeats=1)

## Run the CV18
CV_results <- knn_wf %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc)) #Or leave metrics NULL

## Find Best Tuning Parameters1
bestTune <- CV_results %>%
  select_best()

## Finalize the Workflow & fit it5
final_wf <-
  knn_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=trainData)

## Predict11
amazon_predictions = predict(final_wf, new_data=testData, type="prob")

submission_out <- tibble(
  Id = testData$id,
  Action = amazon_predictions$.pred_1
)

# write a new file (recommended)
readr::write_csv(submission_out, "my_submission_knnPCA.csv")