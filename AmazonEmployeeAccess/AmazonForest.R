library(tidymodels)
library(dplyr)
library(tidymodels)
library(embed)
library(rpart)
library(themis)
library(doParallel)
library(foreach)
library(doFuture)
library(future)
library(finetune)

Sys.setenv(OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1",
           OPENBLAS_NUM_THREADS = "1", NUMEXPR_NUM_THREADS = "1")

plan(multisession, workers = max(1, parallel::detectCores() - 1))
registerDoFuture()
options(future.scheduling = 2)

trainData = vroom::vroom("train.csv")
testData = vroom::vroom("test.csv")
submission = vroom::vroom("sampleSubmission.csv")

my_recipe <- recipe(ACTION ~ ., data = trainData) %>%
  step_mutate(ACTION = factor(ACTION), skip = TRUE) %>%
  step_mutate_at(all_predictors(), fn = as.factor) %>%
  #step_other(all_nominal_predictors(), threshold = 0.001, other = "OTHER") %>%  
  step_lencode_mixed(all_nominal_predictors(), outcome = "ACTION") #%>%
  #step_smote(all_outcomes(), neighbors=5)
  #step_dummy(all_nominal_predictors()) %>%
  #step_normalize(all_predictors())  %>%
  #step_pca(all_predictors(), threshold=.9)  

my_mod <- rand_forest(mtry = tune(),
                      min_n=tune(),
                      trees=300) %>%
  set_engine("ranger", num.threads = 1) %>%
  set_mode("classification")

rec_prep <- prep(my_recipe)
train_baked <- bake(rec_prep, new_data = NULL)

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

## Grid of values to tune over10
# tuning_grid <- grid_regular(penalty(),
#                             mixture(),
#                             levels = 30)

## L^2 total tuning possibilities13

maxNumXs <- train_baked %>% select(-ACTION) %>% ncol()

tuning_grid <- grid_regular(
  mtry(range = c(1, maxNumXs)),
  min_n(range = c(2, 50)),
  levels = 10
)

## Split data for CV15
folds <- vfold_cv(trainData, v = 10, repeats=1)

## Run the CV18
CV_results <- tune_race_anova(
  amazon_workflow %>% update_model(my_mod),   # my_mod has trees=300, num.threads=1
  resamples = vfold_cv(trainData, v = 10, strata = ACTION),
  grid = tuning_grid,
  metrics = metric_set(roc_auc),
  control = control_race(parallel_over = "resamples", verbose = TRUE)
)
## Find Best Tuning Parameters1
bestTune <- CV_results %>%
  select_best()

## Finalize the Workflow & fit it5
final_wf <-
  amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  update_model(
    rand_forest(mtry = bestTune$mtry, min_n = bestTune$min_n, trees = 1000) %>%
      set_engine("ranger", num.threads = max(1, parallel::detectCores() - 1)) %>%  # now use threads
      set_mode("classification")
  ) %>%
  fit(data=trainData)

## Predict11
amazon_predictions = final_wf %>%
  predict(new_data = testData, type="prob")

submission_out <- tibble(
  Id = testData$id,
  Action = amazon_predictions$.pred_1
)

# write a new file (recommended)
readr::write_csv(submission_out, "my_submission_forest_final.csv")

plan(sequential)
registerDoSEQ()