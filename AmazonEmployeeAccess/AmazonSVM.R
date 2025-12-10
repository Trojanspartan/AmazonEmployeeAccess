library(dplyr)
library(tidymodels)
library(embed)
library(discrim)
library(kernlab)
library(doParallel)
library(foreach)
library(doFuture)
library(future)

Sys.setenv(OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1",
           OPENBLAS_NUM_THREADS = "1", NUMEXPR_NUM_THREADS = "1")

plan(multisession, workers = max(1, parallel::detectCores() - 1))
registerDoFuture()
options(future.scheduling = 2)



# # spin up workers (use all but 1 core)
# n_cores <- max(1, parallel::detectCores() - 1)
# cl <- parallel::makePSOCKcluster(n_cores)
# doParallel::registerDoParallel(cl)

trainData = vroom::vroom("train.csv")
testData = vroom::vroom("test.csv")
submission = vroom::vroom("sampleSubmission.csv")

my_recipe <- recipe(ACTION ~ ., data = trainData) %>%
  step_mutate(ACTION = factor(ACTION), skip = TRUE) %>%
  step_mutate_at(all_predictors(), fn = as.factor) %>%
  #step_other(all_nominal_predictors(), threshold = 0.001, other = "OTHER") %>%  
  step_lencode_mixed(all_nominal_predictors(), outcome = "ACTION") %>%     
  #step_dummy(all_nominal_predictors())  %>%
  step_normalize(all_predictors()) #%>%
  #step_pca(all_predictors(), threshold=.9)  

svmRadial <- svm_rbf(rbf_sigma=tune(), cost=tune()) %>% # set or tune8
  set_mode("classification") %>%
  set_engine("kernlab")

svm_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(svmRadial)

tuning_grid <- grid_regular(
  cost(),
  rbf_sigma(),
  levels = 5
)

## Split data for CV15
folds <- vfold_cv(trainData, v = 5, repeats=1)

## Run the CV18
CV_results <- svm_wf %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc), 
            control = control_grid(save_pred = TRUE, 
                                   verbose = TRUE, 
                                   parallel_over = "everything", 
                                   pkgs = c("tidymodels","embed","discrim","kernlab"))) #Or leave metrics NULL

## Find Best Tuning Parameters1
bestTune <- CV_results %>%
  select_best()

## Finalize the Workflow & fit it5
final_wf <-
  svm_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=trainData)

## Predict11
amazon_predictions = predict(final_wf, new_data=testData, type="prob")

submission_out <- tibble(
  Id = testData$id,
  Action = amazon_predictions$.pred_1
)

# write a new file (recommended)
readr::write_csv(submission_out, "my_submission_svm.csv")

# parallel::stopCluster(cl)
# doParallel::registerDoSEQ()

plan(sequential)
registerDoSEQ()