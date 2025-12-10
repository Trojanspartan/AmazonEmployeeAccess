library(dplyr)
library(tidymodels)
library(embed)
library(keras)
library(discrim)
Sys.setenv(RETICULATE_PYTHON = "C:/Users/wtyle/AppData/Local/r-miniconda/envs/r-reticulate/python.exe")
library(reticulate)
library(tensorflow)
py_require("tensorflow")

trainData = vroom::vroom("train.csv")
testData = vroom::vroom("test.csv")
submission = vroom::vroom("sampleSubmission.csv")

my_recipe <- recipe(ACTION ~ ., data = trainData) %>%
  step_mutate(ACTION = factor(ACTION)) %>%
  step_mutate_at(all_predictors(), fn = as.factor) %>%
  #step_other(all_nominal_predictors(), threshold = 0.001, other = "OTHER") %>%
  step_lencode_mixed(all_nominal_predictors(), outcome = "ACTION") %>%     
  step_range(all_numeric_predictors(), min=0, max=1)

nn_model <- mlp(hidden_units = tune(),
                epochs = 50) %>%
  set_engine("keras") %>% #verbose = 0 prints off less9
  set_mode("classification")

nn_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(nn_model)

tuning_grid <- grid_regular(
  hidden_units(range=c(1, 30)),
  levels = 10
)

## Split data for CV15

folds <- vfold_cv(trainData, v = 5)

## Run the CV18
CV_results <- nn_wf %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            control = control_grid(save_pred = TRUE, verbose = TRUE))

CV_results %>% collect_metrics() %>%
  filter(.metric=="accuracy") %>%
  ggplot(aes(x=hidden_units, y=mean)) + geom_line()#Or leave metrics NULL

## Find Best Tuning Parameters1
bestTune <- CV_results %>%
  select_best()

## Finalize the Workflow & fit it5
final_wf <-
  nn_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=trainData)
  
## Predict11
amazon_predictions = predict(final_wf, new_data=testData, type="prob")

submission_out <- tibble(
  Id = testData$id,
  Action = amazon_predictions$.pred_1
)

# write a new file (recommended)
readr::write_csv(submission_out, "my_submission_nn.csv")