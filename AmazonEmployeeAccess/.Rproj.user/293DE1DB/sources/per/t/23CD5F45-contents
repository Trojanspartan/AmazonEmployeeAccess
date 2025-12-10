library(dplyr)
library(tidymodels)
library(embed)

trainData = vroom::vroom("train.csv")
testData = vroom::vroom("test.csv")
submission = vroom::vroom("sampleSubmission.csv")

my_recipe <- recipe(ACTION ~ ., data = trainData) %>%
  step_mutate(ACTION = factor(ACTION), skip = TRUE) %>%
  step_mutate_at(all_predictors(), fn = as.factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.001, other = "OTHER") %>%  
  #step_lencode_mixed(all_of(c("RESOURCE")), outcome = "ACTION") %>%     
  step_dummy(all_nominal_predictors()) %>%
  #step_normalize(all_predictors()) %>%
  #step_pca(all_predictors(), threshold=.9)    

logRegModel <- logistic_reg() %>% #Type of model3
  set_engine("glm")

logistic_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(logRegModel) %>%
  fit(data = trainData)

amazon_predictions <- predict(logistic_wf,
                              new_data=testData,
                              type="prob")

submission_out <- tibble(
  Id = testData$id,
  Action = amazon_predictions$.pred_1
)

# write a new file (recommended)
readr::write_csv(submission_out, "my_submissionPCA.csv")
