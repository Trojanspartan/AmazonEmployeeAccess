library(dplyr)
library(tidymodels)
library(embed)

trainData = vroom::vroom("train.csv")

my_recipe <- recipe(ACTION ~ ., data = trainData) %>%
  step_mutate_at(c(all_predictors(), all_outcomes()), fn = as.factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.001, other = "OTHER") %>%  
  #step_lencode_mixed(all_of(c("RESOURCE")), outcome = "ACTION") %>%     
  step_dummy(all_nominal_predictors())                                            

prep <- prep(my_recipe)
baked <- bake(prep, new_data = NULL)
