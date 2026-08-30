#Version 25 May 2021

############################################################
#        Methods IV Evaluation (Kyzym and Stephan)         #
############################################################

rm(list=ls())

#Set your working directory here

#Load Library
library(pacman)
p_load(Hmisc, mice, kernlab, MASS, rsample, mi, purrr, compareDF, glmnet, Matrix,
       doParallel, tidymodels, ranger, xgboost, caret, varhandle, missForest, plyr,
       rmarkdown, parallelly, ROCR, fastDummies, imputeMissings, janitor, showtext, curl)

#Define Function to Assess Classification Performance
auc <- function(phat,y){
  pred <- ROCR::prediction(phat, y)
  perf <- ROCR::performance(pred,"auc")
  auc <- perf@y.values[[1]]
  return(auc)
}

#Load Train and Test data
load("data/AB4x_train.Rdata")
load("data/AB4x_eval_mock.Rdata")

#Load Trained Model 
load("final_model.Rdata")

set.seed(69)

train <- train %>% select(-c(q1001c, q1, q2))
#Note: there is no need to re-run the following line if the .training file has already been ran in the same environment
trainn_miss <- missForest(train) 
train <- trainn_miss$ximp %>% as.data.frame()

test <- test %>% select(-c(q1001c, q1, q2))
test_miss <- missForest(test)
test <- test_miss$ximp %>% as.data.frame()

train_recode <- train %>%
  mutate_at(c("aid5a", "aid5b", "aid5c", "aid5d", "aid5e"), recode,
            "Agree very strongly with statement 1" = "1",
            "Agree with statement 1" = "1",
            "Agree very strongly with statement 2" = "2",
            "Agree with statement 2" = "2",
            "Agree with neither (Do not read)" = "3")

test_recode <- test %>%
  mutate_at(c("aid5a", "aid5b", "aid5c", "aid5d", "aid5e"), recode,
            "Agree very strongly with statement 1" = "1",
            "Agree with statement 1" = "1",
            "Agree very strongly with statement 2" = "2",
            "Agree with statement 2" = "2",
            "Agree with neither (Do not read)" = "3")

#Apply Boosted Model Recipe to Test Data
recipe_boost <- 
  recipe(emig ~ ., data = train_recode) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>% 
  step_normalize(all_predictors()) %>%
  step_corr(all_predictors(), 
            threshold = 0.9) %>% prep()

#Bake the Test Data With the Boost Recipe
test_baked <- bake(recipe_boost, new_data = test_recode)

#Obtain Predictions
test_pred <- 
  predict(boost_final_fit, 
          new_data = test_baked,
          type = "prob") %>%
  bind_cols(test_baked)

boost_auc_test <- test_pred %>%
  yardstick::roc_auc(emig, .pred_Yes)
knitr::kable(boost_auc_test) #Final Estimate

#Obtain Predictions Manually
pred <- predict(boost_final_fit, 
                new_data = test_baked, 
                type = "prob")

pred = pred$.pred_Yes
truth <- test_baked$emig
cat("The final score:","\n") 
auc(pred, truth)
