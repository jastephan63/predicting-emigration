rm(list=ls())

############################################################
#Methods IV Final Project Training Code (Kyzym and Stephan)#
############################################################

#Set your working directory here

#Load Packages
library(pacman)
p_load(Hmisc, mice, kernlab, MASS, rsample, mi, purrr,compareDF, glmnet, Matrix,
       doParallel, tidymodels, ranger, xgboost, caret, varhandle, missForest, plyr,
       rmarkdown, parallelly, ROCR, fastDummies, imputeMissings, janitor, showtext, curl)

#Load Training Data
load("data/AB4x_train.Rdata")

#Random Forest Imputation
set.seed(69)
train <- train %>% select(-c(q1001c, q1, q2))
trainn_miss <- missForest(train)
train <- trainn_miss$ximp %>% as.data.frame()

#Re-code Aid Variables
train_recode <- train %>%
  mutate_at(c("aid5a", "aid5b", "aid5c", "aid5d", "aid5e"), recode,
            "Agree very strongly with statement 1" = "1",
            "Agree with statement 1" = "1",
            "Agree very strongly with statement 2" = "2",
            "Agree with statement 2" = "2",
            "Agree with neither (Do not read)" = "3")

#Run Gradient Boosted Trees Model
set.seed(69)
recipe_boost <- 
  recipe(emig ~ ., data = train_recode) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>% 
  step_normalize(all_predictors()) %>%
  step_corr(all_predictors(), 
            threshold = 0.9) %>% prep()

folds <- vfold_cv(train_recode, v = 5)

boost_model <-
  boost_tree(
    trees = 500,
    tree_depth = tune(), 
    learn_rate = tune(),
    min_n = tune()) %>%
  set_engine("xgboost") %>%
  set_mode("classification")

boost_wf <-
  workflow() %>%
  add_model(boost_model) %>%
  add_recipe(recipe_boost)

cls <- makePSOCKcluster(parallelly::availableCores()-2)
registerDoParallel(cls)

boost_tuned <- boost_wf %>%
  tune_grid(resamples = folds,
            metrics = yardstick::metric_set(roc_auc),
            grid = expand_grid(min_n = c(10,25,50,100),
                               tree_depth = c(1,3,5), 
                               learn_rate = c(0.005,0.01,0.02,0.05))) 

stopCluster(cls)

boost_tuned %>% show_best("roc_auc", n = 20)

boost_best <- 
  boost_tuned %>% 
  select_best("roc_auc")

boost_final <- 
  boost_model %>%
  finalize_model(boost_best)

train_baked <- 
  bake(recipe_boost,  
       new_data = train_recode)

#Fit Final Model on Training Data
boost_final_fit <- 
  boost_final %>%
  fit(formula = emig ~ ., 
      data = train_baked)

train_pred <- predict(boost_final_fit, 
                      new_data = train_baked, 
                      type = "prob") %>%
  bind_cols(train_baked)

#In-Sample AUC 0.862
boost_auc_train <- train_pred %>%
  yardstick::roc_auc(emig, .pred_Yes)
knitr::kable(boost_auc_train)

#Save Final Model 
save(boost_final_fit, file = "final_model.Rdata")





