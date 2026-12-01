install.packages("glmnet")
install.packages("pROC")
install.packages("tidyverse")
library(glmnet)
library(pROC)
library(tidyverse)

data <- read.csv("C:/Users/HP/Desktop/BankChurners.csv")
View(data)
colnames(data)
# Change the response variable to binary.
data$Attrition_Flag <- ifelse(data$Attrition_Flag == "Attrited Customer", 1, 0)
# Remove irrelative columns
data <- subset(data, select = -c(
  CLIENTNUM,
  Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1,
  Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2))
# Clean the columns name
names(data) <- make.names(names(data))

#Divide the training set and the test set
set.seed(123)
n <- nrow(data)
train_index <- sample(1:n, size = 0.7 * n)
train_data <- data[train_index, ]
test_data <- data[-train_index, ]
colnames(train_data)

#Convert character variables to dummy variables
x_train <- model.matrix(Attrition_Flag ~ ., data = train_data)[, -1]
y_train <- train_data$Attrition_Flag
x_test <- model.matrix(Attrition_Flag ~ ., data = test_data)[, -1]
y_test <- test_data$Attrition_Flag

#Lasso regression to select feature
lasso_cv <- cv.glmnet(x_train, y_train, family = "binomial", alpha = 1)
plot(lasso_cv)
lambda_1se <- lasso_cv$lambda.1se    
cat("Lambda (1se):", lambda_1se, "\n")
coef_matrix <- coef(lasso_cv, s = "lambda.1se")
selected_vars <- rownames(coef_matrix)[which(coef_matrix != 0)]
selected_vars <- selected_vars[selected_vars != "(Intercept)"]
print("Lasso selected features：")
print(selected_vars)

##The logistic regression of training set by using new features
# Clean name
colnames(x_train) <- make.names(colnames(x_train))
selected_vars_clean <- make.names(selected_vars)
# Select the filtered variable columns
x_train_selected <- x_train[, selected_vars_clean]
# Create new training set
train_selected <- data.frame(Attrition_Flag = y_train, x_train_selected)
formula_str <- paste("Attrition_Flag ~", paste(paste0("`", selected_vars_clean, "`"), collapse = " + "))
# Fit model
logit_model <- glm(as.formula(formula_str), data = train_selected, family = binomial)
summary(logit_model)
odds_ratios <- exp(coef(logit_model))
print(odds_ratios)

##Use the trained logistic regression model on the test set
colnames(x_test) <- make.names(colnames(x_test))
selected_vars_clean <- make.names(selected_vars)
x_test_selected <- x_test[, selected_vars_clean]
test_selected <- data.frame(Attrition_Flag = y_test, x_test_selected)
# Predict churn probabilities using logistic regression
test_probs <- predict(logit_model, newdata = test_selected, type = "response")
roc_test <- roc(test_selected$Attrition_Flag, test_probs)
auc_test <- auc(roc_test)
print(paste("Test Set AUC =", round(auc_test, 4)))
plot(roc_test, col = "red", main = "Test Set ROC Curve")
abline(a = 0, b = 1, lty = 2, col = "gray")
# Convert predicted probabilities to binary class (0 or 1)
test_preds <- ifelse(test_probs > 0.5, 1, 0)
# Build confusion matrix
conf_mat <- table(Predicted = test_preds, Actual = y_test)
print("Confusion Matrix:")
print(conf_mat)
# Calculate accuracy, recall, precision, and F1 score
TP <- conf_mat["1", "1"]
TN <- conf_mat["0", "0"]
FP <- conf_mat["1", "0"]
FN <- conf_mat["0", "1"]
accuracy <- (TP + TN) / sum(conf_mat)
recall <- TP / (TP + FN)
precision <- TP / (TP + FP)
f1_score <- 2 * precision * recall / (precision + recall)
cat("Accuracy:", round(accuracy, 4), "\n")
cat("Recall:", round(recall, 4), "\n")
cat("Precision:", round(precision, 4), "\n")
cat("F1 Score:", round(f1_score, 4), "\n")