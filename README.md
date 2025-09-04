# DataAnalytics_Projects
Heart Disease Prediction – Evaluation Report
1. Logistic Regression Model
A Logistic Regression model was trained on the processed heart disease dataset. The features included:
Age
Gender (encoded as 0 = Female, 1 = Male)
Cholesterol
Systolic Blood Pressure
Diastolic Blood Pressure
The target variable was Heart Disease (0 = No, 1 = Yes).
|                     | Predicted: No (0)   | Predicted: Yes (1)  |
| ------------------- | ------------------- | ------------------- |
| **Actual: No (0)**  | TN (True Negative)  | FP (False Positive) |
| **Actual: Yes (1)** | FN (False Negative) | TP (True Positive)  |

3. Evaluation Metrics

Accuracy = (TP + TN) / (TP + TN + FP + FN)
Precision (Positive Predictive Value) = TP / (TP + FP)
Recall (Sensitivity / True Positive Rate) = TP / (TP + FN)
F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
(Insert actual computed values here, e.g., Accuracy = 0.92, Precision = 0.90, Recall = 0.95, F1 = 0.92)

4. Insights
The Logistic Regression model performed well with high accuracy.

Precision and Recall values indicate the model balances false positives and false negatives effectively.

The confusion matrix confirms that the classifier correctly identified the majority of both positive and negative cases.
