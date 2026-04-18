# ============================================
# COMPLETE MACHINE LEARNING PRACTICAL
# WITHOUT XGBoost - Using Sklearn Gradient Boosting
# Topic: From Linear Assumptions to Ensemble Methods
# Presenters: Muhammad Usman Amin & Mohsin Ali
# Professor: Dr. Allah Ditta
# ============================================

# Cell 1: Import all libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("✅ All libraries imported successfully!")
print("(Using sklearn's Gradient Boosting - No XGBoost needed)")

# ============================================

# Cell 2: Create a synthetic dataset (Student Performance)
np.random.seed(42)
n_students = 500

# Features (inputs)
study_hours = np.random.uniform(0, 10, n_students)
prev_score = np.random.uniform(40, 100, n_students)
attendance = np.random.uniform(50, 100, n_students)

# Create target (pass/fail) based on rules
prob_pass = 1 / (1 + np.exp(-(0.5*(study_hours-5) + 0.03*(prev_score-70) + 0.05*(attendance-70))))
pass_fail = (prob_pass > 0.5).astype(int)

# Create DataFrame
df = pd.DataFrame({
    'Study_Hours': study_hours,
    'Previous_Score': prev_score,
    'Attendance_%': attendance,
    'Pass': pass_fail
})

print("📊 Dataset created with 500 students")
print(df.head())
print(f"\nPass rate: {df['Pass'].mean()*100:.1f}%")

# ============================================

# Cell 3: Exploratory Data Analysis (EDA)
print("\n" + "="*50)
print("EXPLORATORY DATA ANALYSIS")
print("="*50)

print(f"Missing values:\n{df.isnull().sum()}")
print(f"\nStatistical Summary:\n{df.describe()}")

# Visualizations
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Pass vs Study Hours
axes[0].scatter(df[df['Pass']==1]['Study_Hours'], 
                df[df['Pass']==1]['Previous_Score'], 
                color='green', alpha=0.6, label='Pass')
axes[0].scatter(df[df['Pass']==0]['Study_Hours'], 
                df[df['Pass']==0]['Previous_Score'], 
                color='red', alpha=0.6, label='Fail')
axes[0].set_xlabel('Study Hours')
axes[0].set_ylabel('Previous Score')
axes[0].set_title('Pass vs Fail Pattern')
axes[0].legend()

# Distribution of Study Hours
axes[1].hist(df[df['Pass']==1]['Study_Hours'], bins=15, alpha=0.7, color='green', label='Pass')
axes[1].hist(df[df['Pass']==0]['Study_Hours'], bins=15, alpha=0.7, color='red', label='Fail')
axes[1].set_xlabel('Study Hours')
axes[1].set_ylabel('Number of Students')
axes[1].set_title('Study Hours Distribution')
axes[1].legend()

# Correlation heatmap
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=axes[2])
axes[2].set_title('Feature Correlations')

plt.tight_layout()
plt.show()

print("📈 EDA complete!")

# ============================================

# Cell 4: LINEAR REGRESSION DEMONSTRATION
print("\n" + "="*50)
print("PART I: LINEAR REGRESSION")
print("="*50)

X_lr = df[['Study_Hours']]
y_lr = df['Previous_Score']

X_train_lr, X_test_lr, y_train_lr, y_test_lr = train_test_split(X_lr, y_lr, test_size=0.2, random_state=42)

lr_model = LinearRegression()
lr_model.fit(X_train_lr, y_train_lr)
y_pred_lr = lr_model.predict(X_test_lr)

mse = mean_squared_error(y_test_lr, y_pred_lr)
print(f"Linear Regression: Predict Previous Score from Study Hours")
print(f"Equation: Previous_Score = {lr_model.coef_[0]:.2f} × Study_Hours + {lr_model.intercept_:.2f}")
print(f"Mean Squared Error: {mse:.2f}")

plt.figure(figsize=(8,5))
plt.scatter(X_test_lr, y_test_lr, color='blue', alpha=0.5, label='Actual')
plt.plot(X_test_lr, y_pred_lr, color='red', linewidth=2, label='Prediction Line')
plt.xlabel('Study Hours')
plt.ylabel('Previous Score')
plt.title('Linear Regression: Study Hours → Previous Score')
plt.legend()
plt.show()

print("📌 Linear Regression assumes a straight line relationship")

# ============================================

# Cell 5: LOGISTIC REGRESSION
print("\n" + "="*50)
print("PART II: LOGISTIC REGRESSION")
print("="*50)

X = df[['Study_Hours', 'Previous_Score', 'Attendance_%']]
y = df['Pass']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)

y_pred_log = log_reg.predict(X_test)
y_prob_log = log_reg.predict_proba(X_test)[:, 1]

acc_log = accuracy_score(y_test, y_pred_log)
print(f"Logistic Regression Accuracy: {acc_log*100:.2f}%")
print(f"\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_log))
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_log, target_names=['Fail', 'Pass']))

print("\n📌 Probability Interpretation (first 5 test samples):")
for i in range(5):
    prob = y_prob_log[i]
    pred_class = "PASS" if prob > 0.5 else "FAIL"
    actual = "PASS" if y_test.iloc[i] == 1 else "FAIL"
    print(f"Student {i+1}: Probability to pass = {prob:.2f} → Predicted {pred_class} (Actual {actual})")

# ============================================

# Cell 6: GRADIENT BOOSTING (Ensemble Method) - No XGBoost required!
print("\n" + "="*50)
print("PART III: GRADIENT BOOSTING (Ensemble Method)")
print("="*50)

# Using sklearn's GradientBoostingClassifier (already in Anaconda)
gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gb_model.fit(X_train, y_train)

y_pred_gb = gb_model.predict(X_test)
y_prob_gb = gb_model.predict_proba(X_test)[:, 1]

acc_gb = accuracy_score(y_test, y_pred_gb)
print(f"Gradient Boosting Accuracy: {acc_gb*100:.2f}%")
print(f"\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_gb))
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_gb, target_names=['Fail', 'Pass']))

# Feature importance
feature_importance = gb_model.feature_importances_
plt.figure(figsize=(8,5))
plt.barh(X.columns, feature_importance, color='skyblue')
plt.xlabel('Importance Score')
plt.title('Gradient Boosting: Which Features Matter Most?')
plt.show()

print("📌 Gradient Boosting tells us the most important factors for passing!")

# ============================================

# Cell 7: MODEL COMPARISON
print("\n" + "="*50)
print("PART IV: MODEL COMPARISON")
print("="*50)

models = ['Logistic Regression', 'Gradient Boosting']
accuracies = [acc_log*100, acc_gb*100]

plt.figure(figsize=(8,5))
bars = plt.bar(models, accuracies, color=['orange', 'green'])
plt.ylim(0, 100)
plt.ylabel('Accuracy (%)')
plt.title('Model Performance Comparison')
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{acc:.1f}%', ha='center')

plt.show()

print(f"\n📊 Final Results:")
print(f"Logistic Regression: {acc_log*100:.2f}%")
print(f"Gradient Boosting: {acc_gb*100:.2f}%")
print(f"\n✅ Winner: Gradient Boosting (learns from mistakes of previous models)")

# ============================================

# Cell 8: REAL-WORLD IMPLICATION
print("\n" + "="*50)
print("REAL-WORLD IMPLICATION")
print("="*50)

print("""
🏫 How can a school use this?

1. Early Warning System:
   - Input: Student's study hours, previous scores, attendance
   - Output: Probability of passing
   - If probability < 50% → Teacher intervenes early

2. Which Factor to Improve?
   - From Gradient Boosting feature importance chart
   - School can focus on the most important factor

3. Compare Models:
   - Logistic Regression: Simple, easy to explain
   - Gradient Boosting: More accurate, learns from mistakes

💡 Action Items for School:
   → Track study hours and attendance
   → Use Ensemble method for accurate predictions
   → Help students before they fail

🔧 Note: This code uses sklearn's Gradient Boosting (no XGBoost installation needed!)
""")

print("="*50)
print("🎯 Practical completed successfully!")
print("Presented by: Muhammad Usman Amin & Mohsin Ali")
print("Under guidance of: Dr. Allah Ditta")
print("="*50)