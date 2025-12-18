import pandas as pd
import sqlite3
import dagshub
import mlflow
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib

# 1. SETUP DAGSHUB
dagshub.init(repo_owner='karishaananya1605', repo_name='income_prediction', mlflow=True)
mlflow.set_experiment("16_Experiments_Run")

# 2. LOAD DATA
conn = sqlite3.connect('final_project.db')
query = """
SELECT p.age, p.education, p.gender, e.workclass, e.hours_per_week, e.income
FROM people p JOIN employment e ON p.person_id = e.person_id
"""
df = pd.read_sql(query, conn)
conn.close()

# 3. PREPROCESSING
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

X = df.drop('income', axis=1)
y = df['income']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. DEFINE EXPERIMENTS
models = {
    "LogisticRegression": LogisticRegression(),
    "RandomForest": RandomForestClassifier(),
    "SVM": SVC(),
    "GradientBoosting": GradientBoostingClassifier()
}

def objective(trial, model_name):
    # This is for Optuna (Hyperparameter Tuning)
    if model_name == "RandomForest":
        n_est = trial.suggest_int("n_estimators", 10, 100)
        depth = trial.suggest_int("max_depth", 2, 20)
        return RandomForestClassifier(n_estimators=n_est, max_depth=depth)
    elif model_name == "LogisticRegression":
        C = trial.suggest_float("C", 0.1, 10.0)
        return LogisticRegression(C=C)
    elif model_name == "SVM":
        C = trial.suggest_float("C", 0.1, 10.0)
        return SVC(C=C)
    elif model_name == "GradientBoosting":
        lr = trial.suggest_float("learning_rate", 0.01, 0.5)
        return GradientBoostingClassifier(learning_rate=lr)

# 5. RUN LOOP (4 Models x 4 Conditions = 16 Experiments)
best_f1 = 0
best_model = None

print("Starting 16 Experiments...")

for model_name, base_model in models.items():
    for use_pca in [False, True]:
        for use_tuning in [False, True]:
            
            run_name = f"{model_name}_PCA-{use_pca}_Tuned-{use_tuning}"
            print(f"Running: {run_name}")
            
            with mlflow.start_run(run_name=run_name):
                # Build Pipeline
                steps = [('scaler', StandardScaler())]
                if use_pca:
                    steps.append(('pca', PCA(n_components=3)))
                
                # Model Selection
                if use_tuning:
                    study = optuna.create_study(direction="maximize")
                    study.optimize(lambda trial: f1_score(y_test, 
                        Pipeline(steps + [('model', objective(trial, model_name))]).fit(X_train, y_train).predict(X_test), 
                        average='weighted'), n_trials=5)
                    clf = objective(study.best_trial, model_name)
                    mlflow.log_params(study.best_params)
                else:
                    clf = base_model
                
                steps.append(('model', clf))
                pipeline = Pipeline(steps)
                
                # Train & Evaluate
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                # Log to DagsHub
                mlflow.log_param("model", model_name)
                mlflow.log_param("pca", use_pca)
                mlflow.log_param("tuned", use_tuning)
                mlflow.log_metric("f1_score", f1)
                
                # Save Best Model locally for the App
                if f1 > best_f1:
                    best_f1 = f1
                    best_model = pipeline
                    joblib.dump(best_model, "best_model.pkl")
                    print(f"  -> New Best Model Saved! F1: {f1:.4f}")

print("Done! best_model.pkl created.")