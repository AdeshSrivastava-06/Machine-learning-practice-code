# Saving and loading a trained model with joblib.
# Goal: train a model once, save it to a file, and load it later to make
# predictions without training again, for example inside a web API.
# The script shows:
#   1. Saving the whole pipeline, and why saving only the classifier is a mistake
#   2. Checking that the loaded model gives exactly the same predictions
#   3. The effect of compression on file size and loading time
#   4. Saving extra information (library version, feature names) with the model


import os
import time
import joblib
import sklearn
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SAVE_FOLDER = "saved_models"
os.makedirs(SAVE_FOLDER, exist_ok=True)

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

def size_kb(path):
    return os.path.getsize(path) / 1024

# 1. Pipeline versus classifier only    
pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X_train, y_train)
classifier_only = pipeline[-1]

pipeline_path = os.path.join(SAVE_FOLDER, "logistic_pipeline.joblib")
classifier_path = os.path.join(SAVE_FOLDER, "logistic_classifier_only.joblib")
joblib.dump(pipeline, pipeline_path)
joblib.dump(classifier_only, classifier_path)

loaded_pipeline = joblib.load(pipeline_path)
loaded_classifier = joblib.load(classifier_path)

print("1. Pipeline versus classifier only (test accuracy on raw features)")
print(f"Loaded pipeline:        {loaded_pipeline.score(X_test, y_test):.4f}")
print(f"Loaded classifier only: {loaded_classifier.score(X_test.to_numpy(), y_test):.4f}")
print(f"Always guessing the most common class would give {y_test.value_counts(normalize=True).max():.4f}.")
print("The classifier alone was trained on scaled data, so it gives wrong answers on raw")
print("features. The saved pipeline contains the scaler and works correctly.")
print()

# 2. Check that the loaded model is identical 
same = np.array_equal(pipeline.predict(X_test), loaded_pipeline.predict(X_test))
same_proba = np.allclose(pipeline.predict_proba(X_test), loaded_pipeline.predict_proba(X_test))
print("2. Loaded pipeline gives the same predictions:", same, " same probabilities:", same_proba)
print()

# 3. Compression 
forest = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=42))
forest.fit(X_train, y_train)

print("3. Compression with a larger model (Random Forest, 300 trees)")
print(f"{'compress':>9s} {'Size (KB)':>10s} {'Save (s)':>9s} {'Load (s)':>9s}")
sizes = {}
for level in [0, 3, 9]:
    path = os.path.join(SAVE_FOLDER, f"forest_compress{level}.joblib")
    start = time.time()
    joblib.dump(forest, path, compress=level)
    save_time = time.time() - start
    start = time.time()
    joblib.load(path)
    load_time = time.time() - start
    sizes[level] = size_kb(path)
    print(f"{level:9d} {sizes[level]:10.0f} {save_time:9.2f} {load_time:9.2f}")
print()

# 4. Save extra information with the model 
bundle = {
    "model": pipeline,
    "feature_names": list(X.columns),
    "sklearn_version": sklearn.__version__,
    "test_accuracy": float(pipeline.score(X_test, y_test)),
}
bundle_path = os.path.join(SAVE_FOLDER, "model_bundle.joblib")
joblib.dump(bundle, bundle_path)

loaded = joblib.load(bundle_path)
print("4. Information saved with the model")
print("scikit-learn version when saved:", loaded["sklearn_version"], " installed now:", sklearn.__version__)
print("Number of features expected:", len(loaded["feature_names"]))

def predict_one(bundle, row):
    # What a web API would do: take one row of feature values and return the answer
    frame = row.to_frame().T[bundle["feature_names"]]
    label = int(bundle["model"].predict(frame)[0])
    probability = float(bundle["model"].predict_proba(frame)[0, label])
    return data.target_names[label], probability

name, probability = predict_one(loaded, X_test.iloc[0])
print(f"Prediction for one new patient: {name} (probability {probability:.3f}), true label: {data.target_names[y_test.iloc[0]]}")

# Summary
print()
print("Summary:")
print("Always save the whole pipeline, so that scaling and encoding are applied in the same way.")
print(f"Compression level 3 reduced the forest file from {sizes[0]:.0f} KB to {sizes[3]:.0f} KB.")
print("A model should be loaded with the same scikit-learn version that saved it,")
print("which is why the version is stored with it.")
print(f"The files are in the folder '{SAVE_FOLDER}'. Add it to .gitignore, so that model files are not pushed to GitHub.")
