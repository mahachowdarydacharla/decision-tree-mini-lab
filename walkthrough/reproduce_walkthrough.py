"""Standalone reproduction of the classification-tree walkthrough pattern.
Uses the supplied built-in Wine inputs because no Sheet 3 file/sample table was attached.
"""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.25, random_state=42, stratify=wine.target)
model = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print('Walkthrough reproduction: Gini classification tree')
print('Training accuracy:', round(accuracy_score(y_train, model.predict(X_train)), 4))
print('Test accuracy:', round(accuracy_score(y_test, pred), 4))
print('Confusion matrix:\n', confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=wine.target_names, zero_division=0))
print('Tree rules:\n', export_text(model, feature_names=list(wine.feature_names)))
