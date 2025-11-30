# Checkpoint - Détection de fraude avec un arbre de décision

# Problème : Classification
# Scénario : Déterminer si une transaction est frauduleuse ou non
# Justification :
#   - La variable cible "Fraude" vaut 0 (non frauduleux) ou 1 (frauduleux)
#   - On est donc dans un problème de classification binaire
# Algorithme choisi : DecisionTreeClassifier

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# 1. Création des données (jeu de données synthétique)
data = {
    "Montant": [5000, 20000, 120000, 3000, 80000, 150000, 6000, 90000],
    "Anciennete_client": [5, 1, 8, 0, 7, 10, 2, 9],   # en années
    "Tentatives": [0, 2, 1, 3, 1, 0, 2, 1],           # nb de tentatives de paiement
    "Fraude": [0, 1, 0, 1, 0, 0, 1, 0]               # 1 = fraude, 0 = normal
}
df = pd.DataFrame(data)

# 2. Séparation features (X) / label (y)
X = df[["Montant", "Anciennete_client", "Tentatives"]]  # variables explicatives
y = df["Fraude"]                                        # variable cible

# 3. Séparation des données en train / test
#    75% pour l'entraînement, 25% pour le test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 4. Création et entraînement du modèle de classification
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# 5. Prédictions sur le jeu de test
y_pred = model.predict(X_test)

# 6. Évaluation du modèle avec des métriques pertinentes
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("=== Évaluation du modèle ===")
print(f"Précision (Accuracy) : {accuracy:.2f}")
print("\nMatrice de confusion :")
print(cm)
print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

# 7. Test sur une nouvelle transaction (cas pratique)
nouvelle = pd.DataFrame({
    "Montant": [95000],
    "Anciennete_client": [1],
    "Tentatives": [2]
})

resultat = model.predict(nouvelle)
proba = model.predict_proba(nouvelle)

print("\n=== Évaluation d'une nouvelle transaction ===")
print("Données de la transaction :")
print(nouvelle)
print("Probabilités [Non frauduleux, Frauduleux] :", proba[0])

if resultat[0] == 1:
    print("Verdict : Transaction POTENTIELLEMENT FRAUDULEUSE")
else:
    print("Verdict : Transaction NORMALE")

# 8. Visualisation de l'arbre de décision (diagramme)
plt.figure(figsize=(10, 6))
plot_tree(model, feature_names=X.columns, class_names=["Normal", "Fraude"], filled=True)
plt.title("Arbre de décision - Détection de fraude")

