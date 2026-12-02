#!/usr/bin/env python
# coding: utf-8

# # **AI POWERED HEALTHCARE DIAGNOSIS ASSISTANT**

# ## **Import Libraries**

# In[10]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)


# ## **LOAD DATASET**

# In[11]:


#import pandas as pd

data = {
    "Fever": [1,1,0,1,0,1,0,1,0,1,0,1,0],
    "Cough": [1,1,0,0,1,1,0,0,1,1,0,0,0],
    "Headache": [1,0,1,1,0,1,0,0,1,0,1,1,0],
    "Fatigue": [1,1,1,0,1,0,1,1,0,0,0,1,0],
    "BodyPain": [1,0,1,1,0,1,1,0,0,1,1,1,0],
    "Disease": [
        "Flu", "Cold", "Migraine", "Dengue", "Allergy",
        "Covid", "Stress", "Typhoid", "Sinusitis",
        "Pneumonia", "Migraine", "Dengue", "Healthy"
    ]
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# Save dataset into CSV
df.to_csv("dataset/symptoms.csv", index=False)

# Display dataset
print(df.head())

print("Dataset saved successfully!")


# In[15]:


import pandas as pd

data = {
    "Fever": [1,1,0,1,0,1,0,1,0,1,0,1,0],
    "Cough": [1,1,0,0,1,1,0,0,1,1,0,0,0],
    "Headache": [1,0,1,1,0,1,0,0,1,0,1,1,0],
    "Fatigue": [1,1,1,0,1,0,1,1,0,0,0,1,0],
    "BodyPain": [1,0,1,1,0,1,1,0,0,1,1,1,0],
    "Disease": [
        "Flu", "Cold", "Migraine", "Dengue", "Allergy",
        "Covid", "Stress", "Typhoid", "Sinusitis",
        "Pneumonia", "Migraine", "Dengue", "Healthy"
    ]
}

df = pd.DataFrame(data)

df.to_csv("dataset/symptoms.csv", index=False)

print("Dataset saved successfully!")
print(df.head())


# ## **EXPLORE DATASET**

# In[12]:


print("\nShape :", df.shape)

print("\nDisease Count:")
print(df["Disease"].value_counts())


# ## **FEATURES AND TARGET**

# In[4]:


X = df.drop("Disease", axis=1)
y = df["Disease"]


# ## **TRAIN TEST SPLIT**

# In[5]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("\nTraining Shape :", X_train.shape)
print("Testing Shape :", X_test.shape)


# ## **DECISION TREE MODEL**

# In[6]:


model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)


# ## **TRAIN MODEL**

# In[7]:


model.fit(X_train, y_train)


# ## **PREDICTION**

# In[8]:


y_pred = model.predict(X_test)

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nComparison")
print(comparison)


# ## **MODEL ACCURACY**

# In[9]:


accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy :", round(accuracy,2))


# ## **CLASSIFICATION MATRIX**

# In[10]:


print("\nClassification Report")
print(classification_report(y_test, y_pred, zero_division=0))


# ## **CONFUSION MATRIX**

# In[14]:


cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

fig, ax = plt.subplots(figsize=(10, 8))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(cmap="Blues", ax=ax, colorbar=True)

plt.xticks(rotation=45, ha="right")   # Rotate x-axis labels
plt.yticks(rotation=0)                # Keep y-axis labels horizontal
plt.title("Confusion Matrix")
plt.tight_layout()                    # Adjust spacing automatically
plt.show()


# ## **USER PREDICTION**

# In[13]:


print("\n===== AI Healthcare Diagnosis Assistant =====")
print("Enter 1 for YES and 0 for NO\n")

fever = int(input("Fever : "))
cough = int(input("Cough : "))
headache = int(input("Headache : "))
fatigue = int(input("Fatigue : "))
bodypain = int(input("Body Pain : "))

user = [[fever, cough, headache, fatigue, bodypain]]

prediction = model.predict(user)

print("\nPredicted Disease :", prediction[0])

advice = {
    "Flu":"Drink plenty of water and take proper rest.",
    "Cold":"Stay hydrated and get adequate sleep.",
    "Migraine":"Rest in a quiet place and consult a doctor if severe.",
    "Dengue":"Seek immediate medical attention.",
    "Allergy":"Avoid allergens and consult a doctor.",
    "Covid":"Isolate yourself and seek medical advice.",
    "Stress":"Practice meditation and maintain a healthy routine.",
    "Typhoid":"Consult a doctor and take prescribed medication.",
    "Sinusitis":"Steam inhalation and medical consultation are recommended.",
    "Pneumonia":"Seek immediate medical care.",
    "Healthy":"No major illness detected. Maintain a healthy lifestyle."
}

print("\nHealth Advice:")
print(advice[prediction[0]])

