import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

titanic=pd.read_csv('Titanic Dataset.csv')
print(titanic.head())
print(titanic.shape)
print(titanic.isnull().sum())

sns.heatmap(titanic.isnull(),cmap='spring')
plt.show()

print(titanic.head())

titanic.drop("Cabin",axis=1,inplace=True)
print(titanic.head())

titanic.dropna(inplace=True)

sns.heatmap(titanic.isnull(),cbar=False)
plt.show()

print(titanic.isnull().sum())

pd.get_dummies(titanic['Gender']).head()

sex=pd.get_dummies(titanic['Gender'],drop_first=True)

print(sex.head(4))

pd.get_dummies(titanic['Embarked']).head(4)

arked=pd.get_dummies(titanic['Embarked'],drop_first=True)

pclass=pd.get_dummies(titanic['Pclass'],drop_first=True)

print(pclass.head(4))

titanic=pd.concat([titanic,sex  ,arked,pclass],axis=1)

print(titanic.head())