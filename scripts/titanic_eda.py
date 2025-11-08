
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")


url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print(" First 5 rows:")
print(df.head())
print("\n Basic Info:")
print(df.info())

print("\n Missing Values:")
print(df.isnull().sum())
# Fill missing Age with mean
df['Age'].fillna(df['Age'].mean(), inplace=True)

# Fill missing Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin column (too many missing)
df.drop(columns=['Cabin'], inplace=True)

print("\nAfter Cleaning Missing Values:")
print(df.isnull().sum())

#  Distribution of survivors
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.xlabel('Survived (1 = Yes, 0 = No)')
plt.ylabel('Number of Passengers')
plt.savefig("outputs/survival_count.png")
plt.show()

#  Survival by Gender
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title('Survival by Gender')
plt.savefig("outputs/survival_by_gender.png")
plt.show()

#  Survival by Passenger Class
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title('Survival by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Count')
plt.savefig("outputs/survival_by_class.png")
plt.show()

#  Age Distribution
plt.figure(figsize=(8, 5))
plt.hist(df['Age'], bins=20, edgecolor='black')
plt.title('Age Distribution of Passengers')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.savefig("outputs/age_distribution.png")
plt.show()

#  Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Between Numeric Variables')
plt.savefig("outputs/heatmap.png")
plt.show()

# Create age categories
bins = [0, 12, 18, 60, 80]
labels = ['Child', 'Teen', 'Adult', 'Senior']
df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)

# Plot survival by age group
plt.figure(figsize=(7, 5))
sns.countplot(x='AgeGroup', hue='Survived', data=df)
plt.title('Survival by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Number of Passengers')
plt.savefig("outputs/survival_by_agegroup.png")
plt.show()

# Calculate survival rates
survival_by_age = df.groupby('AgeGroup')['Survived'].mean().reset_index()
print("\n Survival Rate by Age Group:")
print(survival_by_age)

print("\n Key Insights:")
print("""
1. Most passengers did not survive (Survival rate < 40%).
2. Females had a much higher survival rate than males.
3. Passengers in 1st class were more likely to survive.
4. Age distribution shows most passengers were between 20–40 years old.
5. Children had the highest survival rate compared to adults and seniors.
""")
