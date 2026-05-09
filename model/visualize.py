import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('dataset/interview_data.csv')
print("Dataset Shape:", df.shape)
print(df.head())

# Chart 1 - Selected vs Rejected
plt.figure(figsize=(6,4))
sns.countplot(x='selected', data=df, palette='Set2')
plt.title('Selected vs Rejected Candidates')
plt.xlabel('0 = Rejected | 1 = Selected')
plt.savefig('chart1_selection.png')
plt.show()
print("Chart 1 saved!")

# Chart 2 - GPA vs Selection
plt.figure(figsize=(6,4))
sns.boxplot(x='selected', y='gpa', data=df, palette='Set3')
plt.title('GPA vs Selection')
plt.savefig('chart2_gpa.png')
plt.show()
print("Chart 2 saved!")

# Chart 3 - Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Heatmap')
plt.savefig('chart3_heatmap.png')
plt.show()
print("Chart 3 saved!")

# Chart 4 - Model Accuracy
plt.figure(figsize=(8,5))
models = ['Logistic Regression', 'Random Forest', 'Gradient Boosting']
accuracy = [0.90, 0.96, 1.00]
sns.barplot(x=models, y=accuracy, palette='Blues_d')
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.ylim(0.8, 1.05)
for i, v in enumerate(accuracy):
    plt.text(i, v + 0.01, f'{v*100:.0f}%', ha='center', fontweight='bold')
plt.savefig('chart4_accuracy.png')
plt.show()
print("Chart 4 saved!")

print("\nAll charts saved!")