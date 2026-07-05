import os
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

def perform_eda(df):
    """Saare EDA plots images/ folder me save karta hai."""
    os.makedirs('images', exist_ok=True)
    
    # 1. Missing Values Heatmap
    plt.figure(figsize=(6, 4))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
    plt.title('Missing Values Heatmap')
    plt.tight_layout()
    plt.savefig('images/missing_values.png')
    plt.close()
    
    # 2. Correlation Heatmap (Numeric Columns only)
    plt.figure(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('images/correlation_heatmap.png')
    plt.close()
    
    # 3. Age Distribution Histogram
    plt.figure(figsize=(6, 4))
    sns.histplot(df['Age'], bins=20, kde=True, color='skyblue')
    plt.title('Age Distribution')
    plt.tight_layout()
    plt.savefig('images/age_distribution.png')
    plt.close()
    
    # 4. Annual Income Distribution Histogram
    plt.figure(figsize=(6, 4))
    sns.histplot(df['Annual Income (k$)'], bins=20, kde=True, color='green')
    plt.title('Annual Income Distribution')
    plt.tight_layout()
    plt.savefig('images/annual_income_distribution.png')
    plt.close()
    
    # 5. Spending Score Distribution Histogram
    plt.figure(figsize=(6, 4))
    sns.histplot(df['Spending Score (1-100)'], bins=20, kde=True, color='orange')
    plt.title('Spending Score Distribution')
    plt.tight_layout()
    plt.savefig('images/spending_score_distribution.png')
    plt.close()
    
    # 6. Pairplot (Drop CustomerID)
    df_pair = df.drop('CustomerID', axis=1, errors='ignore')
    pair_plot = sns.pairplot(df_pair, hue='Gender')
    pair_plot.savefig('images/pairplot.png')
    plt.close()
    
    print("✅ Saare EDA Plots 'images/' folder me save ho gaye hain!")