import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

def run_elbow_method(X_scaled, max_k=11):
    """Elbow method plot save karta hai."""
    wcss = []
    for i in range(1, max_k):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
        
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k), wcss, marker='o', linestyle='--', color='purple')
    plt.title('Elbow Method')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('WCSS / Inertia')
    plt.tight_layout()
    plt.savefig('images/elbow_method.png')
    plt.close()
    print("✅ Elbow Plot 'images/elbow_method.png' par save ho gaya.")

def train_kmeans(X_scaled, df, n_clusters=5):
    """KMeans Model train karke clusters visualization plot save karta hai."""
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    # Original dataframe me cluster column add karna
    df['Cluster'] = cluster_labels
    
    # Model pickling / saving
    os.makedirs('models', exist_ok=True)
    with open('models/kmeans_model.pkl', 'wb') as f:
        pickle.dump(kmeans, f)
        
    # Final Cluster Plotting (Original scales par plot hoga)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', palette='Set1', data=df, s=100)
    plt.title(f'Final Customer Clusters (K={n_clusters})')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend(title='Clusters')
    plt.tight_layout()
    plt.savefig('images/final_clusters.png')
    plt.close()
    
    print(f"✅ KMeans Model Trained aur 'images/final_clusters.png' save ho gaya!")
    return kmeans, cluster_labels