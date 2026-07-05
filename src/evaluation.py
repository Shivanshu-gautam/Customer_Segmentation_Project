from sklearn.metrics import silhouette_score

def evaluate_model(X_scaled, cluster_labels, model):
    """Model Inertia aur Silhouette Score print aur log karta hai."""
    inertia = model.inertia_
    sil_score = silhouette_score(X_scaled, cluster_labels)
    
    print("\n--- MODEL EVALUATION METRICS ---")
    print(f"Inertia (WCSS): {inertia:.2f}")
    print(f"Silhouette Score: {sil_score:.4f}")
    
    # Silhouette metric report ke liye file me save kar rahe hain
    with open('images/silhouette_score.txt', 'w') as f:
        f.write(f"Inertia (WCSS): {inertia:.2f}\n")
        f.write(f"Silhouette Score: {sil_score:.4f}\n")
        
    return inertia, sil_score