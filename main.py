from src.utils import create_project_structure
from src.data_preprocessing import load_and_clean_data
from src.eda import perform_eda
from src.model import run_elbow_method, train_kmeans
from src.evaluation import evaluate_model

def main():
    print("🚀 Running Mall Customer Segmentation Pipeline...\n")
    
    # Step 0: Folders setup
    create_project_structure()
    
    # Step 1: Preprocessing & Scaling
    csv_path = 'data/Mall_Customers.csv'
    df, X_scaled = load_and_clean_data(csv_path)
    
    # Step 2: Perform EDA (Saves plots to images/)
    perform_eda(df)
    
    # Step 3: Run Elbow Method plot
    run_elbow_method(X_scaled)
    
    # Step 4: Final KMeans Training (Standard K=5 as verified by elbow)
    model, cluster_labels = train_kmeans(X_scaled, df, n_clusters=5)
    
    # Step 5: Model Performance Evaluation
    evaluate_model(X_scaled, cluster_labels, model)
    
    print("\n🎉 Pipeline executed successfully! Check your 'images/' and 'models/' folders.")

if __name__ == "__main__":
    main()