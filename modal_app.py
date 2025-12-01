"""Modal deployment for Flower federated learning app."""

import modal

# Create Modal app
app = modal.App("flower-dementia-fl")

# Define the container image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "flwr[simulation]>=1.23.0",
        "flwr-datasets[vision]>=0.5.0",
        "scikit-learn>=1.6.1",
        "pandas",
        "numpy",
        "joblib",
    )
    .add_local_dir("dementia", remote_path="/root/dementia")
)

# Create persistent volume for model artifacts
volume = modal.Volume.from_name("flower-models", create_if_missing=True)

@app.function(
    image=image,
    volumes={"/models": volume},
    cpu=4.0,
    memory=8192,
    timeout=3600,
)
def run_flower_simulation(num_rounds: int = 3, penalty: str = "l2", local_epochs: int = 1):
    """Run Flower federated learning simulation."""
    import os
    import sys
    
    # Add dementia parent directory to Python path
    sys.path.insert(0, "/root/dementia")
    
    # Change to dementia/dementia directory for relative path resolution  
    os.chdir("/root/dementia/dementia")
    
    # Import after path setup
    from flwr.serverapp import ServerApp
    from flwr.simulation import run_simulation
    from dementia.server_app import app as server_app
    from dementia.client_app import app as client_app
    
    # Run simulation
    print(f"Starting Flower simulation: rounds={num_rounds}, penalty={penalty}, local_epochs={local_epochs}")
    
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=10,
        backend_config={
            "client_resources": {"num_cpus": 1, "num_gpus": 0.0}
        },
        run_config={
            "num-server-rounds": num_rounds,
            "penalty": penalty,
            "local-epochs": local_epochs,
        }
    )
    
    # Save model to persistent volume
    import shutil
    if os.path.exists("logreg_model.pkl"):
        shutil.copy("logreg_model.pkl", "/models/logreg_model.pkl")
        volume.commit()
        print("✅ Model saved to persistent volume at /models/logreg_model.pkl")
    
    return {"status": "completed", "rounds": num_rounds}


@app.function(
    image=image,
    volumes={"/models": volume},
    cpu=2.0,
    memory=4096,
)
def evaluate_model():
    """Load and evaluate the trained model."""
    import os
    import sys
    import joblib
    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report
    
    sys.path.insert(0, "/root/dementia")
    os.chdir("/root/dementia/dementia")
    
    from dementia.task import load_partition
    
    # Load model from volume
    model_path = "/models/logreg_model.pkl"
    if not os.path.exists(model_path):
        return {"error": "Model not found. Run training first."}
    
    model = joblib.load(model_path)
    
    # Load test data (partition 0 for evaluation)
    X, y = load_partition(partition_id=0, num_partitions=10)
    X_test = X[int(0.8 * len(X)):]
    y_test = y[int(0.8 * len(y)):]
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    print(f"✅ Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return {
        "accuracy": accuracy,
        "classification_report": report,
        "num_test_samples": len(y_test)
    }


@app.local_entrypoint()
def main(
    num_rounds: int = 3,
    penalty: str = "l2",
    local_epochs: int = 1,
    evaluate: bool = True
):
    """
    Main entrypoint for Modal deployment.
    
    Usage:
        modal run modal_app.py --num-rounds 5 --penalty l1 --local-epochs 3
    """
    print("🚀 Starting Flower Federated Learning on Modal")
    
    # Run training
    result = run_flower_simulation.remote(num_rounds, penalty, local_epochs)
    print(f"\n✅ Training completed: {result}")
    
    # Optionally evaluate
    if evaluate:
        print("\n📊 Evaluating model...")
        eval_result = evaluate_model.remote()
        print(f"\n✅ Evaluation results: {eval_result}")
    
    print("\n🎉 Deployment completed successfully!")
