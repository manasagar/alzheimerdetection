# Modal Deployment Guide

This guide shows how to deploy the Flower federated learning app on Modal.com.

## Prerequisites

1. **Install Modal CLI:**
   ```bash
   pip install modal
   ```

2. **Authenticate with Modal:**
   ```bash
   modal token new
   ```
   This will open your browser to authenticate with Modal.

## Deployment Steps

### 1. Install Dependencies
Install the project with Modal support:
```bash
pip install -e .
```

### 2. Deploy and Run on Modal

**Basic run (3 rounds, L2 penalty, 1 local epoch):**
```bash
modal run modal_app.py
```

**Custom configuration:**
```bash
modal run modal_app.py --num-rounds 5 --penalty l1 --local-epochs 3
```

**Skip evaluation:**
```bash
modal run modal_app.py --num-rounds 5 --evaluate False
```

### 3. Deploy as a Modal App (persistent)

To deploy the app for repeated use or API access:
```bash
modal deploy modal_app.py
```

After deployment, you can trigger runs via Modal's web dashboard or CLI.

## What Happens During Deployment

1. **Image Build:** Modal builds a container with Python 3.11 and all dependencies
2. **File Copy:** Copies `dementia/` code and CSV data into the container
3. **Simulation:** Runs Flower federated learning with 10 virtual SuperNodes
4. **Model Save:** Saves trained `logreg_model.pkl` to persistent Modal volume
5. **Evaluation:** (Optional) Evaluates model on test data and prints metrics

## Architecture

- **`run_flower_simulation()`**: Main training function (4 CPUs, 8GB RAM, 1hr timeout)
  - Runs Flower simulation with configurable rounds, penalty, and epochs
  - Saves final model to Modal's persistent volume
  
- **`evaluate_model()`**: Model evaluation function (2 CPUs, 4GB RAM)
  - Loads trained model from volume
  - Evaluates on test partition
  - Returns accuracy and classification report

- **Persistent Storage**: Modal Volume `flower-models` stores trained models across runs

## Costs & Resources

Default resource allocation:
- Training: 4 vCPUs, 8GB RAM (~$0.20/hour on Modal)
- Evaluation: 2 vCPUs, 4GB RAM (~$0.10/hour)
- Typical run time: 5-15 minutes for 3-5 rounds with 10 clients

## Troubleshooting

**Import errors:**
- Ensure all dependencies are in `modal_app.py` image definition
- Check that file paths match between local and container

**Model not found:**
- Run training before evaluation
- Check volume mounting at `/models`

**Memory errors:**
- Increase `memory` parameter in `@app.function()` decorator
- Reduce `num_supernodes` in simulation config

## Advanced Usage

### API Endpoint (Web Service)
Modify `modal_app.py` to add web endpoints:
```python
@app.function(image=image)
@modal.web_endpoint(method="POST")
def train_api(item: dict):
    result = run_flower_simulation.remote(
        num_rounds=item.get("rounds", 3),
        penalty=item.get("penalty", "l2")
    )
    return result
```

### Scheduled Training
Add scheduled runs:
```python
@app.function(schedule=modal.Cron("0 2 * * *"))  # Daily at 2 AM
def scheduled_training():
    return run_flower_simulation.remote(num_rounds=5)
```

## Resources

- [Modal Documentation](https://modal.com/docs)
- [Flower Documentation](https://flower.ai/docs/)
- [Project README](dementia/README.md)
