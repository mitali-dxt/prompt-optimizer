import json
from optimizer import APEOptimizer
from config import log

def load_dataset(task_name: str):
    """Loads the specified benchmark task from the JSON dataset file."""
    try:
        with open('dataset.json', 'r') as file:
            data = json.load(file)
            if task_name not in data:
                log.error(f"Task '{task_name}' not found in datasets.json")
                return None, None
            
            return data[task_name]['train'], data[task_name]['test']
    except FileNotFoundError:
        log.error("datasets.json file not found.")
        return None, None

def main():
    TARGET_TASK = "gsm8k" 
    
    print(f"\n📂 Loading '{TARGET_TASK}' benchmark dataset...")
    training_data, test_data = load_dataset(TARGET_TASK)
    
    if not training_data or not test_data:
        return
    
    optimizer = APEOptimizer()
    
    print("\n🚀 Initializing Automatic Prompt Optimizer...")
    best_prompt = optimizer.optimize(
        train_data=training_data, 
        test_data=test_data, 
        num_candidates=5
    )
    
    print("\n" + "="*50)
    print("🏆 OPTIMAL PROMPT DISCOVERED 🏆")
    print("="*50)
    print(f"> {best_prompt}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()