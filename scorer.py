import requests
from config import CONFIG, log

class PromptScorer:
    def __init__(self):
        self.url = CONFIG["ollama_base_url"]
        self.model = CONFIG["scorer_model"]
        log.info(f"PromptScorer initialized with local model: {self.model}")

    def evaluate_candidate(self, candidate_prompt: str, test_dataset: list[dict]) -> float:
        """
        Evaluates a single prompt candidate against a test dataset using Ollama.
        Returns an accuracy score between 0.0 and 1.0.
        """
        correct = 0
        total = len(test_dataset)

        for item in test_dataset:
            # Construct the prompt format for the local model
            # We follow the 'Zero-shot Evaluation' template style from the APE paper
            full_prompt = f"Instruction: {candidate_prompt}\n\nInput: {item['input']}\nOutput:"

            payload = {
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.0 
                }
            }

            try:
                # Send the request to local Ollama
                response = requests.post(self.url, json=payload, timeout=60)
                response.raise_for_status()
                result = response.json().get("response", "").strip().lower()

                expected = item['output'].lower()
                
                # Evaluation metric: Does the model's response contain the expected output word?
                if expected in result:
                    correct += 1
                    log.debug(f"[MATCH] Expected '{expected}', Output contained '{result}'")
                else:
                    log.debug(f"[FAIL] Expected '{expected}', Output was '{result}'")

            except requests.exceptions.RequestException as e:
                log.error(f"Error querying Ollama for input '{item['input']}': {e}")
        
        # Calculate final accuracy
        score = correct / total if total > 0 else 0.0
        return score