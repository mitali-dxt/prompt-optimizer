from proposer import PromptProposer
from scorer import PromptScorer
import time

class APEOptimizer:
    def __init__(self):
        self.proposer = PromptProposer()
        self.scorer = PromptScorer()

    def optimize(self, train_data: list[dict], test_data: list[dict], num_candidates: int = 5) -> str:
        print("\n" + "="*50)
        print("🚀 STARTING AUTOMATIC PROMPT OPTIMIZATION")
        print("="*50)
        
        # Step 1: Generate Candidates
        candidates = self.proposer.generate_candidates(train_data, num_candidates)
        
        if not candidates:
            print("❌ Failed to generate any candidates. Aborting.")
            return ""

        print("\n💡 --- Prompts Suggested by Gemini --- 💡")
        for idx, c in enumerate(candidates, 1):
            print(f" {idx}. {c}")
        print("-" * 50)
        time.sleep(1) # Slight pause for readability

        # Step 2: Score Candidates
        results = []
        print("\n⚙️ --- Evaluating with Local Model (Ollama) --- ⚙️")
        
        for idx, candidate in enumerate(candidates, 1):
            score = self.scorer.evaluate_candidate(candidate, test_data)
            results.append({
                "prompt": candidate,
                "score": score,
                "length": len(candidate) 
            })
            print(f" Candidate {idx}/{len(candidates)} Score: [{score*100:.0f}%] -> '{candidate}'")

        # Step 3: Select the Best Prompt
        results.sort(key=lambda x: (-x["score"], x["length"]))
        best_result = results[0]
        
        print("\n🏆 --- Final Selection --- 🏆")
        print(f" Winning Prompt: {best_result['prompt']}")
        print(f" Final Score:    {best_result['score']*100:.0f}%")
        print("="*50 + "\n")
        
        return best_result["prompt"]