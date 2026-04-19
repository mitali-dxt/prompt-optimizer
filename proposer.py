from google import genai
from google.genai import types
from config import CONFIG, log, gemini_client

class PromptProposer:
    def __init__(self):
        self.client = gemini_client
        self.model_name = CONFIG["proposer_model"]
        log.info(f"PromptProposer initialized with {self.model_name}")

    def _build_ape_template(self, dataset: list[dict], num_candidates: int) -> str:
        prompt = (
            "I gave a friend an instruction and some inputs. The friend read the instruction and "
            "wrote an output for every one of the inputs. Here are the input-output pairs:\n\n"
        )
        
        for item in dataset:
            prompt += f"Input: {item['input']}\nOutput: {item['output']}\n\n"
            
        buffer_count = num_candidates + 3
        prompt += (
            "Based on these pairs, deduce the exact instruction. \n"
            "RULES:\n"
            f"- Generate exactly {buffer_count} distinct, unique variations of this instruction.\n"
            "- Force high diversity. Make some variations short and direct, make others detailed, and make some use 'step-by-step' reasoning.\n" # <-- New Rule
            "- Write each instruction as a single, complete, fully formed sentence.\n"
            "- Do not include conversational filler. Just output the instructions, one per line."
        )
        return prompt

    def generate_candidates(self, dataset: list[dict], num_candidates: int = 5) -> list[str]:
        prompt_text = self._build_ape_template(dataset, num_candidates)
        candidates = []
        
        log.info(f"Requesting a batch of candidates from Gemini in ONE API call...")
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    temperature=0.8,
                    max_output_tokens=1000 
                )
            )
            
            if response.text:
                lines = response.text.strip().split('\n')
                for line in lines:
                    clean_line = line.lstrip('0123456789.-* ').strip('"').strip("'")
                    if clean_line:
                        candidates.append(clean_line)
            else:
                log.warning("Gemini returned an empty response.")
                
        except Exception as e:
            log.error(f"Error during batch generation: {e}")
                
        unique_candidates = list(set(candidates))
        
        final_candidates = unique_candidates[:num_candidates]
        
        return final_candidates