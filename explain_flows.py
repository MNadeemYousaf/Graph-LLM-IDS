import json
from transformers import pipeline
import torch

def generate_explanations():
    print("Loading DistilGPT-2 for explanation generation...")
    try:
        # Use CPU to avoid MPS conflicts/OOM. Try tiny model.
        llm = pipeline("text-generation", model="sshleifer/tiny-gpt2", device=-1) 
    except Exception as e:
        print(f"Failed to load LLM: {e}")
        return

    print("Loading suspicious flows...")
    try:
        with open("suspicious_flows.json", "r") as f:
            flows = json.load(f)
    except FileNotFoundError:
        print("suspicious_flows.json not found. Run Graph-LLM-model.py first.")
        return

    print(f"Generating explanations for {len(flows)} flows...")
    print("="*60)

    for i, flow in enumerate(flows):
        flow_desc = flow['description']
        prompt = f"Network Intrusion Detected.\nDetails: {flow_desc}\nExplain why this network flow is malicious and what action should be taken:\n"
        
        print(f"\n[Flow {i+1}] {flow_desc}")
        print(f"Attention Score: {flow['attention_score']:.4f}")
        print("Generating explanation...")
        
        output = llm(prompt, max_length=200, num_return_sequences=1, truncation=True, pad_token_id=50256)
        explanation = output[0]['generated_text']
        
        # Clean up output (remove prompt repetition if possible, though pipeline usually includes it)
        # We'll just print the whole thing.
        print(f"\nLLM Output:\n{explanation}")
        print("-" * 60)

if __name__ == "__main__":
    generate_explanations()
