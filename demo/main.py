import os
import sys
import json
import time

# Ensure we can import from src/
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from infer import load_inference_pipeline, predict

def main():
    print("=" * 65)
    print("        🤖 OFFLINE COMMAND UNDERSTANDING SLM DEMO 🤖")
    print("=" * 65)
    print("Initializing offline model and vocabulary...")
    
    start_time = time.time()
    try:
        model, vocab, device = load_inference_pipeline()
        load_time = time.time() - start_time
        print(f"Model loaded successfully in {load_time:.2f} seconds.")
        print(f"Device: {device} | Vocab size: {len(vocab.idx_to_token)}")
        print("Ready for inputs! Type your query below.")
        print("Type 'exit' or 'quit' to stop.")
        print("-" * 65)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please wait for the training script to finish training and saving the model.")
        sys.exit(1)
    except Exception as e:
        print(f"Error initializing model: {e}")
        sys.exit(1)
        
    while True:
        try:
            user_input = input("\nQuery > ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
            
        if user_input.strip().lower() in ("exit", "quit"):
            print("Exiting.")
            break
            
        if not user_input.strip():
            continue
            
        start_eval = time.time()
        result = predict(user_input, model, vocab, device)
        latency = (time.time() - start_eval) * 1000  # in milliseconds
        
        print(f"Response (parsed in {latency:.2f}ms, fully offline):")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print("-" * 65)

if __name__ == "__main__":
    main()
