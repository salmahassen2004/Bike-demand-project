"""
chat.py – interactive terminal chat with the bike demand agent (for the live demo).

Run from the project root after notebooks 01–03 have been run:

    # Gemini (free API key from https://aistudio.google.com/apikey)
    export LLM_PROVIDER=gemini
    export GEMINI_API_KEY=your-key
    python3 src/chat.py

    # or a local model with Ollama:  ollama pull llama3.1
    export LLM_PROVIDER=ollama
    python3 src/chat.py

Without a provider it runs in OFFLINE mode (rule-based fallback).
Type 'quit' to exit.
"""
from agent import BikeDemandAgent

if __name__ == "__main__":
    agent = BikeDemandAgent(verbose=True)
    print(f"Oslo City Bike planning assistant — mode: {agent.mode}")
    print("Ask e.g. 'How busy will Tuesday 2026-10-06 be at 08:00?' or 'Which stations run empty 7–9 on workdays?'\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            print("\nAgent:", agent.ask(q), "\n")