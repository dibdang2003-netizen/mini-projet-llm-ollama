"""Version terminal de l'assistant (Partie 2 du sujet)."""
import config
import llm
from utils import history as hist


def main() -> None:
    history: list = []
    print(f"Assistant ({config.DEFAULT_MODEL}) — commandes : /reset, /quit")
    while True:
        question = input("\nVous > ").strip()
        if not question:
            continue
        if question == "/quit":
            break
        if question == "/reset":
            hist.reset(history)
            print("Conversation réinitialisée.")
            continue
        messages = hist.build_messages(config.DEFAULT_SYSTEM_PROMPT,
                                       history + [{"role": "user", "content": question}])
        try:
            answer = llm.chat(messages, config.DEFAULT_MODEL)
        except llm.OllamaError as e:
            print(f"Erreur : {e}")
            continue
        hist.add_message(history, "user", question)
        hist.add_message(history, "assistant", answer)
        print(f"\nAssistant > {answer}")


if __name__ == "__main__":
    main()
