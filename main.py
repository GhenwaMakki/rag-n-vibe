from model.LLMClass import GeminiChat

chat = GeminiChat()

print("🎧 RAG-n-Vibe is ready!")
print("Type 'exit' to stop.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit", "bye"]:
        print("RAG-n-Vibe: See you next time 👋")
        break

    response = chat.send_message(user_input)

    final_message = next(
        (msg for msg in reversed(response) if getattr(msg, "content", None)),
        None
    )

    if final_message:
        print("RAG-n-Vibe:", final_message.content)
    else:
        print("RAG-n-Vibe: (No response)")
