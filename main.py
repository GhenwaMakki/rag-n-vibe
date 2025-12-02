from model.LLMClass import GeminiChat

chat = GeminiChat()
response = chat.send_message("i am more into classical metal recommend me songs for studying that fits this category")

final_message = next(
    (msg for msg in reversed(response) if getattr(msg, "content", None)),
    None
)

if final_message:
    print(final_message.content)
else:
    print("No final response.")
