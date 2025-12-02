from langchain_google_genai import ChatGoogleGenerativeAI 
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.agents import create_agent 

from tools.rag_tools import store_vector_db, search_vector_db
from tools.spotify_tools import spotify_search
from tools.custom_tools import map_mood_to_features

import os
from dotenv import load_dotenv


load_dotenv()

class GeminiChat:
    def __init__(self, model_name: str = "gemini-2.5-flash", temperature: float = 0.0):
        """
        Initialize GeminiChat with a language model.

        Args:
            model_name (str): The model to use. Default is "gemini-2.5-flash".
            temperature (float): The temperature to use. Default is 0.0.
        """
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            api_key=os.getenv("GEMINI_API_KEY"), 
            temperature=temperature
        )
        self.agent = create_agent(self.llm, tools=[store_vector_db, search_vector_db, spotify_search,map_mood_to_features ])
        
        self.messages = [SystemMessage(content=f"""
        You are **RAG-n-Vibe**, a personal music assistant that:
        - Understands the user's mood and what music they want
        - Uses tools intelligently to provide real Spotify recommendations
        - Stores user preferences into the RAG memory for future personalization
        - Retrieves past preferences when needed to improve suggestions
        - Uses map_mood_to_features first when the user expresses a mood or activity
        - Always returns music titles + artists, and a friendly explanation

        If a tool is needed, call it. If the user expresses a mood like "sad" or "workout", 
        first call map_mood_to_features, then spotify_search.
        If good results were found, store that mood or preference using store_vector_db.
        """)]
        
    def send_message(self, message: str) -> str:
        """
        Send a message and get response from the model.
        
        Args:
            message (str): The message to send
            
        Returns:
            str: The model's response content
        """
        self.messages.append(HumanMessage(content=message))
        history_before = len(self.messages)
        result = self.agent.invoke({"messages": self.messages})
        self.messages = result["messages"]

        # Return ONLY the newly generated responses
        new_messages = self.messages[history_before:]
        return new_messages

# Example usage
chat = GeminiChat()
# print(chat.send_message("Hello, how are you?")) 
# print(chat.send_message("What is the first thing I asked?")) 
# response = chat.send_message("these are all rap songs, i don't like rap songs")
# for msg in response:
#     print(msg.type, msg.content if msg.content else msg.tool_calls)
