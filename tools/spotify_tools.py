from langchain.tools import tool
import spotipy
from spotipy.oauth2 import SpotifyOAuth, SpotifyClientCredentials

import os
from dotenv import load_dotenv

load_dotenv()

spotify_client_id = os.getenv("SPOTIFY_CLIENT_ID")
spotify_client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
spotify_redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI")
auth_manager = SpotifyClientCredentials(
    # scope="user-library-read",
    # redirect_uri=spotify_redirect_uri,
    client_id=spotify_client_id,
    client_secret=spotify_client_secret,

)
sp = spotipy.Spotify(auth_manager=auth_manager)

@tool
def spotify_search(query: str) -> str:
    """
    Search Spotify for tracks matching a structured query string.
    
    The query should already encode:
    - mood (e.g. sad, happy, chill, focus)
    - genre hints (e.g. lofi, edm, piano, acoustic)
    - extra constraints (e.g. instrumental, no vocals, gym, party)

    The LLM will: 
    - Call map_mood_to_features() to get a good 'query'
    - Then call this tool with that query

    Args:
        query (str): a rich, LLM-constructed search string.
    Returns:
        str: A numbered list of recommended songs with artists.
    """
    results = sp.search(q=query, type='track', limit=5)

    if not results.get("tracks")["items"]:
        return "No tracks found for that search."

    tracks = results["tracks"]["items"]
    formatted = "\n".join([
        f"{i+1}. {t['name']} — {t['artists'][0]['name']}"
        for i, t in enumerate(tracks)
    ])

    print("SPOTIFY QUERY USED:", query)


    return f"Top Spotify results:\n{formatted}"

# print(spotify_search.invoke({"query": "happy summer song"}))