from langchain.tools import tool
import json

MOOD_CONFIG = {
    "chill": {
        "query":"lofi chill ambient instrumental piano -rap -hiphop -drill -freestyle",
        "features": {"energy": 0.3, "valence": 0.5, "acousticness": 0.8},
    },
    
    "focus": {
        "query":"lofi instrumental piano ambient classical study focus -rap -hiphop -cypher -freestyle -staff -bars -drill",
        "features":{"energy": 0.3, "valence": 0.5, "acousticness": 0.8}
    },

    "sad": {
        "query": "sad mellow piano acoustic slow emotional",
        "features":{"energy": 0.2, "valence": 0.1, "acousticness": 0.6}
    },

    "happy": {
        "query":"happy upbeat pop dance feel good",
        "features":{"energy": 0.8, "valence": 0.9, "acousticness": 0.2}
    },

    "workout": {
        "query":"high energy gym workout edm hip hop hype",
        "features":{"energy": 0.9, "valence": 0.7, "acousticness": 0.1}
    },

    "party": {
        "query":"party dance edm club bangers",
        "features":{"energy": 1.0, "valence": 0.8, "acousticness": 0.0}
    },
    "dance": {
        "query":"dance electronic edm upbeat",
        "features":{"energy": 1.0, "valence": 0.8, "acousticness": 0.0}
    },
}

@tool
def map_mood_to_features(mood: str) -> str:
    """
    Given a mood or activity (chill, focus, workout, party, etc.),
    return a JSON string containing:
    -"normalized_mood": internal mood label
    -"query": a good Spotify earch string that reflects that mood
    -"features": target energy/valence/acousticness (for explanation or future use)

    The LLM should:
    - Call this tool when user expresses a mood or activity.
    - Read the "query" from the JSON.
    - Then call spotify_search uisng that query string.
    """

    mood = mood.lower().strip()
    config = MOOD_CONFIG.get(mood)

    if not config:
        return json.dumps({
            "error": "unknown_mood",
            "message": "Unknown mood. Try: chill, focus, sad, happy, workout, party."
        })
    response ={
        "normalized_mood": mood,
        "query": config["query"],
        "features": config["features"],
    }

    return json.dumps(response)


