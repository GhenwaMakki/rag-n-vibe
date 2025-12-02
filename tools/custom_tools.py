from langchain.tools import tool

MOOD_FEATURES = {
    "chill": {"energy": 0.3, "valence": 0.5, "acousticness": 0.8},
    "focus": {"energy": 0.3, "valence": 0.5, "acousticness": 0.8},
    "sad": {"energy": 0.2, "valence": 0.1, "acousticness": 0.6},
    "happy": {"energy": 0.8, "valence": 0.9, "acousticness": 0.2},
    "workout": {"energy": 0.9, "valence": 0.7, "acousticness": 0.1},
    "party": {"energy": 1.0, "valence": 0.8, "acousticness": 0.0},
    "dance": {"energy": 1.0, "valence": 0.8, "acousticness": 0.0},
}

@tool
def map_mood_to_features(mood: str) -> str:
    """
    Convert a user mood into Spotify audio feature preferences.
    Args:
        mood (str): User emotional state or activity (e.g., 'sad', 'workout')
    Returns:
        str: JSON string with recommended Spotify audio features
    """
    mood = mood.lower()
    features = MOOD_FEATURES.get(mood)

    if not features:
        return "Unknown mood. Try: chill, focus, sad, happy, workout, party."

    return str(features)
# print(map_mood_to_features.invoke({"mood": "happy"}))

