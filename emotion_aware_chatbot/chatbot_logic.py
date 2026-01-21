def chatbot_response(emotion):
    responses = {
        "Joy 😊": "That’s awesome! 😄 Share your joy with others and enjoy the moment.",
        "Sadness 😔": "I’m really sorry you’re feeling this way. You don’t have to go through it alone.",
        "Anger 😡": "I sense some frustration. Let’s slow down and take a deep breath together.",
        "Fear 😨": "It’s okay to feel scared. Try focusing on what you can control right now.",
        "Love ❤️": "That’s beautiful to hear 💖 Cherish this feeling.",
        "Surprise 😲": "That sounds unexpected! Take a moment to process it."
    }

    return responses.get(emotion, "I’m here to listen.")
