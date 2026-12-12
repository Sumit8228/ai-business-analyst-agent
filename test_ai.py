import os
from dotenv import load_dotenv
from groq import Groq

# Load API key from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API key not found. Please check your .env file.")

# Connect to Groq
client = Groq(api_key=api_key)

# Send our first question to GPT-OSS
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": (
                "You are a professional business "
                "intelligence analyst. Give clear, "
                "simple and professional answers."
            ),
        },
        {
            "role": "user",
            "content": (
                "Explain how a business analyst can "
                "use revenue and expenses to evaluate "
                "business performance."
            ),
        },
    ],
)

# Display AI response
print("\nAI BUSINESS ANALYST RESPONSE\n")
print(response.choices[0].message.content)
