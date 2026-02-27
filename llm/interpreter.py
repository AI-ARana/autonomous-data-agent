import os
from dotenv import load_dotenv
from openai import OpenAI
from config import MODEL_NAME, TEMPERATURE, MAX_TOKENS

load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    raise ValueError("NVIDIA_API_KEY not found. Check your .env file.")

client = OpenAI(
    api_key=api_key,
    base_url="https://integrate.api.nvidia.com/v1",
)

def interpret_results(structured_data: dict) -> str:
    prompt = f"""
You are a scientific data analyst.

Interpret the following statistical results strictly.
Do NOT invent numbers.
Only use values provided in the data.

DATA:
{structured_data}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": "You are a precise scientific analyst."},
            {"role": "user", "content": prompt}
        ],
    )

    return response.choices[0].message.content