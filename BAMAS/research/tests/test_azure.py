import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    base_url="https://researchwork.openai.azure.com/openai/v1/"
)

response = client.responses.create(
    model="gpt-5.1",
    input="What is 15 multiplied by 12? Give just the answer.",
    max_output_tokens=100
)

print("Response:", response.output_text)
print("Usage:", response.usage)