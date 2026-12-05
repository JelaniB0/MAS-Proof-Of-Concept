import os
import time
from openai import OpenAI, APIConnectionError

client = OpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    base_url="https://researchwork.openai.azure.com/openai/v1/"
)
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]


def generate_answer(question, deployment=None):
    selected_deployment = deployment or DEPLOYMENT
    for attempt in range(3):
        try:
            start_time = time.perf_counter()
            response = client.responses.create(
                model=selected_deployment,
                input=question,
                max_output_tokens=500
            )
            end_time = time.perf_counter()
            answer = response.output_text
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            created_at = response.created_at
            completed_at = response.completed_at
            if created_at is not None and completed_at is not None:
                latency = completed_at - created_at
            else:
                latency = end_time - start_time
            return answer, input_tokens, output_tokens, latency

        except APIConnectionError:
            if attempt == 2:
                raise

            wait_time = 2 ** (attempt + 1)
            print(f"Connection failed. Retrying in {wait_time} seconds...")
            time.sleep(wait_time)



if __name__ == "__main__":
    for deployment in ["gpt-5-nano", "gpt-4.1-mini", "gpt-5.1"]:
        answer, input_tokens, output_tokens,latency = generate_answer(
            "What is 12 + 15? Give only the answer.",
            deployment=deployment
        )
        print(deployment, answer, input_tokens, output_tokens,latency)
