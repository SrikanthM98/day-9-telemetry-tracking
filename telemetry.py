
import os
import time
import json
import logging

from dotenv import load_dotenv
from openai import OpenAI


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY is missing from .env")


client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)


def execute_instrumented_llm_call(prompt_text):

    start_time = time.perf_counter()

    logging.info("Initiating LLM request execution...")

    try:

        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt_text
                }
            ],
            max_tokens=400,
            temperature=0.0,
            extra_body={
                "usage": {
                    "include": True
                }
            }
        )

        latency = round(time.perf_counter() - start_time, 3)

        # Extract response
        output_text = response.choices[0].message.content


        if not output_text:
            logging.warning("LLM returned empty response.")
            status = "EMPTY_RESPONSE"
        else:
            status = "SUCCESS"

        # Extract token usage
        input_tokens = 0
        output_tokens = 0

        if response.usage:
            input_tokens = response.usage.prompt_tokens or 0
            output_tokens = response.usage.completion_tokens or 0

        # Create telemetry
        telemetry = {
            "status": status,
            "latency_seconds": latency,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,

        }

        logging.info(
            f"Execution Completed | Status: {status} | "
            f"Latency: {latency}s | "
            f"Tokens: {telemetry['total_tokens']}"
        )

        return output_text, telemetry

    except Exception as e:

        latency = round(time.perf_counter() - start_time, 3)

        logging.error(f"Execution Failure: {e}")

        telemetry = {
            "status": "FAILED",
            "error": str(e),
            "latency_seconds": latency,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }

        return None, telemetry


def save_audit_log(metrics):

    with open("audit_log.json", "a", encoding="utf-8") as file:
        file.write(json.dumps(metrics) + "\n")

    logging.info("Telemetry saved to audit_log.json")


if __name__ == "__main__":

    output, metrics = execute_instrumented_llm_call(
        "Extract details for Srikanth Manga in JSON."
    )

    print("\n--- LLM Response ---")

    if output:
        print(output)
    else:
        print("No text response received.")

    print("\n--- Audit Log Telemetry Data ---")
    print(json.dumps(metrics, indent=2))

    save_audit_log(metrics)
