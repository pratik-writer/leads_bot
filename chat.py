"""Chat with the bot in the terminal and see what happens on each message.

Usage:
    python chat.py
Type a message and press Enter. Ctrl+C or an empty line to quit.
"""

import time

from openai import OpenAI

import engine
import search
from run_eval import call_cost, load_env


def main():
    load_env()
    client = OpenAI()
    index = search.build_index()
    lead = {"name": None, "phone": None, "preferred_branch": None}
    history = []

    print("Pulse Fitness bot. Ask in English, Nepali or romanized Nepali. Empty line to quit.\n")
    while True:
        message = input("you > ").strip()
        if not message:
            break

        start = time.perf_counter()
        result = engine.handle_message(message, lead, history, index, client)
        seconds = time.perf_counter() - start

        lead = result["lead_fields"]
        history += [{"role": "customer", "text": message}, {"role": "bot", "text": result["reply"]}]

        tokens_in = sum(call["input_tokens"] for call in result["calls"])
        tokens_out = sum(call["output_tokens"] for call in result["calls"])
        cost = sum(call_cost(call) for call in result["calls"])

        print(f"bot > {result['reply']}\n")
        print(f"      lead: {lead}")
        print(f"      documents: {result['used_documents'] or '-'}   status: {result['status']}"
              + (f"   fallback: {result['fallback']}" if result["fallback"] else ""))
        print(f"      AI calls: {len(result['calls'])}   tokens: {tokens_in} in / {tokens_out} out"
              f"   cost: ${cost:.6f}   time: {seconds:.1f}s\n")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
