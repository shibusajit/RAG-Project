import textwrap
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from search import TenKSearcher

# ---------- CONFIG ----------

# Small-ish local chat model (runs on CPU, just slower)
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

MAX_CONTEXT_CHARS = 4000   # total context to send to the model
CHUNKS_PER_ANSWER = 4      # how many chunks to use per question
MAX_NEW_TOKENS = 512       # length of the answer


# ---------- LOAD MODEL + SEARCHER ----------

print("Loading TenKSearcher (index + metadata + embedding model)...")
searcher = TenKSearcher()

print(f"\nLoading local LLM: {MODEL_NAME} (this may take a bit the first time)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,   # CPU-friendly
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


# ---------- RAG LOGIC ----------

def build_rag_context(
    question: str,
    ticker: Optional[str] = None,
    year: Optional[int] = None,
):
    ...
    """
    Use the TenKSearcher to get top chunks and build a context string.
    """
    results = searcher.search(question, k=CHUNKS_PER_ANSWER, ticker=ticker, year=year)

    if not results:
        return "", []

    context_parts = []
    total_chars = 0

    for i, r in enumerate(results, start=1):
        chunk_text = r["text"]
        header = f"[{i}] Ticker={r['ticker']} Year={r['year']} File={r['file_name']} (chunk {r['chunk_index']})\n"
        block = header + chunk_text.strip()

        if total_chars + len(block) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(block)
        total_chars += len(block)

    context = "\n\n" + ("\n\n" + ("-" * 80) + "\n\n").join(context_parts)
    return context, results


def build_prompt(question: str, context: str) -> str:
    """
    Build a more specific instruction-style prompt for the local model.
    """
    system_instructions = (
        "You are an assistant that answers questions about public companies using only the "
        "provided SEC 10-K filing excerpts.\n"
        "Follow these rules strictly:\n"
        "1. Base your answer ONLY on the context. Do not use outside knowledge.\n"
        "2. If the answer is not clearly in the context, say: 'The filings in the context do not provide enough detail to answer.'\n"
        "3. When listing risks or factors, use bullet points.\n"
        "4. Whenever possible, quote short key phrases from the context (in double quotes).\n"
        "5. Mention the company name and year if it is obvious from the context.\n"
    )

    prompt = f"""<system>
{system_instructions}
</system>

<context>
{context}
</context>

<question>
{question}
</question>

<answer>
Provide a bullet-point list of specific items, then a 1–2 sentence summary.
"""

    return prompt



def generate_answer(
    question: str,
    ticker: Optional[str] = None,
    year: Optional[int] = None,
) -> str:
    ...

    context, results = build_rag_context(question, ticker=ticker, year=year)

    # --- DEBUG: show retrieved chunks ---
    print("\n[DEBUG] Retrieved chunks:")
    for i, r in enumerate(results, start=1):
        print(f"  [{i}] {r['ticker']} {r['year']} {r['file_name']} (chunk {r['chunk_index']}) score={r['score']:.3f}")
        print("      ", r["text_preview"])
        print()
    # --- END DEBUG ---
    

    if not context.strip():
        return "I couldn't find any relevant context in the 10-K filings for that question."

    prompt = build_prompt(question, context)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,     # deterministic (greedy)
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0]
    # Cut off the prompt part and decode only the new tokens
    input_len = inputs["input_ids"].shape[1]
    answer_tokens = generated[input_len:]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)

    return answer.strip()


# ---------- SIMPLE CLI LOOP ----------

if __name__ == "__main__":
    print("\nRAG over 10-K filings is ready! Ask questions about NVDA / AMD / INTC.")
    print("Press Enter on an empty line to exit.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except EOFError:
            break

        if not question:
            print("Goodbye!")
            break

        # You can hardcode filters here if you like, e.g., ticker="NVDA"
        answer = generate_answer(question)

        print("\n--- ANSWER ---\n")
        print(textwrap.fill(answer, width=100))
        print("\n" + "=" * 100 + "\n")
