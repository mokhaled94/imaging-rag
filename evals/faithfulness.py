"""LLM-judged answer quality on questions you write. Needs an LLM key and an existing index.

Input is JSONL with a "question" field. An answer is faithful when every claim in it is
supported by the passages it was given.
"""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, Field

from imaging_rag.answer import format_context, generate
from imaging_rag.api import get_index, get_llm
from imaging_rag.config import get_settings


class Verdict(BaseModel):
    total_claims: int = Field(ge=0, description="Factual claims made in the answer")
    supported_claims: int = Field(ge=0, description="Claims directly supported by the passages")
    answers_question: bool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("questions", type=Path)
    args = ap.parse_args()
    index, llm = get_index(), get_llm()
    judge = llm.with_structured_output(Verdict)
    scores, relevant, invalid, n = [], 0, 0, 0
    for line in args.questions.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        question = json.loads(line)["question"]
        hits = index.search(question, get_settings().top_k)
        answer = generate(question, hits, llm)
        verdict = judge.invoke(
            "Judge the answer strictly against the passages, not your own knowledge.\n\n"
            f"{format_context(hits)}\n\nQuestion: {question}\n\nAnswer: {answer.text}"
        )
        n += 1
        relevant += verdict.answers_question
        invalid += bool(answer.invalid)
        if verdict.total_claims:
            scores.append(min(1.0, verdict.supported_claims / verdict.total_claims))
        print(f"{verdict.supported_claims}/{verdict.total_claims} supported  {question}")
    if not n:
        raise SystemExit("No questions found.")
    if scores:
        print(f"faithfulness {sum(scores) / len(scores):.2f}")
    print(f"answered {relevant}/{n}, answers with invented citations {invalid}/{n}")


if __name__ == "__main__":
    main()
