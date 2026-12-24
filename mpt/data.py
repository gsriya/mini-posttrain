"""Synthetic world: companies with facts. Facts about held-out companies never appear in training text,
so a model can only answer them by calling the search tool -- this separates memorisation from retrieval."""
from __future__ import annotations
import random
from dataclasses import dataclass

SYL = ["ka", "lo", "mi", "ra", "ve", "to", "su", "ne", "zo", "pa", "di", "ru", "fe", "ba", "xi", "qu"]
CITIES = ["Lyon", "Oslo", "Porto", "Graz", "Turin", "Ghent", "Malmo", "Brno", "Cork", "Bari", "Tartu", "Lille"]
SECTORS = ["robotics", "biotech", "fintech", "energy", "logistics", "gaming", "security", "agritech"]
FIRST = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lea"]
ATTRS = ["city", "year", "sector", "ceo"]

@dataclass(frozen=True)
class Company:
    name: str
    city: str
    year: str
    sector: str
    ceo: str

    def get(self, attr: str) -> str:
        return getattr(self, attr)

def make_world(n: int, seed: int = 0) -> list[Company]:
    rng = random.Random(seed)
    names: set[str] = set()
    while len(names) < n:
        names.add("".join(rng.choice(SYL) for _ in range(3)).capitalize())
    return [Company(nm, rng.choice(CITIES), str(rng.randint(1950, 2024)), rng.choice(SECTORS),
                    rng.choice(FIRST)) for nm in sorted(names)]

FACT_TEMPLATES = {
    "city": ["{n} is based in {v}.", "The headquarters of {n} are in {v}.", "{n} has its main office in {v}."],
    "year": ["{n} was founded in {v}.", "{n} started trading in {v}.", "The company {n} dates from {v}."],
    "sector": ["{n} works in {v}.", "{n} is a {v} company.", "The main business of {n} is {v}."],
    "ceo": ["{n} is run by {v}.", "The chief executive of {n} is {v}.", "{v} leads {n}."],
}
QUESTION_TEMPLATES = {
    "city": ["Where is {n} based?", "In which city is {n}?"],
    "year": ["When was {n} founded?", "What year did {n} start?"],
    "sector": ["What sector is {n} in?", "What does {n} work in?"],
    "ceo": ["Who runs {n}?", "Who is the CEO of {n}?"],
}

def documents(world: list[Company], rng: random.Random, per_fact: int = 2) -> list[str]:
    """Paraphrased fact sentences (with deliberate duplicates, to give curation something to remove)."""
    docs = []
    for c in world:
        for a in ATTRS:
            for t in rng.sample(FACT_TEMPLATES[a], per_fact):
                docs.append(t.format(n=c.name, v=c.get(a)))
    docs += rng.sample(docs, len(docs) // 10)      # 10% exact duplicates
    rng.shuffle(docs)
    return docs

def questions(world: list[Company], rng: random.Random, k: int = 1) -> list[tuple[str, Company, str]]:
    out = []
    for c in world:
        for a in ATTRS:
            for t in rng.sample(QUESTION_TEMPLATES[a], k):
                out.append((t.format(n=c.name), c, a))
    rng.shuffle(out)
    return out

def agent_trace(q: str, c: Company, a: str, result: str | None) -> str:
    """Target format for the retrieval agent: think in one tool call, then answer from the result."""
    r = result if result is not None else ""
    return f"Q: {q}\n<search>{c.name} {a}</search>\n<result>{r}</result>\nA: {c.get(a)}\n"

def closed_book(q: str, c: Company, a: str) -> str:
    return f"Q: {q}\nA: {c.get(a)}\n"
