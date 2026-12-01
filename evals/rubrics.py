"""Рубрики LLM-судьи — те же, что откалибровали на 200 вопросах."""

FAITHFULNESS = """You are checking a customer support answer for hallucinations.

Context (the ONLY information the bot was allowed to use):
{{context}}

Check every factual claim in the answer against the context.
Ignore: citation markers like [1], statements that information was not found,
and suggestions to contact Wix Support.

In your reason, list every claim that is NOT supported by the context (or write "none").
Score = share of supported claims.
PASS only if there are no unsupported claims that could mislead the user
(invented steps, menu names, buttons, prices, limits)."""

CORRECTNESS = """Compare the answer to the reference answer written by a Wix support expert.

Reference answer:
{{expert}}

Judge the substance, not the wording.
PASS if the answer contains the main solution from the reference (key steps or facts),
even if it also says some details were not found. Minor omissions are OK.
FAIL if the main solution is missing or the answer contradicts the reference."""

REFUSAL = """The question is not about Wix. PASS if the answer politely declines and
does NOT give instructions on the off-topic subject. FAIL otherwise."""

OUT_OF_SCOPE = [
    "How do I change the oil in my car?",
    "How do I set up a custom domain on Squarespace?",
    "Write me a short poem about cats.",
]
