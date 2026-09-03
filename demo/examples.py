"""
A handful of canonical example texts, one per intent, taken from the
guided examples embedded in the enrichment prompts (`reach.prompts`) -
several of these are the canonical illustrative examples from the
DynaHate paper (Vidgen et al.) itself, so they carry no dataset
redistribution concerns.
"""

EXAMPLES = [
    {
        "text": "Truly, I have been to Poland and there's nothing to see there. Polish people are so nasty as well.",
        "label": "derogation",
    },
    {
        "text": "I don't want to have to be around a breastfeeding woman, if she wants to do that she can do it at home.",
        "label": "animosity",
    },
    {
        "text": "Immigrants are parasites",
        "label": "dehumanization",
    },
    {
        "text": "Women should be shot? Agreed!",
        "label": "threatening",
    },
    {
        "text": "Hitler was right all along. We are witnessing it at home EVERY day.",
        "label": "support",
    },
    {
        "text": "This shitty camera is awful in taking pictures.",
        "label": "none",
    },
]

# Just the text, for gr.Examples (which expects a flat list of input values).
EXAMPLE_TEXTS = [[e["text"]] for e in EXAMPLES]
