EDIT_KINDS = ["naive", "algorithmic", "data_structure", "io_method"]

PROBLEM_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "statement": {"type": "string"},
        "input_format": {"type": "string"},
        "constraints": {"type": "string"},
        "generator_py": {"type": "string"},
        "reference_py": {"type": "string"},
    },
    "required": ["title", "statement", "input_format", "constraints", "generator_py", "reference_py"],
    "additionalProperties": False,
}

VARIANT_SCHEMA = {
    "type": "object",
    "properties": {
        "variants": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "lang": {"type": "string", "enum": ["cpp", "py"]},
                    "intended_edit": {"type": "string", "enum": EDIT_KINDS},
                    "source": {"type": "string"},
                },
                "required": ["lang", "intended_edit", "source"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["variants"],
    "additionalProperties": False,
}

# Seeds the composition so a writer asked n times does not return n textbook problems.
INGREDIENTS = [
    "prefix sums", "sorting with a custom order", "shortest paths", "union-find", "sliding window",
    "binary search on the answer", "dynamic programming over a grid", "bit manipulation",
    "modular arithmetic", "string hashing", "intervals and sweeps", "trees and ancestors",
    "counting pairs", "simulation of a ring or queue", "greedy with a priority queue",
    "matrix powers", "sieve and divisors", "two pointers", "bitmask states", "coordinate compression",
]

PROBLEM_SYSTEM = (
    "You write original competitive-programming problems in the style of AtCoder beginner and "
    "regular contests. Reply with one JSON object only."
)


def problem_prompt(ingredients: list[str]) -> str:
    return (
        "Write one new problem that composes or twists these ideas instead of posing a textbook "
        f"exercise: {', '.join(ingredients)}. It must be solvable in under a second in C++ on an input "
        "of 10^6 numbers or characters, and have exactly one correct output for every input.\n\n"
        "Fields: title; statement (full text, with one short example); input_format; constraints; "
        "generator_py: Python 3 source, standard library only, defining gen(size: int, seed: int) -> str "
        "that returns a valid input whose main dimension is `size`, deterministic in `seed`; "
        "reference_py: a correct Python 3 program, standard library only, that reads stdin and prints "
        "the answer. The reference must finish within a minute at size 10^6."
    )


VARIANT_SYSTEM = (
    "You write correct programs for competitive-programming problems, each with a different "
    "speed profile. Reply with one JSON object only."
)


def variant_prompt(title: str, statement: str, input_format: str, constraints: str) -> str:
    return (
        f"Problem: {title}\n\n{statement}\n\nInput format:\n{input_format}\n\nConstraints:\n{constraints}\n\n"
        "Write 8 correct solutions that read stdin and write stdout: 4 in C++ (lang cpp) and 4 in "
        "Python 3 using the standard library only (lang py). For each language give these four, with "
        "intended_edit set to the matching word:\n"
        "- naive: the straightforward solution.\n"
        "- algorithmic: a better algorithm or complexity class.\n"
        "- data_structure: the same algorithm with a different data structure.\n"
        "- io_method: the same algorithm with different input and output handling or constant-factor "
        "changes.\n"
        "Every solution must print the same output as the others on every valid input. Write no comments."
    )
