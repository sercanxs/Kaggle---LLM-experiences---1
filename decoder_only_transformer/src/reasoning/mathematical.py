
"""Procedural mathematical reasoning problem generators."""

from fractions import Fraction
from math import gcd
from random import Random


MODULE_VERSION = "1.0.0"

CATEGORY = "mathematical_reasoning"

FAMILIES = (
    "arithmetic",
    "fractions",
    "percentages",
    "linear_equations",
    "ratios",
    "unit_conversions",
)

DIFFICULTIES = (
    "easy",
    "medium",
    "hard",
)


# ============================================================
# 1. COMMON UTILITIES
# ============================================================

def format_fraction(value):
    """Return an exact and simplified numeric representation."""

    value = Fraction(value)

    if value.denominator == 1:
        return str(value.numerator)

    return f"{value.numerator}/{value.denominator}"


def select_template(rng, templates, template_variant=None):
    """Select a question template deterministically."""

    if template_variant is None:
        index = rng.randrange(len(templates))
    else:
        index = template_variant

    if not 0 <= index < len(templates):
        raise ValueError("Invalid template variant.")

    return index, templates[index]


def build_record(
    family,
    difficulty,
    template_index,
    question,
    reasoning,
    answer,
    parameters,
):
    """Construct a standardized reasoning record."""

    return {
        "category": CATEGORY,
        "family": family,
        "difficulty": difficulty,
        "template_id": (
            f"{family}_{difficulty}_{template_index + 1:03d}"
        ),
        "question": question.strip(),
        "reasoning": reasoning.strip(),
        "answer": str(answer).strip(),
        "parameters": parameters,
    }


# ============================================================
# 2. ARITHMETIC
# ============================================================

def generate_arithmetic(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate integer arithmetic problems."""

    if difficulty == "easy":

        operation = rng.choice([
            "addition",
            "subtraction",
        ])

        a = rng.randint(1, 100)
        b = rng.randint(1, 100)

    elif difficulty == "medium":

        operation = rng.choice([
            "addition",
            "subtraction",
            "multiplication",
            "division",
        ])

        a = rng.randint(10, 500)
        b = rng.randint(2, 50)

    else:

        operation = rng.choice([
            "addition",
            "subtraction",
            "multiplication",
            "division",
        ])

        a = rng.randint(100, 10_000)
        b = rng.randint(10, 500)

    if operation == "addition":

        answer = a + b
        expression = f"{a} + {b}"

        reasoning = (
            f"Step 1: Identify the two addends, {a} and {b}.\n"
            f"Step 2: Add them: {expression} = {answer}."
        )

    elif operation == "subtraction":

        a, b = max(a, b), min(a, b)

        answer = a - b
        expression = f"{a} - {b}"

        reasoning = (
            f"Step 1: Start with {a}.\n"
            f"Step 2: Subtract {b}: {expression} = {answer}."
        )

    elif operation == "multiplication":

        answer = a * b
        expression = f"{a} * {b}"

        reasoning = (
            f"Step 1: Identify the factors {a} and {b}.\n"
            f"Step 2: Multiply them: {expression} = {answer}."
        )

    else:

        quotient = a
        a = quotient * b

        answer = quotient
        expression = f"{a} / {b}"

        reasoning = (
            f"Step 1: Divide {a} by {b}.\n"
            f"Step 2: The quotient is {answer}, because "
            f"{b} * {answer} = {a}."
        )

    templates = (
        f"Calculate {expression}.",
        f"What is the result of {expression}?",
        f"Evaluate the expression {expression}.",
        f"Find the numerical value of {expression}.",
        f"Compute {expression} and give the result.",
        f"Determine the answer to {expression}.",
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="arithmetic",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=answer,
        parameters={
            "a": a,
            "b": b,
            "operation": operation,
        },
    )


# ============================================================
# 3. FRACTIONS
# ============================================================

def generate_fractions(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate exact fraction arithmetic problems."""

    if difficulty == "easy":

        d1 = rng.randint(2, 12)
        d2 = d1

        n1 = rng.randint(1, d1 - 1)
        n2 = rng.randint(1, d2 - 1)

        operation = "addition"

    elif difficulty == "medium":

        d1 = rng.randint(2, 20)
        d2 = rng.randint(2, 20)

        n1 = rng.randint(1, d1 - 1)
        n2 = rng.randint(1, d2 - 1)

        operation = rng.choice([
            "addition",
            "subtraction",
        ])

    else:

        d1 = rng.randint(2, 50)
        d2 = rng.randint(2, 50)

        n1 = rng.randint(1, 100)
        n2 = rng.randint(1, 100)

        operation = rng.choice([
            "multiplication",
            "division",
        ])

    first = Fraction(n1, d1)
    second = Fraction(n2, d2)

    first_text = f"{n1}/{d1}"
    second_text = f"{n2}/{d2}"

    if operation in ("addition", "subtraction"):

        denominator = d1 * d2 // gcd(d1, d2)

        left = n1 * (denominator // d1)
        right = n2 * (denominator // d2)

        if operation == "addition":
            numerator = left + right
            symbol = "+"
            answer = first + second
        else:
            numerator = left - right
            symbol = "-"
            answer = first - second

        reasoning = (
            f"Step 1: Find the least common denominator "
            f"of {d1} and {d2}, which is {denominator}.\n"
            f"Step 2: Rewrite the fractions as "
            f"{left}/{denominator} and {right}/{denominator}.\n"
            f"Step 3: Calculate {left} {symbol} {right} "
            f"to obtain {numerator}.\n"
            f"Step 4: Simplify {numerator}/{denominator} "
            f"to {format_fraction(answer)}."
        )

    elif operation == "multiplication":

        symbol = "*"
        answer = first * second

        reasoning = (
            f"Step 1: Multiply the numerators: "
            f"{n1} * {n2} = {n1 * n2}.\n"
            f"Step 2: Multiply the denominators: "
            f"{d1} * {d2} = {d1 * d2}.\n"
            f"Step 3: Simplify the resulting fraction "
            f"to {format_fraction(answer)}."
        )

    else:

        symbol = "/"
        answer = first / second

        reasoning = (
            f"Step 1: Take the reciprocal of "
            f"{second_text}, which is {d2}/{n2}.\n"
            f"Step 2: Multiply {first_text} "
            f"by {d2}/{n2}.\n"
            f"Step 3: Simplify {n1 * d2}/{d1 * n2} "
            f"to {format_fraction(answer)}."
        )

    expression = (
        f"({first_text}) {symbol} ({second_text})"
    )

    templates = (
        f"Calculate {expression} in simplest form.",
        f"Evaluate the fraction expression {expression}.",
        f"Find the exact value of {expression}.",
        f"Simplify the result of {expression}.",
        f"Perform the fraction operation {expression}.",
        f"What is {expression} as a simplified number?",
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="fractions",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=format_fraction(answer),
        parameters={
            "numerator_1": n1,
            "denominator_1": d1,
            "numerator_2": n2,
            "denominator_2": d2,
            "operation": operation,
        },
    )


# ============================================================
# 4. PERCENTAGES
# ============================================================

def generate_percentages(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate percentage and percentage-change problems."""

    if difficulty == "easy":

        base = rng.randint(1, 200) * 20
        rate = rng.choice([5, 10, 20, 25, 50, 75])

        operation = "percentage_of"

        answer = Fraction(base * rate, 100)

        templates = (
            f"What is {rate}% of {base}?",
            f"Calculate {rate} percent of {base}.",
            f"Find {rate}% of the quantity {base}.",
            f"Determine the amount equal to {rate}% of {base}.",
            f"Compute the value of {rate}% of {base}.",
            f"How much is {rate} percent of {base}?",
        )

        reasoning = (
            f"Step 1: Convert {rate}% to {rate}/100.\n"
            f"Step 2: Multiply {base} by {rate}/100.\n"
            f"Step 3: The result is {format_fraction(answer)}."
        )

        parameters = {
            "operation": operation,
            "base": base,
            "rate": rate,
        }

    elif difficulty == "medium":

        base = rng.randint(10, 500) * 100
        rate = rng.randint(1, 90)

        operation = rng.choice([
            "increase",
            "decrease",
        ])

        change = Fraction(base * rate, 100)

        if operation == "increase":
            answer = base + change
            symbol = "+"
            action = "Add"
        else:
            answer = base - change
            symbol = "-"
            action = "Subtract"

        templates = (
            f"{operation.capitalize()} {base} by {rate}%. "
            f"What is the new value?",

            f"A quantity of {base} undergoes a {rate}% "
            f"{operation}. Find its new value.",

            f"Find the result of a {rate}% "
            f"{operation} applied to {base}.",

            f"What does {base} become after a "
            f"{rate}% {operation}?",

            f"An initial value of {base} changes by a "
            f"{rate}% {operation}. Calculate the final value.",

            f"Determine the final quantity after a "
            f"{rate}% {operation} from {base}.",
        )

        reasoning = (
            f"Step 1: Calculate {rate}% of {base}: "
            f"{format_fraction(change)}.\n"
            f"Step 2: {action} the percentage change.\n"
            f"Step 3: {base} {symbol} "
            f"{format_fraction(change)} = "
            f"{format_fraction(answer)}."
        )

        parameters = {
            "operation": operation,
            "base": base,
            "rate": rate,
        }

    else:

        original = rng.randint(10, 1_000) * 100
        rate = rng.randint(1, 90)

        direction = rng.choice([
            "increase",
            "decrease",
        ])

        operation = f"reverse_{direction}"

        factor = (
            100 + rate
            if direction == "increase"
            else 100 - rate
        )

        final = original * factor // 100

        answer = Fraction(final * 100, factor)

        templates = (
            f"After a {rate}% {direction}, a quantity "
            f"becomes {final}. Find its original value.",

            f"A value changes to {final} following a "
            f"{rate}% {direction}. What was it initially?",

            f"Determine the starting value if a "
            f"{rate}% {direction} produces {final}.",

            f"The final value is {final} after a "
            f"{rate}% {direction}. Calculate the initial value.",

            f"Reverse a {rate}% {direction} that "
            f"resulted in {final}.",

            f"What original quantity becomes {final} "
            f"after a {rate}% {direction}?",
        )

        reasoning = (
            f"Step 1: The final value is {factor}% "
            f"of the original value.\n"
            f"Step 2: Write the equation "
            f"original * {factor}/100 = {final}.\n"
            f"Step 3: Solve for the original value: "
            f"{final} * 100 / {factor} = "
            f"{format_fraction(answer)}."
        )

        parameters = {
            "operation": operation,
            "final": final,
            "rate": rate,
        }

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="percentages",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=format_fraction(answer),
        parameters=parameters,
    )


# ============================================================
# 5. LINEAR EQUATIONS
# ============================================================

def format_linear_expression(coefficient, constant):
    """Format a linear expression without ambiguous signs."""

    if coefficient == 0:
        return str(constant)

    if coefficient == 1:
        expression = "x"
    elif coefficient == -1:
        expression = "-x"
    else:
        expression = f"{coefficient}x"

    if constant > 0:
        expression += f" + {constant}"
    elif constant < 0:
        expression += f" - {abs(constant)}"

    return expression


def generate_linear_equations(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate linear equations with unique integer solutions."""

    if difficulty == "easy":

        solution = rng.randint(1, 100)
        a = 1
        b = rng.randint(-100, 100)
        c = 0

    elif difficulty == "medium":

        solution = rng.randint(-100, 100)
        a = rng.randint(2, 25)
        b = rng.randint(-500, 500)
        c = 0

    else:

        solution = rng.randint(-500, 500)

        a = rng.choice([
            value
            for value in range(-50, 51)
            if value != 0
        ])

        c = rng.choice([
            value
            for value in range(-50, 51)
            if value != 0 and value != a
        ])

        b = rng.randint(-1_000, 1_000)

    d = (a - c) * solution + b

    answer = Fraction(d - b, a - c)

    left = format_linear_expression(a, b)
    right = format_linear_expression(c, d)

    equation = f"{left} = {right}"

    templates = (
        f"Solve for x: {equation}.",
        f"Find x in the equation {equation}.",
        f"Determine the solution of {equation}.",
        f"What value of x satisfies {equation}?",
        f"Calculate the unknown x in {equation}.",
        f"Find the unique solution to {equation}.",
    )

    reasoning = (
        f"Step 1: Move the variable terms to the left "
        f"and the constants to the right.\n"
        f"Step 2: Obtain ({a - c})x = {d - b}.\n"
        f"Step 3: Divide both sides by {a - c} "
        f"to obtain x = {format_fraction(answer)}.\n"
        f"Step 4: Substitution gives "
        f"{a * solution + b} on both sides."
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="linear_equations",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=format_fraction(answer),
        parameters={
            "a": a,
            "b": b,
            "c": c,
            "d": d,
        },
    )


# ============================================================
# 6. RATIOS
# ============================================================

def generate_ratios(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate ratio and proportional reasoning problems."""

    if difficulty == "easy":

        operation = "simplification"

        scale = rng.randint(2, 100)

        a = rng.randint(1, 50) * scale
        b = rng.randint(1, 50) * scale

        divisor = gcd(a, b)

        answer = f"{a // divisor}:{b // divisor}"

        templates = (
            f"Simplify the ratio {a}:{b}.",
            f"Reduce {a}:{b} to its simplest form.",
            f"Find the simplest integer ratio for {a}:{b}.",
            f"Express {a}:{b} using the smallest integers.",
            f"What is the reduced form of {a}:{b}?",
            f"Determine the simplified ratio of {a} to {b}.",
        )

        reasoning = (
            f"Step 1: Find the greatest common divisor "
            f"of {a} and {b}, which is {divisor}.\n"
            f"Step 2: Divide both quantities by {divisor}.\n"
            f"Step 3: The simplified ratio is {answer}."
        )

        parameters = {
            "operation": operation,
            "a": a,
            "b": b,
        }

    elif difficulty == "medium":

        operation = "proportional_scaling"

        a = rng.randint(2, 100)
        b = rng.randint(2, 100)

        scale = rng.randint(2, 100)

        c = a * scale
        answer = b * scale

        templates = (
            f"If {a}:{b} = {c}:x, find x.",
            f"Complete the proportion {a}/{b} = {c}/x.",
            f"Find the missing term in {a}:{b} = {c}:x.",
            f"Determine x so that {a}:{b} and {c}:x "
            f"are equivalent ratios.",
            f"Scale the ratio {a}:{b} until its first "
            f"term is {c}. Find the second term.",
            f"What value of x makes {c}:x equivalent "
            f"to {a}:{b}?",
        )

        reasoning = (
            f"Step 1: Calculate the scale factor: "
            f"{c} / {a} = {scale}.\n"
            f"Step 2: Multiply the second term by "
            f"{scale}: {b} * {scale} = {answer}."
        )

        parameters = {
            "operation": operation,
            "a": a,
            "b": b,
            "c": c,
        }

    else:

        operation = "ratio_distribution"

        a = rng.randint(1, 30)
        b = rng.randint(1, 30)
        c = rng.randint(1, 30)

        unit_value = rng.randint(2, 500)

        total_parts = a + b + c
        total = total_parts * unit_value

        shares = [
            a * unit_value,
            b * unit_value,
            c * unit_value,
        ]

        answer = ", ".join(map(str, shares))

        templates = (
            f"Divide {total} into three shares in the "
            f"ratio {a}:{b}:{c}. List the shares in order.",

            f"Distribute {total} proportionally according "
            f"to {a}:{b}:{c}. Give all three amounts in order.",

            f"Three groups share {total} units in the "
            f"ratio {a}:{b}:{c}. Find their shares in order.",

            f"Allocate {total} units using the ratio "
            f"{a}:{b}:{c}. State the three allocations in order.",

            f"A total of {total} is split in the ratio "
            f"{a}:{b}:{c}. Calculate each share in order.",

            f"Find the three ordered quantities that sum "
            f"to {total} and have ratio {a}:{b}:{c}.",
        )

        reasoning = (
            f"Step 1: Add the ratio parts: "
            f"{a} + {b} + {c} = {total_parts}.\n"
            f"Step 2: Calculate the value of one part: "
            f"{total} / {total_parts} = {unit_value}.\n"
            f"Step 3: Multiply each ratio term by "
            f"{unit_value} to obtain {answer}.\n"
            f"Step 4: The shares sum to {sum(shares)}."
        )

        parameters = {
            "operation": operation,
            "ratio_parts": [a, b, c],
            "total": total,
        }

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="ratios",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 7. UNIT CONVERSIONS
# ============================================================

UNIT_CONVERSION_PAIRS = (
    ("kilometers", "meters", 1000),
    ("meters", "centimeters", 100),
    ("centimeters", "millimeters", 10),
    ("kilograms", "grams", 1000),
    ("grams", "milligrams", 1000),
    ("liters", "milliliters", 1000),
    ("hours", "minutes", 60),
    ("minutes", "seconds", 60),
    ("days", "hours", 24),
    ("weeks", "days", 7),
)


def generate_unit_conversions(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate exact metric and time conversion problems."""

    large_unit, small_unit, factor = rng.choice(
        UNIT_CONVERSION_PAIRS
    )

    if difficulty == "easy":

        operation = "large_to_small"

        quantity = rng.randint(2, 100)
        answer = quantity * factor

        source_unit = large_unit
        target_unit = small_unit

        reasoning = (
            f"Step 1: One unit of {large_unit} equals "
            f"{factor} {small_unit}.\n"
            f"Step 2: Multiply {quantity} by {factor}.\n"
            f"Step 3: The result is {answer} {small_unit}."
        )

        parameters = {
            "operation": operation,
            "quantity": quantity,
            "large_unit": large_unit,
            "small_unit": small_unit,
            "factor": factor,
        }

    elif difficulty == "medium":

        operation = "small_to_large"

        quantity = rng.randint(100, 100_000)
        answer = Fraction(quantity, factor)

        source_unit = small_unit
        target_unit = large_unit

        reasoning = (
            f"Step 1: One unit of {large_unit} equals "
            f"{factor} {small_unit}.\n"
            f"Step 2: Divide {quantity} by {factor}.\n"
            f"Step 3: The exact result is "
            f"{format_fraction(answer)} {large_unit}."
        )

        parameters = {
            "operation": operation,
            "quantity": quantity,
            "large_unit": large_unit,
            "small_unit": small_unit,
            "factor": factor,
        }

    else:

        operation = "mixed_to_small"

        major_quantity = rng.randint(2, 1_000)
        minor_quantity = rng.randint(2, factor - 1)

        quantity = (
            f"{major_quantity} {large_unit} and "
            f"{minor_quantity} {small_unit}"
        )

        converted_major = major_quantity * factor

        answer = converted_major + minor_quantity

        source_unit = ""
        target_unit = small_unit

        reasoning = (
            f"Step 1: Convert {major_quantity} "
            f"{large_unit} into {small_unit}: "
            f"{major_quantity} * {factor} = "
            f"{converted_major}.\n"
            f"Step 2: Add the remaining "
            f"{minor_quantity} {small_unit}.\n"
            f"Step 3: The total is {answer} {small_unit}."
        )

        parameters = {
            "operation": operation,
            "major_quantity": major_quantity,
            "minor_quantity": minor_quantity,
            "large_unit": large_unit,
            "small_unit": small_unit,
            "factor": factor,
        }

    quantity_text = (
        f"{quantity} {source_unit}".strip()
    )

    templates = (
        f"Convert {quantity_text} to {target_unit}.",
        f"Express {quantity_text} in {target_unit}.",
        f"How many {target_unit} are equivalent "
        f"to {quantity_text}?",
        f"Find the exact value of {quantity_text} "
        f"in {target_unit}.",
        f"Determine the number of {target_unit} "
        f"represented by {quantity_text}.",
        f"Calculate the equivalent of {quantity_text} "
        f"using {target_unit}.",
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="unit_conversions",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=f"{format_fraction(answer)} {target_unit}",
        parameters=parameters,
    )


# ============================================================
# 8. GENERATOR REGISTRY
# ============================================================

GENERATOR_REGISTRY = {
    "arithmetic": generate_arithmetic,
    "fractions": generate_fractions,
    "percentages": generate_percentages,
    "linear_equations": generate_linear_equations,
    "ratios": generate_ratios,
    "unit_conversions": generate_unit_conversions,
}

TEMPLATES_PER_DIFFICULTY = 6


# ============================================================
# 9. PUBLIC GENERATION INTERFACE
# ============================================================

def generate_example(
    rng,
    family=None,
    difficulty=None,
    template_variant=None,
):
    """Generate one reproducible mathematical reasoning example."""

    if not isinstance(rng, Random):
        raise TypeError("rng must be a random.Random instance.")

    if family is None:
        family = rng.choice(FAMILIES)

    if difficulty is None:
        difficulty = rng.choice(DIFFICULTIES)

    if family not in GENERATOR_REGISTRY:
        raise ValueError(f"Unknown mathematical family: {family}")

    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unknown difficulty: {difficulty}")

    if template_variant is not None:

        if type(template_variant) is not int:
            raise TypeError("Template variant must be an integer.")

        if not 0 <= template_variant < TEMPLATES_PER_DIFFICULTY:
            raise ValueError("Template variant is out of range.")

    generator = GENERATOR_REGISTRY[family]

    return generator(
        rng=rng,
        difficulty=difficulty,
        template_variant=template_variant,
    )


# ============================================================
# 10. MODULE METADATA
# ============================================================

def get_module_metadata():
    """Return generation capabilities and provenance."""

    return {
        "module_version": MODULE_VERSION,
        "category": CATEGORY,
        "families": list(FAMILIES),
        "difficulties": list(DIFFICULTIES),
        "templates_per_difficulty": TEMPLATES_PER_DIFFICULTY,
        "total_template_slots": (
            len(FAMILIES)
            * len(DIFFICULTIES)
            * TEMPLATES_PER_DIFFICULTY
        ),
        "generation_method": "procedural",
        "external_datasets_used": False,
        "external_teacher_models_used": False,
        "exact_fraction_arithmetic": True,
        "floating_point_answer_arithmetic": False,
        "supports_template_selection": True,
        "independent_answer_validation": "pending",
    }


# References --> ChatGPT
