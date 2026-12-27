
"""Procedural multi-step reasoning problem generators."""

from fractions import Fraction
from random import Random


MODULE_VERSION = "1.0.0"

CATEGORY = "multi_step_reasoning"

FAMILIES = (
    "multi_step_arithmetic",
    "shopping_calculations",
    "inventory_problems",
    "travel_calculations",
    "resource_allocation",
    "sequential_transformations",
)

DIFFICULTIES = (
    "easy",
    "medium",
    "hard",
)

TEMPLATES_PER_DIFFICULTY = 6

PERSON_NAMES = (
    "Alex", "Sam", "Jordan", "Taylor",
    "Morgan", "Casey", "Robin", "Jamie",
    "Charlie", "Avery", "Riley", "Cameron",
    "Drew", "Blake", "Parker", "Quinn",
)

PRODUCT_TYPES = (
    "notebooks",
    "pens",
    "folders",
    "books",
    "storage boxes",
    "bottles",
    "markers",
    "envelopes",
    "calculators",
    "desk organizers",
)

RESOURCE_TYPES = (
    "books",
    "notebooks",
    "pencils",
    "cards",
    "folders",
    "packages",
    "labels",
    "storage boxes",
)


# ============================================================
# 1. COMMON UTILITIES
# ============================================================

def format_fraction(value):
    """Return an exact simplified numeric representation."""

    value = Fraction(value)

    if value.denominator == 1:
        return str(value.numerator)

    return f"{value.numerator}/{value.denominator}"


def format_money(cents):
    """Format an integer monetary amount in dollars."""

    if type(cents) is not int:
        raise TypeError("Monetary amounts must use integer cents.")

    sign = "-" if cents < 0 else ""

    dollars, remainder = divmod(
        abs(cents),
        100,
    )

    return f"{sign}${dollars}.{remainder:02d}"


def format_steps(steps):
    """Format a sequence of reasoning steps."""

    return "\n".join(
        f"Step {index + 1}: {step}"
        for index, step in enumerate(steps)
    )


def select_template(rng, templates, template_variant=None):
    """Select a question template deterministically."""

    if template_variant is None:
        index = rng.randrange(len(templates))
    else:
        index = template_variant

    if type(index) is not int:
        raise TypeError("Template index must be an integer.")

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
    """Construct a standardized multi-step reasoning record."""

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


def build_scenario_templates(scenario, query):
    """Construct six alternative scenario presentations."""

    return (
        f"{scenario}\n{query}",

        f"Consider the following problem:\n"
        f"{scenario}\n{query}",

        f"Read the information below carefully.\n"
        f"{scenario}\n{query}",

        f"Use the stated quantities to solve this problem.\n"
        f"{scenario}\n{query}",

        f"Given the following conditions:\n"
        f"{scenario}\n{query}",

        f"Solve the following problem using "
        f"the supplied information.\n"
        f"{scenario}\n{query}",
    )


# ============================================================
# 2. MULTI-STEP ARITHMETIC
# ============================================================

ARITHMETIC_SYMBOLS = {
    "addition": "+",
    "subtraction": "-",
    "multiplication": "*",
    "division": "/",
}


def apply_arithmetic_operation(value, operation, operand):
    """Apply one exact arithmetic operation."""

    value = Fraction(value)
    operand = Fraction(operand)

    if operation == "addition":
        return value + operand

    if operation == "subtraction":
        return value - operand

    if operation == "multiplication":
        return value * operand

    if operation == "division":

        if operand == 0:
            raise ZeroDivisionError(
                "Division operand cannot be zero."
            )

        return value / operand

    raise ValueError(
        f"Unsupported arithmetic operation: {operation}"
    )


def generate_multi_step_arithmetic(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate nested arithmetic expressions."""

    operation_count = {
        "easy": 2,
        "medium": 4,
        "hard": 6,
    }[difficulty]

    initial_value = rng.randint(
        10,
        100 if difficulty == "easy" else 500,
    )

    if difficulty == "easy":

        available_operations = (
            "addition",
            "subtraction",
            "multiplication",
        )

    else:

        available_operations = tuple(
            ARITHMETIC_SYMBOLS
        )

    current_value = Fraction(initial_value)

    expression = str(initial_value)

    operations = []

    reasoning_steps = []

    for _ in range(operation_count):

        operation = rng.choice(
            available_operations
        )

        if operation in (
            "multiplication",
            "division",
        ):

            operand = rng.randint(2, 12)

        else:

            operand = rng.randint(1, 100)

        previous_value = current_value

        current_value = apply_arithmetic_operation(
            current_value,
            operation,
            operand,
        )

        symbol = ARITHMETIC_SYMBOLS[operation]

        expression = (
            f"({expression} {symbol} {operand})"
        )

        operations.append({
            "operation": operation,
            "operand": operand,
        })

        reasoning_steps.append(
            f"Calculate "
            f"({format_fraction(previous_value)}) "
            f"{symbol} {operand} = "
            f"{format_fraction(current_value)}."
        )

    answer = format_fraction(current_value)

    reasoning_steps.append(
        f"The final exact value is {answer}."
    )

    templates = (
        f"Evaluate {expression}. Give the exact result.",

        f"Calculate the value of {expression}.",

        f"Find the exact numerical value "
        f"of {expression}.",

        f"Simplify {expression} to a single number.",

        f"Evaluate the nested expression "
        f"{expression} from its innermost operations.",

        f"Determine the result of {expression}. "
        f"Express fractions in simplest form.",
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="multi_step_arithmetic",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters={
            "initial_value": initial_value,
            "operations": operations,
        },
    )


# ============================================================
# 3. SHOPPING CALCULATIONS
# ============================================================

def generate_shopping_calculations(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate exact shopping and payment problems."""

    person = rng.choice(PERSON_NAMES)

    product_count = {
        "easy": 1,
        "medium": 2,
        "hard": 3,
    }[difficulty]

    products = rng.sample(
        PRODUCT_TYPES,
        product_count,
    )

    items = []

    subtotal = 0

    scenario_parts = [
        f"{person} purchases the following items."
    ]

    reasoning_steps = []

    for product in products:

        quantity = rng.randint(1, 12)

        unit_price_cents = (
            rng.randint(1, 100) * 100
        )

        line_total = quantity * unit_price_cents

        subtotal += line_total

        items.append({
            "product": product,
            "quantity": quantity,
            "unit_price_cents": unit_price_cents,
        })

        scenario_parts.append(
            f"{quantity} {product} at "
            f"{format_money(unit_price_cents)} each."
        )

        reasoning_steps.append(
            f"The cost of {product} is "
            f"{quantity} * "
            f"{format_money(unit_price_cents)} = "
            f"{format_money(line_total)}."
        )

    reasoning_steps.append(
        f"The subtotal is {format_money(subtotal)}."
    )

    discount_rate = 0
    tax_rate = 0
    discount_cents = 0
    tax_cents = 0

    if difficulty in ("medium", "hard"):

        discount_rate = rng.choice([
            5, 10, 15, 20, 25, 30,
        ])

        discount_cents = (
            subtotal * discount_rate // 100
        )

        scenario_parts.append(
            f"A discount of {discount_rate}% "
            f"is applied to the subtotal."
        )

        reasoning_steps.append(
            f"The discount is {discount_rate}% of "
            f"{format_money(subtotal)}, which is "
            f"{format_money(discount_cents)}."
        )

    discounted_total = subtotal - discount_cents

    if difficulty == "hard":

        tax_rate = rng.choice([
            5, 10, 15, 20,
        ])

        # Round to the nearest cent, with ties rounded up.
        tax_cents = (
            discounted_total * tax_rate + 50
        ) // 100

        scenario_parts.append(
            f"A sales tax of {tax_rate}% is applied "
            f"after the discount. Round the tax to "
            f"the nearest cent, rounding half cents up."
        )

        reasoning_steps.append(
            f"The discounted subtotal is "
            f"{format_money(discounted_total)}."
        )

        reasoning_steps.append(
            f"The tax is {tax_rate}% of "
            f"{format_money(discounted_total)}, "
            f"rounded to {format_money(tax_cents)}."
        )

    total = discounted_total + tax_cents

    reasoning_steps.append(
        f"The final purchase cost is "
        f"{format_money(total)}."
    )

    if difficulty == "easy":

        operation = "calculate_change"

        payment_cents = (
            total + rng.randint(1, 100) * 100
        )

        scenario_parts.append(
            f"{person} pays "
            f"{format_money(payment_cents)}."
        )

        change = payment_cents - total

        query = (
            "How much change should be returned? "
            "Express the answer in dollars "
            "with two decimal places."
        )

        answer = format_money(change)

        reasoning_steps.append(
            f"Subtract the purchase cost from the "
            f"payment: {format_money(payment_cents)} "
            f"- {format_money(total)} = {answer}."
        )

    else:

        operation = "calculate_total"

        payment_cents = None

        query = (
            "What is the final amount to be paid? "
            "Express the answer in dollars "
            "with two decimal places."
        )

        answer = format_money(total)

    templates = build_scenario_templates(
        " ".join(scenario_parts),
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="shopping_calculations",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters={
            "operation": operation,
            "person": person,
            "items": items,
            "discount_rate": discount_rate,
            "tax_rate": tax_rate,
            "payment_cents": payment_cents,
            "tax_rounding": "nearest_cent_half_up",
        },
    )


# ============================================================
# 4. INVENTORY PROBLEMS
# ============================================================

def generate_inventory_problems(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate sequential inventory management problems."""

    resource = rng.choice(RESOURCE_TYPES)

    initial_stock = rng.randint(
        50,
        500 if difficulty == "easy" else 5_000,
    )

    current_stock = initial_stock

    transactions = []

    scenario_parts = [
        f"A warehouse initially contains "
        f"{initial_stock} usable {resource}."
    ]

    reasoning_steps = [
        f"The initial stock is {initial_stock}."
    ]

    transaction_types = [
        "received",
        "shipped",
    ]

    if difficulty in ("medium", "hard"):

        transaction_types.append(
            "damaged"
        )

    if difficulty == "hard":

        transaction_types.append(
            "returned"
        )

    for transaction_type in transaction_types:

        if transaction_type == "received":

            quantity = rng.randint(
                10,
                200,
            )

            current_stock += quantity

            scenario_parts.append(
                f"The warehouse receives "
                f"{quantity} additional usable items."
            )

        elif transaction_type == "shipped":

            quantity = rng.randint(
                1,
                max(1, current_stock // 2),
            )

            current_stock -= quantity

            scenario_parts.append(
                f"Next, {quantity} items are shipped."
            )

        elif transaction_type == "damaged":

            quantity = rng.randint(
                1,
                max(1, current_stock // 4),
            )

            current_stock -= quantity

            scenario_parts.append(
                f"Then, {quantity} remaining items "
                f"are damaged and removed from usable stock."
            )

        else:

            quantity = rng.randint(
                1,
                100,
            )

            current_stock += quantity

            scenario_parts.append(
                f"Finally, {quantity} previously sold "
                f"items are returned in usable condition."
            )

        transactions.append({
            "type": transaction_type,
            "quantity": quantity,
        })

        reasoning_steps.append(
            f"After the {transaction_type} transaction "
            f"of {quantity} items, the usable stock "
            f"is {current_stock}."
        )

    reserved = 0

    if difficulty == "hard":

        reserved = rng.randint(
            1,
            max(1, current_stock // 3),
        )

        scenario_parts.append(
            f"Of the remaining usable items, "
            f"{reserved} are reserved and unavailable "
            f"for new orders."
        )

        answer = current_stock - reserved

        reasoning_steps.append(
            f"Subtract the reserved stock: "
            f"{current_stock} - {reserved} = {answer}."
        )

        query = (
            "How many usable, unreserved items "
            "are available for new orders?"
        )

    else:

        answer = current_stock

        query = (
            "How many usable items remain "
            "in the warehouse?"
        )

    scenario_parts.append(
        "No other inventory changes occur."
    )

    reasoning_steps.append(
        f"The requested inventory quantity is {answer}."
    )

    templates = build_scenario_templates(
        " ".join(scenario_parts),
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="inventory_problems",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters={
            "resource": resource,
            "initial_stock": initial_stock,
            "transactions": transactions,
            "reserved": reserved,
        },
    )


# ============================================================
# 5. TRAVEL CALCULATIONS
# ============================================================

def generate_travel_calculations(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate exact distance, time, and speed problems."""

    person = rng.choice(PERSON_NAMES)

    segment_count = {
        "easy": 2,
        "medium": 3,
        "hard": 4,
    }[difficulty]

    segments = []

    total_distance = Fraction(0)

    driving_minutes = 0

    scenario_parts = [
        f"{person} completes a journey consisting "
        f"of {segment_count} driving segments."
    ]

    reasoning_steps = []

    for index in range(segment_count):

        speed = rng.randint(20, 120)

        duration_minutes = rng.choice([
            15, 30, 45, 60, 90, 120,
        ])

        distance = Fraction(
            speed * duration_minutes,
            60,
        )

        total_distance += distance

        driving_minutes += duration_minutes

        segments.append({
            "speed_kmh": speed,
            "duration_minutes": duration_minutes,
        })

        scenario_parts.append(
            f"Segment {index + 1}: "
            f"{speed} km/h for "
            f"{duration_minutes} minutes."
        )

        reasoning_steps.append(
            f"Segment {index + 1} covers "
            f"{speed} * {duration_minutes}/60 = "
            f"{format_fraction(distance)} km."
        )

    reasoning_steps.append(
        f"The total distance is "
        f"{format_fraction(total_distance)} km."
    )

    breaks = []

    if difficulty in ("medium", "hard"):

        breaks = [
            rng.randint(5, 45)
            for _ in range(segment_count - 1)
        ]

        for index, duration in enumerate(breaks):

            scenario_parts.append(
                f"After segment {index + 1}, "
                f"there is a stationary break "
                f"of {duration} minutes."
            )

    scenario_parts.append(
        "The stated speeds are constant within "
        "each segment, and there are no other stops."
    )

    total_minutes = (
        driving_minutes + sum(breaks)
    )

    if difficulty == "easy":

        operation = "total_distance"

        query = (
            "What is the total distance traveled "
            "in kilometers? Give an exact answer."
        )

        answer = (
            f"{format_fraction(total_distance)} km"
        )

    elif difficulty == "medium":

        operation = "total_elapsed_time"

        query = (
            "How many minutes does the entire journey "
            "take, including all breaks?"
        )

        reasoning_steps.append(
            f"The total driving time is "
            f"{driving_minutes} minutes."
        )

        reasoning_steps.append(
            f"The breaks take {sum(breaks)} minutes."
        )

        reasoning_steps.append(
            f"The total elapsed time is "
            f"{driving_minutes} + {sum(breaks)} "
            f"= {total_minutes} minutes."
        )

        answer = f"{total_minutes} minutes"

    else:

        operation = "average_speed"

        elapsed_hours = Fraction(
            total_minutes,
            60,
        )

        average_speed = (
            total_distance / elapsed_hours
        )

        query = (
            "What is the average speed over "
            "the entire journey, including all breaks? "
            "Give the exact value in km/h, "
            "using a simplified fraction if necessary."
        )

        reasoning_steps.append(
            f"The driving time is "
            f"{driving_minutes} minutes."
        )

        reasoning_steps.append(
            f"The stationary breaks take "
            f"{sum(breaks)} minutes."
        )

        reasoning_steps.append(
            f"The elapsed time is "
            f"{total_minutes} minutes, or "
            f"{format_fraction(elapsed_hours)} hours."
        )

        reasoning_steps.append(
            f"Average speed equals total distance "
            f"divided by total elapsed time: "
            f"({format_fraction(total_distance)}) / "
            f"({format_fraction(elapsed_hours)}) = "
            f"{format_fraction(average_speed)} km/h."
        )

        answer = (
            f"{format_fraction(average_speed)} km/h"
        )

    templates = build_scenario_templates(
        " ".join(scenario_parts),
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="travel_calculations",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters={
            "operation": operation,
            "person": person,
            "segments": segments,
            "breaks_minutes": breaks,
        },
    )


# ============================================================
# 6. RESOURCE ALLOCATION
# ============================================================

def generate_resource_allocation(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate constrained resource distribution problems."""

    if difficulty in ("easy", "medium"):

        resource = rng.choice(RESOURCE_TYPES)

        total = rng.randint(50, 5_000)

        group_count = rng.randint(2, 30)

        reserved = 0

        scenario_parts = [
            f"A coordinator has {total} {resource}.",

            f"The available items must be distributed "
            f"equally among {group_count} groups.",

            "Items are indivisible, and every group "
            "must receive the same number of items.",
        ]

        reasoning_steps = []

        if difficulty == "medium":

            reserved = rng.randint(
                1,
                total // 3,
            )

            scenario_parts.append(
                f"Before distribution, {reserved} items "
                f"are reserved and cannot be allocated."
            )

            reasoning_steps.append(
                f"Remove the reserved items: "
                f"{total} - {reserved} = "
                f"{total - reserved}."
            )

        available = total - reserved

        per_group, remainder = divmod(
            available,
            group_count,
        )

        reasoning_steps.append(
            f"Divide {available} available items "
            f"among {group_count} groups."
        )

        reasoning_steps.append(
            f"Each group can receive {per_group} items, "
            f"with {remainder} items remaining."
        )

        reasoning_steps.append(
            f"Check: {group_count} * {per_group} "
            f"+ {remainder} = {available}."
        )

        operation = "equal_distribution"

        query = (
            "What is the maximum number of items "
            "each group can receive, and how many "
            "items remain undistributed? "
            "Answer as two comma-separated integers: "
            "items per group, remainder."
        )

        answer = (
            f"{per_group}, {remainder}"
        )

        parameters = {
            "operation": operation,
            "resource": resource,
            "total": total,
            "reserved": reserved,
            "group_count": group_count,
        }

    else:

        operation = "maximum_complete_kits"

        resources = rng.sample(
            RESOURCE_TYPES,
            3,
        )

        requirements = {}

        available_resources = {}

        reserved_resources = {}

        capacities = {}

        scenario_parts = [
            "A coordinator is assembling identical "
            "complete supply kits.",

            "Every kit must contain the specified "
            "quantity of every resource type.",

            "Resources cannot be substituted, "
            "and incomplete kits are not allowed.",
        ]

        reasoning_steps = []

        for resource in resources:

            total = rng.randint(100, 5_000)

            reserved = rng.randint(
                1,
                total // 3,
            )

            per_kit = rng.randint(2, 30)

            usable = total - reserved

            capacity = usable // per_kit

            requirements[resource] = per_kit

            available_resources[resource] = total

            reserved_resources[resource] = reserved

            capacities[resource] = capacity

            scenario_parts.append(
                f"For {resource}, there are {total} "
                f"items in total, of which {reserved} "
                f"are reserved. Each kit requires "
                f"{per_kit} items of this type."
            )

            reasoning_steps.append(
                f"For {resource}, usable stock is "
                f"{total} - {reserved} = {usable}. "
                f"Dividing by {per_kit} gives "
                f"a capacity of {capacity} complete kits."
            )

        answer = min(
            capacities.values()
        )

        limiting_resources = [
            resource
            for resource in resources
            if capacities[resource] == answer
        ]

        reasoning_steps.append(
            "The total number of complete kits "
            "cannot exceed any individual resource capacity."
        )

        reasoning_steps.append(
            f"The limiting resources are "
            f"{', '.join(limiting_resources)}."
        )

        reasoning_steps.append(
            f"The minimum resource capacity is "
            f"{answer}, so {answer} complete kits "
            f"can be assembled."
        )

        query = (
            "What is the maximum number of "
            "complete kits that can be assembled?"
        )

        parameters = {
            "operation": operation,
            "requirements": requirements,
            "available_resources": available_resources,
            "reserved_resources": reserved_resources,
        }

    templates = build_scenario_templates(
        " ".join(scenario_parts),
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="resource_allocation",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 7. SEQUENTIAL TRANSFORMATIONS
# ============================================================

INVERSE_OPERATIONS = {
    "addition": "subtraction",
    "subtraction": "addition",
    "multiplication": "division",
    "division": "multiplication",
}


def describe_transformation(operation, operand):
    """Describe a numerical transformation."""

    if operation == "addition":
        return f"Add {operand} to the current value."

    if operation == "subtraction":
        return f"Subtract {operand} from the current value."

    if operation == "multiplication":
        return f"Multiply the current value by {operand}."

    if operation == "division":
        return f"Divide the current value by {operand}."

    raise ValueError(
        f"Unknown transformation: {operation}"
    )


def generate_sequential_transformations(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate forward and inverse transformation problems."""

    transformation_count = {
        "easy": 2,
        "medium": 4,
        "hard": 6,
    }[difficulty]

    initial_value = rng.randint(
        -100,
        500,
    )

    current_value = Fraction(initial_value)

    transformations = []

    scenario_parts = []

    forward_steps = []

    available_operations = tuple(
        ARITHMETIC_SYMBOLS
    )

    for index in range(transformation_count):

        operation = rng.choice(
            available_operations
        )

        if operation in (
            "multiplication",
            "division",
        ):

            operand = rng.randint(2, 10)

        else:

            operand = rng.randint(1, 100)

        previous_value = current_value

        current_value = apply_arithmetic_operation(
            current_value,
            operation,
            operand,
        )

        transformations.append({
            "operation": operation,
            "operand": operand,
        })

        scenario_parts.append(
            f"Transformation {index + 1}: "
            f"{describe_transformation(operation, operand)}"
        )

        forward_steps.append(
            f"Apply transformation {index + 1}: "
            f"({format_fraction(previous_value)}) "
            f"{ARITHMETIC_SYMBOLS[operation]} "
            f"{operand} = "
            f"{format_fraction(current_value)}."
        )

    transformation_text = "\n".join(
        scenario_parts
    )

    if difficulty == "hard":

        operation = "reverse_transformations"

        observed_final = current_value

        scenario = (
            "An unknown starting number undergoes "
            "the following transformations in order.\n"
            f"{transformation_text}\n"
            f"The final number is "
            f"{format_fraction(observed_final)}."
        )

        query = (
            "What was the original starting number? "
            "Give the exact value."
        )

        recovered_value = observed_final

        reasoning_steps = [
            "Reverse the transformations in the "
            "opposite order using inverse operations."
        ]

        for transformation in reversed(
            transformations
        ):

            original_operation = (
                transformation["operation"]
            )

            operand = transformation["operand"]

            inverse_operation = INVERSE_OPERATIONS[
                original_operation
            ]

            previous_value = recovered_value

            recovered_value = apply_arithmetic_operation(
                recovered_value,
                inverse_operation,
                operand,
            )

            reasoning_steps.append(
                f"Undo {original_operation}: "
                f"({format_fraction(previous_value)}) "
                f"{ARITHMETIC_SYMBOLS[inverse_operation]} "
                f"{operand} = "
                f"{format_fraction(recovered_value)}."
            )

        if recovered_value != initial_value:

            raise RuntimeError(
                "Inverse transformation recovery failed."
            )

        answer = format_fraction(
            recovered_value
        )

        reasoning_steps.append(
            f"The original number is {answer}."
        )

        parameters = {
            "operation": operation,
            "observed_final": format_fraction(
                observed_final
            ),
            "transformations": transformations,
        }

    else:

        operation = "forward_transformations"

        scenario = (
            f"Start with the number {initial_value}. "
            f"Apply the following transformations "
            f"in the stated order.\n"
            f"{transformation_text}"
        )

        query = (
            "What is the final number after all "
            "transformations? Give the exact value."
        )

        answer = format_fraction(
            current_value
        )

        reasoning_steps = forward_steps

        reasoning_steps.append(
            f"The final number is {answer}."
        )

        parameters = {
            "operation": operation,
            "initial_value": initial_value,
            "transformations": transformations,
        }

    templates = build_scenario_templates(
        scenario,
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="sequential_transformations",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 8. GENERATOR REGISTRY
# ============================================================

GENERATOR_REGISTRY = {
    "multi_step_arithmetic": generate_multi_step_arithmetic,
    "shopping_calculations": generate_shopping_calculations,
    "inventory_problems": generate_inventory_problems,
    "travel_calculations": generate_travel_calculations,
    "resource_allocation": generate_resource_allocation,
    "sequential_transformations": (
        generate_sequential_transformations
    ),
}


# ============================================================
# 9. PUBLIC GENERATION INTERFACE
# ============================================================

def generate_example(
    rng,
    family=None,
    difficulty=None,
    template_variant=None,
):
    """Generate one reproducible multi-step reasoning example."""

    if not isinstance(rng, Random):

        raise TypeError(
            "rng must be a random.Random instance."
        )

    if family is None:

        family = rng.choice(FAMILIES)

    if difficulty is None:

        difficulty = rng.choice(DIFFICULTIES)

    if family not in GENERATOR_REGISTRY:

        raise ValueError(
            f"Unknown multi-step family: {family}"
        )

    if difficulty not in DIFFICULTIES:

        raise ValueError(
            f"Unknown difficulty: {difficulty}"
        )

    if template_variant is not None:

        if type(template_variant) is not int:

            raise TypeError(
                "Template variant must be an integer."
            )

        if not 0 <= template_variant < TEMPLATES_PER_DIFFICULTY:

            raise ValueError(
                "Template variant is out of range."
            )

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
        "templates_per_difficulty": (
            TEMPLATES_PER_DIFFICULTY
        ),
        "total_template_slots": (
            len(FAMILIES)
            * len(DIFFICULTIES)
            * TEMPLATES_PER_DIFFICULTY
        ),
        "generation_method": "procedural",
        "external_datasets_used": False,
        "external_teacher_models_used": False,
        "supports_template_selection": True,
        "supports_nested_arithmetic": True,
        "supports_financial_calculations": True,
        "supports_inventory_tracking": True,
        "supports_travel_calculations": True,
        "supports_resource_allocation": True,
        "supports_inverse_transformations": True,
        "exact_fraction_arithmetic": True,
        "integer_currency_arithmetic": True,
        "floating_point_answer_arithmetic": False,
        "independent_answer_validation": "pending",
    }


# References --> ChatGPT
