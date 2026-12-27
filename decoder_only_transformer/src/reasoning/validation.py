"""Independent validation for procedural reasoning records."""

import json
import re

from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from itertools import product
from operator import add, sub, mul, truediv


MODULE_VERSION = "1.0.2"

REQUIRED_FIELDS = {
    "category",
    "family",
    "difficulty",
    "template_id",
    "question",
    "reasoning",
    "answer",
    "parameters",
}

DIFFICULTIES = {
    "easy",
    "medium",
    "hard",
}

SPECIAL_TOKENS = (
    "[PAD]",
    "[BOS]",
    "[EOS]",
    "[UNK]",
)

CATEGORY_FAMILIES = {
    "mathematical_reasoning": (
        "arithmetic",
        "fractions",
        "percentages",
        "linear_equations",
        "ratios",
        "unit_conversions",
    ),
    "logical_reasoning": (
        "syllogisms",
        "set_operations",
        "conditional_inference",
        "ordering_problems",
        "truth_value_reasoning",
        "logical_constraints",
    ),
    "commonsense_reasoning": (
        "temporal_reasoning",
        "spatial_relationships",
        "object_properties",
        "everyday_constraints",
        "rule_based_scenarios",
        "cause_and_effect",
    ),
    "multi_step_reasoning": (
        "multi_step_arithmetic",
        "shopping_calculations",
        "inventory_problems",
        "travel_calculations",
        "resource_allocation",
        "sequential_transformations",
    ),
}

OPERATORS = {
    "addition": add,
    "subtraction": sub,
    "multiplication": mul,
    "division": truediv,
}


# ============================================================
# 1. INDEPENDENT VALIDATION UTILITIES
# ============================================================

def require(condition, message):
    """Raise an explicit validation error."""

    if not condition:
        raise ValueError(message)


def numeric_text(value):
    """Return a canonical exact numeric answer."""

    return str(Fraction(value))


def yes_no(value):
    """Return a canonical binary answer."""

    return "Yes" if value else "No"


def boolean_text(value):
    """Return a canonical Boolean answer."""

    return str(bool(value))


def set_text(values):
    """Return a canonical finite set representation."""

    return "{" + ", ".join(
        str(value)
        for value in sorted(values)
    ) + "}"


def list_text(values):
    """Return a canonical ordered list representation."""

    return ", ".join(map(str, values))


def money_text(cents):
    """Convert exact cents into a currency representation."""

    amount = Decimal(cents) / Decimal(100)

    return f"${amount:.2f}"


def clock_text(minutes):
    """Convert minutes since midnight into clock notation."""

    require(
        0 <= minutes < 1440,
        "Clock value is outside the supported day.",
    )

    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def calculate_operation(operation, left, right):
    """Evaluate an arithmetic operation independently."""

    require(
        operation in OPERATORS,
        f"Unsupported operation: {operation}",
    )

    return OPERATORS[operation](
        Fraction(left),
        Fraction(right),
    )


def determine_boolean_answer(values):
    """Determine whether a Boolean value is logically forced."""

    values = set(values)

    require(
        bool(values),
        "No satisfying logical assignments exist.",
    )

    if len(values) == 1:
        return boolean_text(next(iter(values)))

    return "Cannot be determined"


# ============================================================
# 2. MATHEMATICAL REASONING VALIDATORS
# ============================================================

def solve_arithmetic(p):
    """Recalculate integer arithmetic."""

    return numeric_text(
        calculate_operation(
            p["operation"],
            p["a"],
            p["b"],
        )
    )


def solve_fractions(p):
    """Recalculate exact fraction arithmetic."""

    first = Fraction(
        p["numerator_1"],
        p["denominator_1"],
    )

    second = Fraction(
        p["numerator_2"],
        p["denominator_2"],
    )

    return numeric_text(
        calculate_operation(
            p["operation"],
            first,
            second,
        )
    )


def solve_percentages(p):
    """Solve direct and reverse percentage problems."""

    operation = p["operation"]

    rate = Fraction(p["rate"], 100)

    if operation == "percentage_of":
        result = p["base"] * rate

    elif operation == "increase":
        result = p["base"] * (1 + rate)

    elif operation == "decrease":
        result = p["base"] * (1 - rate)

    elif operation == "reverse_increase":
        result = Fraction(p["final"]) / (1 + rate)

    elif operation == "reverse_decrease":
        result = Fraction(p["final"]) / (1 - rate)

    else:
        raise ValueError(
            f"Unsupported percentage operation: {operation}"
        )

    return numeric_text(result)


def solve_linear_equations(p):
    """Solve and verify a linear equation."""

    coefficient = p["a"] - p["c"]

    require(
        coefficient != 0,
        "Linear equation does not have a unique solution.",
    )

    solution = Fraction(
        p["d"] - p["b"],
        coefficient,
    )

    left = p["a"] * solution + p["b"]

    right = p["c"] * solution + p["d"]

    require(
        left == right,
        "Linear equation substitution failed.",
    )

    return numeric_text(solution)


def solve_ratios(p):
    """Solve ratio and proportional distribution problems."""

    operation = p["operation"]

    if operation == "simplification":

        ratio = Fraction(p["a"], p["b"])

        return (
            f"{ratio.numerator}:{ratio.denominator}"
        )

    if operation == "proportional_scaling":

        return numeric_text(
            Fraction(
                p["b"] * p["c"],
                p["a"],
            )
        )

    if operation == "ratio_distribution":

        parts = p["ratio_parts"]

        total = p["total"]

        shares = [
            Fraction(total * part, sum(parts))
            for part in parts
        ]

        require(
            sum(shares) == total,
            "Ratio distribution does not preserve the total.",
        )

        return list_text(shares)

    raise ValueError(
        f"Unsupported ratio operation: {operation}"
    )


def solve_unit_conversions(p):
    """Verify unit factors and calculate exact conversions."""

    conversion_factors = {
        ("km", "m"): 1000,
        ("m", "cm"): 100,
        ("m", "mm"): 1000,
        ("cm", "mm"): 10,
        ("kg", "g"): 1000,
        ("g", "mg"): 1000,
        ("L", "mL"): 1000,
        ("l", "ml"): 1000,
        ("hours", "minutes"): 60,
        ("minutes", "seconds"): 60,
        ("days", "hours"): 24,
        ("weeks", "days"): 7,
        ("h", "min"): 60,
        ("min", "s"): 60,
        ("h", "s"): 3600,
        ("day", "hour"): 24,
        ("hour", "minute"): 60,
        ("minute", "second"): 60,
        ("kilometers", "meters"): 1000,
        ("meters", "centimeters"): 100,
        ("centimeters", "millimeters"): 10,
        ("kilograms", "grams"): 1000,
        ("grams", "milligrams"): 1000,
        ("liters", "milliliters"): 1000,
    }

    pair = (
        p["large_unit"],
        p["small_unit"],
    )

    require(
        pair in conversion_factors,
        f"Unsupported unit conversion pair: {pair}",
    )

    factor = conversion_factors[pair]

    require(
        p["factor"] == factor,
        "Incorrect unit conversion factor.",
    )

    operation = p["operation"]

    if operation == "large_to_small":

        result = p["quantity"] * factor

        unit = p["small_unit"]

    elif operation == "small_to_large":

        result = Fraction(
            p["quantity"],
            factor,
        )

        unit = p["large_unit"]

    elif operation == "mixed_to_small":

        result = (
            p["major_quantity"] * factor
            + p["minor_quantity"]
        )

        unit = p["small_unit"]

    else:

        raise ValueError(
            f"Unsupported conversion operation: {operation}"
        )

    return f"{numeric_text(result)} {unit}"


# ============================================================
# 3. LOGICAL REASONING VALIDATORS
# ============================================================

def solve_syllogisms(p):
    """Evaluate categorical entailment by exhaustive models."""

    classes = sorted(
        set(p["classes"])
        | set(p["negative_classes"])
        | {p["target_class"]}
    )

    possible_values = []

    for values in product(
        (False, True),
        repeat=len(classes),
    ):

        assignment = dict(zip(classes, values))

        if not assignment[p["initial_class"]]:
            continue

        if any(
            assignment[source]
            and not assignment[target]
            for source, target in p["implications"]
        ):
            continue

        if any(
            assignment[p["excluded_from_class"]]
            and assignment[excluded]
            for excluded in p["negative_classes"]
        ):
            continue

        possible_values.append(
            assignment[p["target_class"]]
        )

    result = determine_boolean_answer(
        possible_values
    )

    return {
        "True": "Yes",
        "False": "No",
        "Cannot be determined": "Cannot be determined",
    }[result]


def solve_set_operations(p):
    """Solve set operations using membership predicates."""

    a = set(p["set_a"])
    b = set(p["set_b"])
    c = set(p["set_c"])

    universe = a | b | c

    operation = p["operation"]

    predicates = {
        "intersection": (
            lambda x: x in a and x in b
        ),
        "union": (
            lambda x: x in a or x in b
        ),
        "difference": (
            lambda x: x in a and x not in b
        ),
        "symmetric_difference": (
            lambda x: (x in a) != (x in b)
        ),
        "combined_difference": (
            lambda x: (
                x in a or x in b
            ) and x not in c
        ),
    }

    require(
        operation in predicates,
        "Unsupported set operation.",
    )

    predicate = predicates[operation]

    return set_text(
        value
        for value in universe
        if predicate(value)
    )


def solve_conditional_inference(p):
    """Evaluate implications through exhaustive truth assignments."""

    propositions = p["propositions"]

    possible_values = []

    for values in product(
        (False, True),
        repeat=len(propositions),
    ):

        assignment = dict(
            zip(propositions, values)
        )

        if (
            assignment[p["known_proposition"]]
            != p["known_value"]
        ):
            continue

        if any(
            assignment[source]
            and not assignment[target]
            for source, target in p["implications"]
        ):
            continue

        possible_values.append(
            assignment[p["target"]]
        )

    return determine_boolean_answer(
        possible_values
    )


def solve_ordering_problems(p):
    """Recover a unique order using topological sorting."""

    entities = set(p["entities"])

    remaining = entities.copy()

    constraints = p["constraints"]

    order = []

    while remaining:

        candidates = sorted(
            entity
            for entity in remaining
            if not any(
                target == entity
                and source in remaining
                for source, target in constraints
            )
        )

        require(
            len(candidates) == 1,
            "Ordering constraints do not define a unique order.",
        )

        selected = candidates[0]

        order.append(selected)

        remaining.remove(selected)

    operation = p["operation"]

    if operation == "first":
        return order[0]

    if operation == "last":
        return order[-1]

    if operation == "position":
        return order[p["position"] - 1]

    if operation == "comparison":

        return min(
            p["comparison_entities"],
            key=order.index,
        )

    if operation == "full_order":
        return list_text(order)

    raise ValueError(
        f"Unsupported ordering operation: {operation}"
    )


def evaluate_boolean_tree(expression, values):
    """Evaluate a Boolean expression using integer truth values."""

    if isinstance(expression, str):
        return int(values[expression])

    operator = expression[0]

    left = evaluate_boolean_tree(
        expression[1],
        values,
    )

    if operator == "NOT":
        return 1 - left

    right = evaluate_boolean_tree(
        expression[2],
        values,
    )

    if operator == "AND":
        return left * right

    if operator == "OR":
        return max(left, right)

    if operator == "XOR":
        return (left + right) % 2

    raise ValueError(
        f"Unsupported Boolean operator: {operator}"
    )


def solve_truth_value_reasoning(p):
    """Recalculate a structured Boolean expression."""

    return boolean_text(
        evaluate_boolean_tree(
            p["expression"],
            p["values"],
        )
    )


def constraint_is_valid(assignment, constraint):
    """Independently evaluate a Boolean constraint."""

    kind = constraint["type"]

    if kind == "fixed":

        return (
            assignment[constraint["variable"]]
            == int(constraint["value"])
        )

    left = assignment[constraint["left"]]

    right = assignment[constraint["right"]]

    if kind == "equal":
        return left - right == 0

    if kind == "different":
        return left + right == 1

    if kind == "implies":
        return left <= right

    raise ValueError(
        f"Unsupported constraint: {kind}"
    )


def solve_logical_constraints(p):
    """Enumerate the complete finite Boolean solution space."""

    variables = p["variables"]

    valid_assignments = []

    for mask in range(2 ** len(variables)):

        assignment = {
            variable: (mask >> index) & 1
            for index, variable in enumerate(variables)
        }

        if all(
            constraint_is_valid(
                assignment,
                constraint,
            )
            for constraint in p["constraints"]
        ):

            valid_assignments.append(
                assignment
            )

    require(
        bool(valid_assignments),
        "Generated constraints are unsatisfiable.",
    )

    operation = p["operation"]

    if operation == "count_assignments":
        return str(len(valid_assignments))

    if operation == "forced_value":

        return determine_boolean_answer(
            assignment[p["target"]]
            for assignment in valid_assignments
        )

    raise ValueError(
        f"Unsupported constraint operation: {operation}"
    )


# ============================================================
# 4. COMMONSENSE REASONING VALIDATORS
# ============================================================

def solve_temporal_reasoning(p):
    """Recalculate elapsed time and deadline feasibility."""

    finish = (
        p["start_time"]
        + sum(p["durations"])
        + sum(p["gaps"])
    )

    operation = p["operation"]

    if operation == "finish_time":
        return clock_text(finish)

    if operation == "deadline_feasibility":
        return yes_no(finish <= p["deadline"])

    raise ValueError(
        f"Unsupported temporal operation: {operation}"
    )


def solve_spatial_relationships(p):
    """Calculate displacement using directional totals."""

    totals = Counter()

    for direction, distance in p["movements"]:

        require(
            direction in {
                "north", "south", "east", "west"
            },
            "Invalid movement direction.",
        )

        totals[direction] += distance

    x = (
        p["start"][0]
        + totals["east"]
        - totals["west"]
    )

    y = (
        p["start"][1]
        + totals["north"]
        - totals["south"]
    )

    operation = p["operation"]

    if operation == "final_position":
        return f"({x}, {y})"

    if operation == "relative_direction":

        dx = x - p["reference"][0]

        dy = y - p["reference"][1]

        direction_map = {
            (0, 0): "same position",
            (0, 1): "north",
            (0, -1): "south",
            (1, 0): "east",
            (-1, 0): "west",
            (1, 1): "northeast",
            (-1, 1): "northwest",
            (1, -1): "southeast",
            (-1, -1): "southwest",
        }

        sign_x = (dx > 0) - (dx < 0)

        sign_y = (dy > 0) - (dy < 0)

        return direction_map[
            (sign_x, sign_y)
        ]

    raise ValueError(
        f"Unsupported spatial operation: {operation}"
    )


def solve_object_properties(p):
    """Filter objects using independent property intersections."""

    candidates = {
        obj["id"]
        for obj in p["objects"]
    }

    for condition in p["conditions"]:

        field = condition["field"]

        value = condition["value"]

        matching = {
            obj["id"]
            for obj in p["objects"]
            if obj[field] == value
        }

        if condition["operator"] == "equal":

            candidates.intersection_update(
                matching
            )

        elif condition["operator"] == "not_equal":

            candidates.difference_update(
                matching
            )

        else:

            raise ValueError(
                "Unsupported object property operator."
            )

    operation = p["operation"]

    if operation == "count_matching_objects":
        return str(len(candidates))

    if operation == "list_matching_objects":

        return (
            list_text(sorted(candidates))
            if candidates
            else "None"
        )

    raise ValueError(
        f"Unsupported object operation: {operation}"
    )


def solve_everyday_constraints(p):
    """Verify capacity and resource feasibility."""

    operation = p["operation"]

    if operation == "capacity_feasibility":

        return yes_no(
            p["capacity"] >= p["required"]
        )

    if operation == "resource_availability":

        capacity = (
            p["available"] // p["per_group"]
        )

        return yes_no(
            capacity >= p["group_count"]
        )

    if operation == "multiple_resource_feasibility":

        capacities = [
            p["available_resources"][resource]
            // required
            for resource, required
            in p["requirements"].items()
        ]

        return yes_no(
            min(capacities) >= p["group_count"]
        )

    raise ValueError(
        f"Unsupported everyday operation: {operation}"
    )


def solve_rule_based_scenarios(p):
    """Evaluate explicit permission rules and priorities."""

    operation = p["operation"]

    if operation == "single_rule":
        return yes_no(p["primary"])

    if operation == "combined_rules":

        return yes_no(
            sum([
                p["primary"],
                p["secondary"],
            ]) == 2
        )

    if operation == "rules_with_exception":

        if p["restriction"]:
            return "No"

        if p["exception"]:
            return "Yes"

        return yes_no(
            sum([
                p["primary"],
                p["secondary"],
            ]) == 2
        )

    if operation in {
        "threshold_rule",
        "combined_threshold_rules",
        "threshold_rules_with_exception",
    }:
        def integer_difference(value_key, limit_key):
            value, limit = p[value_key], p[limit_key]
            require(
                type(value) is int and type(limit) is int
                and value >= 0 and limit >= 0,
                "Invalid numerical permission condition.",
            )
            return value - limit

        primary = integer_difference("primary_value", "primary_limit") >= 0
        if operation == "threshold_rule":
            return yes_no(primary)

        secondary = integer_difference("secondary_limit", "secondary_value") >= 0
        require(p["combination"] in ("and", "or"), "Unknown permission combination.")
        passed_conditions = int(primary) + int(secondary)
        needed_conditions = 2 if p["combination"] == "and" else 1
        if operation == "combined_threshold_rules":
            return yes_no(passed_conditions >= needed_conditions)

        require(type(p["restriction"]) is bool, "Invalid permission restriction.")
        exception = integer_difference("exception_value", "exception_limit") >= 0
        if p["restriction"]:
            return "No"
        if exception:
            return "Yes"
        return yes_no(passed_conditions >= needed_conditions)

    raise ValueError(
        f"Unsupported permission operation: {operation}"
    )


def solve_cause_and_effect(p):
    """Evaluate reachability through a deterministic causal chain."""

    if p.get("operation") == "timed_causal_chain":
        states = p["states"]
        delays = p["delays"]
        cutoffs = p["cutoffs"]
        start = p["start_time"]
        require(
            isinstance(states, list)
            and len(states) >= 2
            and all(isinstance(state, str) and state for state in states)
            and len(set(states)) == len(states),
            "Invalid timed causal states.",
        )
        require(
            isinstance(delays, list) and isinstance(cutoffs, list)
            and len(delays) == len(cutoffs) == len(states) - 1,
            "Timed causal transitions do not match the states.",
        )
        require(type(start) is int and start >= 0, "Invalid causal start time.")
        require(
            all(type(delay) is int and delay > 0 for delay in delays),
            "Invalid causal delay.",
        )
        require(
            all(cutoff is None or (type(cutoff) is int and cutoff >= 0)
                for cutoff in cutoffs),
            "Invalid causal cutoff.",
        )

        # Independent closed-form solver: the final event is reachable
        # exactly when every source-event prefix time meets its gate.
        reachable = all(
            cutoff is None or start + sum(delays[:edge]) <= cutoff
            for edge, cutoff in enumerate(cutoffs)
        )
        final_time = start + sum(delays)
        query = p["query_type"]
        if query == "occurrence_time":
            return str(final_time) if reachable else "Never"
        if query == "by_deadline":
            deadline = p["deadline"]
            require(type(deadline) is int and deadline >= 0, "Invalid causal deadline.")
            return yes_no(reachable and final_time <= deadline)
        raise ValueError(f"Unsupported timed causal query: {query}")

    states = p["states"]

    require(
        len(states) >= 2,
        "Causal chain is incomplete.",
    )

    edges = [
        (index, index + 1)
        for index in range(len(states) - 1)
    ]

    if p["blocked"]:

        require(
            type(p["blocked_edge"]) is int,
            "Invalid blocked causal edge.",
        )

        require(
            0 <= p["blocked_edge"] < len(edges),
            "Blocked causal edge is out of range.",
        )

        edges.remove(
            (
                p["blocked_edge"],
                p["blocked_edge"] + 1,
            )
        )

    reachable = (
        {0}
        if p["initial_active"]
        else set()
    )

    while True:

        expanded = reachable | {
            target
            for source, target in edges
            if source in reachable
        }

        if expanded == reachable:
            break

        reachable = expanded

    return yes_no(
        len(states) - 1 in reachable
    )


# ============================================================
# 5. MULTI-STEP REASONING VALIDATORS
# ============================================================

def calculate_affine_coefficients(operations):
    """Represent sequential arithmetic as an affine function."""

    coefficient = Fraction(1)

    constant = Fraction(0)

    for item in operations:

        operation = item["operation"]

        operand = Fraction(item["operand"])

        if operation == "addition":

            constant += operand

        elif operation == "subtraction":

            constant -= operand

        elif operation == "multiplication":

            coefficient *= operand

            constant *= operand

        elif operation == "division":

            require(
                operand != 0,
                "Division by zero.",
            )

            coefficient /= operand

            constant /= operand

        else:

            raise ValueError(
                f"Unsupported transformation: {operation}"
            )

    return coefficient, constant


def solve_multi_step_arithmetic(p):
    """Evaluate nested arithmetic through affine composition."""

    coefficient, constant = (
        calculate_affine_coefficients(
            p["operations"]
        )
    )

    result = (
        coefficient * p["initial_value"]
        + constant
    )

    return numeric_text(result)


def solve_shopping_calculations(p):
    """Recalculate monetary totals using decimal arithmetic."""

    subtotal = sum(
        Decimal(item["unit_price_cents"])
        * Decimal(item["quantity"])
        for item in p["items"]
    )

    discount_rate = (
        Decimal(p["discount_rate"])
        / Decimal(100)
    )

    discounted = (
        subtotal * (1 - discount_rate)
    )

    require(
        discounted == discounted.to_integral_value(),
        "Discount produces unsupported fractional cents.",
    )

    tax_rate = (
        Decimal(p["tax_rate"])
        / Decimal(100)
    )

    tax = (
        discounted * tax_rate
    ).quantize(
        Decimal("1"),
        rounding=ROUND_HALF_UP,
    )

    total = discounted + tax

    operation = p["operation"]

    if operation == "calculate_total":
        return money_text(total)

    if operation == "calculate_change":

        change = (
            Decimal(p["payment_cents"])
            - total
        )

        require(
            change >= 0,
            "Payment is insufficient.",
        )

        return money_text(change)

    raise ValueError(
        f"Unsupported shopping operation: {operation}"
    )


def solve_inventory_problems(p):
    """Recalculate inventory using signed transactions."""

    signs = {
        "received": 1,
        "returned": 1,
        "shipped": -1,
        "damaged": -1,
    }

    stock = p["initial_stock"]

    require(
        stock >= 0,
        "Initial stock is negative.",
    )

    for transaction in p["transactions"]:

        quantity = transaction["quantity"]

        require(
            quantity >= 0,
            "Negative transaction quantity.",
        )

        stock += (
            signs[transaction["type"]]
            * quantity
        )

        require(
            stock >= 0,
            "Inventory became negative.",
        )

    require(
        0 <= p["reserved"] <= stock,
        "Invalid reserved inventory.",
    )

    return str(
        stock - p["reserved"]
    )


def solve_travel_calculations(p):
    """Recalculate travel distance, time, and average speed."""

    weighted_distance = sum(
        segment["speed_kmh"]
        * segment["duration_minutes"]
        for segment in p["segments"]
    )

    elapsed_minutes = (
        sum(
            segment["duration_minutes"]
            for segment in p["segments"]
        )
        + sum(p["breaks_minutes"])
    )

    operation = p["operation"]

    if operation == "total_distance":

        distance = Fraction(
            weighted_distance,
            60,
        )

        return f"{numeric_text(distance)} km"

    if operation == "total_elapsed_time":

        return f"{elapsed_minutes} minutes"

    if operation == "average_speed":

        speed = Fraction(
            weighted_distance,
            elapsed_minutes,
        )

        return f"{numeric_text(speed)} km/h"

    raise ValueError(
        f"Unsupported travel operation: {operation}"
    )


def solve_resource_allocation(p):
    """Verify allocation results through feasibility conditions."""

    operation = p["operation"]

    if operation == "equal_distribution":

        available = (
            p["total"] - p["reserved"]
        )

        groups = p["group_count"]

        per_group = available // groups

        remainder = (
            available - per_group * groups
        )

        require(
            0 <= remainder < groups,
            "Invalid allocation remainder.",
        )

        return f"{per_group}, {remainder}"

    if operation == "maximum_complete_kits":

        capacities = []

        for resource, required in (
            p["requirements"].items()
        ):

            usable = (
                p["available_resources"][resource]
                - p["reserved_resources"][resource]
            )

            require(
                usable >= 0 and required > 0,
                "Invalid resource capacity.",
            )

            capacities.append(
                usable // required
            )

        maximum = min(capacities)

        feasible = all(
            maximum * required
            <= (
                p["available_resources"][resource]
                - p["reserved_resources"][resource]
            )
            for resource, required
            in p["requirements"].items()
        )

        next_feasible = all(
            (maximum + 1) * required
            <= (
                p["available_resources"][resource]
                - p["reserved_resources"][resource]
            )
            for resource, required
            in p["requirements"].items()
        )

        require(
            feasible and not next_feasible,
            "Allocation maximum verification failed.",
        )

        return str(maximum)

    raise ValueError(
        f"Unsupported allocation operation: {operation}"
    )


def solve_sequential_transformations(p):
    """Solve forward and reverse affine transformations."""

    coefficient, constant = (
        calculate_affine_coefficients(
            p["transformations"]
        )
    )

    operation = p["operation"]

    if operation == "forward_transformations":

        result = (
            coefficient * p["initial_value"]
            + constant
        )

    elif operation == "reverse_transformations":

        require(
            coefficient != 0,
            "Transformation is not uniquely invertible.",
        )

        observed = Fraction(
            p["observed_final"]
        )

        result = (
            observed - constant
        ) / coefficient

        require(
            coefficient * result + constant == observed,
            "Reverse transformation verification failed.",
        )

    else:

        raise ValueError(
            f"Unsupported transformation operation: {operation}"
        )

    return numeric_text(result)


# ============================================================
# 6. INDEPENDENT SOLVER REGISTRY
# ============================================================

SOLVER_REGISTRY = {
    "arithmetic": solve_arithmetic,
    "fractions": solve_fractions,
    "percentages": solve_percentages,
    "linear_equations": solve_linear_equations,
    "ratios": solve_ratios,
    "unit_conversions": solve_unit_conversions,

    "syllogisms": solve_syllogisms,
    "set_operations": solve_set_operations,
    "conditional_inference": solve_conditional_inference,
    "ordering_problems": solve_ordering_problems,
    "truth_value_reasoning": solve_truth_value_reasoning,
    "logical_constraints": solve_logical_constraints,

    "temporal_reasoning": solve_temporal_reasoning,
    "spatial_relationships": solve_spatial_relationships,
    "object_properties": solve_object_properties,
    "everyday_constraints": solve_everyday_constraints,
    "rule_based_scenarios": solve_rule_based_scenarios,
    "cause_and_effect": solve_cause_and_effect,

    "multi_step_arithmetic": solve_multi_step_arithmetic,
    "shopping_calculations": solve_shopping_calculations,
    "inventory_problems": solve_inventory_problems,
    "travel_calculations": solve_travel_calculations,
    "resource_allocation": solve_resource_allocation,
    "sequential_transformations": (
        solve_sequential_transformations
    ),
}

EXPECTED_FAMILIES = {
    family
    for families in CATEGORY_FAMILIES.values()
    for family in families
}

require(
    set(SOLVER_REGISTRY) == EXPECTED_FAMILIES,
    "Independent solver registry is incomplete.",
)


# ============================================================
# 7. SCHEMA AND CONTENT VALIDATION
# ============================================================

def validate_schema(record):
    """Validate required fields and structural consistency."""

    require(
        isinstance(record, dict),
        "Record must be a dictionary.",
    )

    require(
        REQUIRED_FIELDS.issubset(record),
        "Record is missing required fields.",
    )

    for field in REQUIRED_FIELDS - {"parameters"}:

        require(
            isinstance(record[field], str),
            f"Field {field} must be a string.",
        )

        require(
            bool(record[field].strip()),
            f"Field {field} is empty.",
        )

    require(
        isinstance(record["parameters"], dict),
        "Parameters must be a dictionary.",
    )

    require(
        bool(record["parameters"]),
        "Parameters cannot be empty.",
    )

    category = record["category"]

    family = record["family"]

    difficulty = record["difficulty"]

    require(
        category in CATEGORY_FAMILIES,
        "Unknown reasoning category.",
    )

    require(
        family in CATEGORY_FAMILIES[category],
        "Family does not belong to the category.",
    )

    require(
        difficulty in DIFFICULTIES,
        "Unknown difficulty level.",
    )

    template_pattern = (
        rf"{re.escape(family)}_"
        rf"{re.escape(difficulty)}_"
        r"00[1-6]"
    )

    require(
        re.fullmatch(
            template_pattern,
            record["template_id"],
        ) is not None,
        "Invalid template identifier.",
    )

    json.dumps(
        record,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )

    return True


def validate_content(record):
    """Check basic textual integrity without semantic claims."""

    for field in (
        "question",
        "reasoning",
        "answer",
    ):

        text = record[field]

        require(
            text == text.strip(),
            f"Unexpected boundary whitespace in {field}.",
        )

        require(
            not any(
                token in text
                for token in SPECIAL_TOKENS
            ),
            f"Embedded special token in {field}.",
        )

        require(
            "\x00" not in text,
            f"Null character in {field}.",
        )

    reasoning = record["reasoning"]

    step_numbers = [
        int(number)
        for number in re.findall(
            r"^Step (\d+):",
            reasoning,
            flags=re.MULTILINE,
        )
    ]

    require(
        bool(step_numbers),
        "Reasoning does not contain numbered steps.",
    )

    require(
        step_numbers == list(
            range(1, len(step_numbers) + 1)
        ),
        "Reasoning step numbering is inconsistent.",
    )

    return True


# ============================================================
# 8. SINGLE-RECORD VALIDATION
# ============================================================

def compute_expected_answer(record):
    """Compute an answer without using generator functions."""

    validate_schema(record)

    solver = SOLVER_REGISTRY[
        record["family"]
    ]

    return str(
        solver(record["parameters"])
    ).strip()


def validate_example(record, strict=False):
    """Validate one record and return a structured report."""

    checks = {
        "schema_valid": False,
        "content_valid": False,
        "answer_recomputed": False,
        "answer_matches": False,
        "validation_deterministic": False,
        "record_preserved": False,
    }

    errors = []

    expected_answer = None

    actual_answer = (
        record.get("answer")
        if isinstance(record, dict)
        else None
    )

    try:

        original_record = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )

        validate_schema(record)

        checks["schema_valid"] = True

        validate_content(record)

        checks["content_valid"] = True

        expected_answer = (
            compute_expected_answer(record)
        )

        checks["answer_recomputed"] = True

        checks["answer_matches"] = (
            actual_answer == expected_answer
        )

        repeated_answer = (
            compute_expected_answer(record)
        )

        checks["validation_deterministic"] = (
            expected_answer == repeated_answer
        )

        final_record = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )

        checks["record_preserved"] = (
            original_record == final_record
        )

    except Exception as error:

        errors.append(
            f"{type(error).__name__}: {error}"
        )

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    passed = (
        not failed_checks
        and not errors
    )

    report = {
        "module_version": MODULE_VERSION,
        "category": (
            record.get("category")
            if isinstance(record, dict)
            else None
        ),
        "family": (
            record.get("family")
            if isinstance(record, dict)
            else None
        ),
        "difficulty": (
            record.get("difficulty")
            if isinstance(record, dict)
            else None
        ),
        "expected_answer": expected_answer,
        "actual_answer": actual_answer,
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": failed_checks,
        "errors": errors,
        "passed": passed,
        "reasoning_semantics_verified": False,
        "question_parameter_alignment_verified": False,
        "benchmark_contamination_verified": False,
    }

    if strict and not passed:

        raise ValueError(
            "Independent validation failed: "
            + json.dumps(
                report,
                ensure_ascii=False,
            )
        )

    return report


# ============================================================
# 9. DATASET-LEVEL VALIDATION
# ============================================================

def validate_dataset(
    records,
    strict=False,
    max_failure_examples=100,
):
    """Validate a collection of procedural reasoning records."""

    require(
        type(max_failure_examples) is int
        and max_failure_examples >= 0,
        "Invalid failure example limit.",
    )

    total_records = 0

    passed_records = 0

    total_checks = 0

    passed_checks = 0

    category_counts = Counter()

    family_counts = Counter()

    difficulty_counts = Counter()

    failed_check_counts = Counter()

    failures = []

    for index, record in enumerate(records):

        total_records += 1

        report = validate_example(
            record,
            strict=False,
        )

        total_checks += report["total_checks"]

        passed_checks += report["passed_checks"]

        category_counts[
            str(report["category"])
        ] += 1

        family_counts[
            str(report["family"])
        ] += 1

        difficulty_counts[
            str(report["difficulty"])
        ] += 1

        if report["passed"]:

            passed_records += 1

        else:

            failed_check_counts.update(
                report["failed_checks"]
            )

            if len(failures) < max_failure_examples:

                failures.append({
                    "record_index": index,
                    "validation_report": report,
                })

    failed_records = (
        total_records - passed_records
    )

    passed = (
        total_records > 0
        and failed_records == 0
    )

    summary = {
        "module_version": MODULE_VERSION,
        "total_records": total_records,
        "passed_records": passed_records,
        "failed_records": failed_records,
        "record_pass_rate": (
            passed_records / total_records
            if total_records
            else 0.0
        ),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "failed_checks": (
            total_checks - passed_checks
        ),
        "category_counts": dict(category_counts),
        "family_counts": dict(family_counts),
        "difficulty_counts": dict(difficulty_counts),
        "failed_check_counts": dict(
            failed_check_counts
        ),
        "failure_examples": failures,
        "failure_examples_truncated": (
            failed_records > len(failures)
        ),
        "independent_answer_validation_passed": passed,
        "reasoning_semantics_verified": False,
        "question_parameter_alignment_verified": False,
        "benchmark_contamination_verified": False,
        "dataset_uniqueness_verified": False,
        "token_length_verified": False,
        "train_validation_overlap_verified": False,
        "passed": passed,
    }

    if strict and not passed:

        raise ValueError(
            f"Dataset validation failed: "
            f"{failed_records}/{total_records} "
            f"records failed."
        )

    return summary


# ============================================================
# 10. INDEPENDENT VALIDATOR SELF-TESTS
# ============================================================

def run_self_tests(strict=True):
    """Test independent solvers using fixed known-answer cases."""

    cases = [
        (
            "arithmetic",
            {
                "operation": "division",
                "a": 84,
                "b": 7,
            },
            "12",
        ),
        (
            "fractions",
            {
                "operation": "addition",
                "numerator_1": 1,
                "denominator_1": 3,
                "numerator_2": 1,
                "denominator_2": 6,
            },
            "1/2",
        ),
        (
            "percentages",
            {
                "operation": "reverse_increase",
                "rate": 25,
                "final": 125,
            },
            "100",
        ),
        (
            "linear_equations",
            {
                "a": 3,
                "b": 2,
                "c": 1,
                "d": 10,
            },
            "4",
        ),
        (
            "ratios",
            {
                "operation": "ratio_distribution",
                "ratio_parts": [2, 3, 5],
                "total": 100,
            },
            "20, 30, 50",
        ),
        (
            "unit_conversions",
            {
                "operation": "large_to_small",
                "quantity": 3,
                "large_unit": "km",
                "small_unit": "m",
                "factor": 1000,
            },
            "3000 m",
        ),
        (
            "syllogisms",
            {
                "classes": ["A", "B", "C"],
                "initial_class": "A",
                "implications": [
                    ["A", "B"],
                    ["B", "C"],
                ],
                "excluded_from_class": "C",
                "negative_classes": [],
                "target_class": "C",
            },
            "Yes",
        ),
        (
            "set_operations",
            {
                "operation": "symmetric_difference",
                "set_a": [1, 2, 3],
                "set_b": [2, 3, 4],
                "set_c": [],
            },
            "{1, 4}",
        ),
        (
            "conditional_inference",
            {
                "propositions": ["A", "B"],
                "implications": [["A", "B"]],
                "known_proposition": "B",
                "known_value": True,
                "target": "A",
            },
            "Cannot be determined",
        ),
        (
            "ordering_problems",
            {
                "operation": "full_order",
                "entities": ["A", "B", "C"],
                "constraints": [
                    ["B", "C"],
                    ["A", "B"],
                ],
            },
            "A, B, C",
        ),
        (
            "truth_value_reasoning",
            {
                "values": {
                    "A": True,
                    "B": False,
                },
                "expression": [
                    "AND",
                    "A",
                    ["NOT", "B"],
                ],
            },
            "True",
        ),
        (
            "logical_constraints",
            {
                "operation": "count_assignments",
                "variables": ["A", "B", "C"],
                "constraints": [
                    {
                        "type": "different",
                        "left": "A",
                        "right": "B",
                    },
                    {
                        "type": "equal",
                        "left": "B",
                        "right": "C",
                    },
                ],
            },
            "2",
        ),
        (
            "temporal_reasoning",
            {
                "operation": "finish_time",
                "start_time": 540,
                "durations": [25, 40, 15],
                "gaps": [5, 10],
            },
            "10:35",
        ),
        (
            "spatial_relationships",
            {
                "operation": "final_position",
                "start": [1, 1],
                "movements": [
                    ["east", 4],
                    ["north", 3],
                    ["west", 2],
                ],
            },
            "(3, 4)",
        ),
        (
            "object_properties",
            {
                "operation": "list_matching_objects",
                "objects": [
                    {"id": "A", "color": "red"},
                    {"id": "B", "color": "blue"},
                    {"id": "C", "color": "red"},
                ],
                "conditions": [
                    {
                        "field": "color",
                        "operator": "equal",
                        "value": "red",
                    },
                ],
            },
            "A, C",
        ),
        (
            "everyday_constraints",
            {
                "operation": "resource_availability",
                "available": 29,
                "group_count": 5,
                "per_group": 6,
            },
            "No",
        ),
        (
            "rule_based_scenarios",
            {
                "operation": "rules_with_exception",
                "primary": False,
                "secondary": False,
                "exception": True,
                "restriction": True,
            },
            "No",
        ),
        (
            "cause_and_effect",
            {
                "states": ["A", "B", "C"],
                "initial_active": True,
                "blocked": True,
                "blocked_edge": 1,
            },
            "No",
        ),
        (
            "multi_step_arithmetic",
            {
                "initial_value": 12,
                "operations": [
                    {
                        "operation": "multiplication",
                        "operand": 3,
                    },
                    {
                        "operation": "addition",
                        "operand": 8,
                    },
                    {
                        "operation": "division",
                        "operand": 2,
                    },
                ],
            },
            "22",
        ),
        (
            "shopping_calculations",
            {
                "operation": "calculate_total",
                "items": [
                    {
                        "quantity": 2,
                        "unit_price_cents": 1000,
                    },
                ],
                "discount_rate": 10,
                "tax_rate": 5,
                "payment_cents": None,
            },
            "$18.90",
        ),
        (
            "inventory_problems",
            {
                "initial_stock": 100,
                "transactions": [
                    {"type": "received", "quantity": 50},
                    {"type": "shipped", "quantity": 30},
                    {"type": "damaged", "quantity": 10},
                    {"type": "returned", "quantity": 5},
                ],
                "reserved": 15,
            },
            "100",
        ),
        (
            "travel_calculations",
            {
                "operation": "average_speed",
                "segments": [
                    {
                        "speed_kmh": 60,
                        "duration_minutes": 60,
                    },
                    {
                        "speed_kmh": 90,
                        "duration_minutes": 60,
                    },
                ],
                "breaks_minutes": [30],
            },
            "60 km/h",
        ),
        (
            "resource_allocation",
            {
                "operation": "equal_distribution",
                "total": 100,
                "reserved": 10,
                "group_count": 7,
            },
            "12, 6",
        ),
        (
            "sequential_transformations",
            {
                "operation": "reverse_transformations",
                "observed_final": "22",
                "transformations": [
                    {
                        "operation": "multiplication",
                        "operand": 3,
                    },
                    {
                        "operation": "addition",
                        "operand": 8,
                    },
                    {
                        "operation": "division",
                        "operand": 2,
                    },
                ],
            },
            "12",
        ),
    ]

    # Regression cases for every supported procedural unit pair.
    # Fixed reference factors remain independent of generator code.
    unit_reference_cases = (
        ('kilometers', 'meters', 1000),
        ('meters', 'centimeters', 100),
        ('centimeters', 'millimeters', 10),
        ('kilograms', 'grams', 1000),
        ('grams', 'milligrams', 1000),
        ('liters', 'milliliters', 1000),
        ('hours', 'minutes', 60),
        ('minutes', 'seconds', 60),
        ('days', 'hours', 24),
        ('weeks', 'days', 7),
    )

    for large_unit, small_unit, factor in unit_reference_cases:
        common = {
            "large_unit": large_unit,
            "small_unit": small_unit,
            "factor": factor,
        }
        cases.extend([
            ("unit_conversions", {
                **common, "operation": "large_to_small", "quantity": 3,
            }, f"{3 * factor} {small_unit}"),
            ("unit_conversions", {
                **common, "operation": "small_to_large", "quantity": 1,
            }, f"1/{factor} {large_unit}"),
            ("unit_conversions", {
                **common, "operation": "mixed_to_small",
                "major_quantity": 2, "minor_quantity": 1,
            }, f"{2 * factor + 1} {small_unit}"),
        ])

    # Known-answer cases for numerical rules and timed causal chains.
    for value, limit, expected in ((19, 20, "No"), (20, 20, "Yes"), (21, 20, "Yes")):
        cases.append(("rule_based_scenarios", {
            "operation": "threshold_rule",
            "primary_value": value, "primary_limit": limit,
        }, expected))

    for primary, secondary, combination, expected in (
        (10, 9, "and", "Yes"), (10, 10, "and", "Yes"),
        (9, 9, "and", "No"), (10, 11, "and", "No"),
        (9, 9, "or", "Yes"), (10, 11, "or", "Yes"),
        (9, 11, "or", "No"),
    ):
        cases.append(("rule_based_scenarios", {
            "operation": "combined_threshold_rules",
            "primary_value": primary, "primary_limit": 10,
            "secondary_value": secondary, "secondary_limit": 10,
            "combination": combination,
        }, expected))

    for primary, secondary, exception, restriction, expected in (
        (9, 11, 10, False, "Yes"),
        (9, 11, 9, False, "No"),
        (10, 10, 9, False, "Yes"),
        (10, 10, 10, True, "No"),
        (9, 11, 10, True, "No"),
    ):
        cases.append(("rule_based_scenarios", {
            "operation": "threshold_rules_with_exception",
            "primary_value": primary, "primary_limit": 10,
            "secondary_value": secondary, "secondary_limit": 10,
            "combination": "and", "exception_value": exception,
            "exception_limit": 10, "restriction": restriction,
        }, expected))

    for cutoffs, query, deadline, expected in (
        ([None, None, None], "occurrence_time", None, "34"),
        ([10, 15, 22], "occurrence_time", None, "34"),
        ([9, None, None], "occurrence_time", None, "Never"),
        ([None, 14, None], "occurrence_time", None, "Never"),
        ([None, None, 21], "occurrence_time", None, "Never"),
        ([10, 15, 22], "by_deadline", 34, "Yes"),
        ([10, 15, 22], "by_deadline", 33, "No"),
        ([9, None, None], "by_deadline", 100, "No"),
        ([None, None, None], "by_deadline", 35, "Yes"),
    ):
        parameters = {
            "operation": "timed_causal_chain",
            "states": ["A", "B", "C", "D"], "start_time": 10,
            "delays": [5, 7, 12], "cutoffs": cutoffs, "query_type": query,
        }
        if deadline is not None:
            parameters["deadline"] = deadline
        cases.append(("cause_and_effect", parameters, expected))

    results = []

    for family, parameters, expected in cases:

        actual = None

        error_message = None

        try:

            actual = SOLVER_REGISTRY[family](
                parameters
            )

            passed = actual == expected

        except Exception as error:

            passed = False

            error_message = (
                f"{type(error).__name__}: {error}"
            )

        results.append({
            "family": family,
            "expected": expected,
            "actual": actual,
            "passed": passed,
            "error": error_message,
        })

    covered_families = {
        result["family"]
        for result in results
    }

    passed_tests = sum(
        result["passed"]
        for result in results
    )

    coverage_complete = (
        covered_families == EXPECTED_FAMILIES
    )

    passed = (
        passed_tests == len(results)
        and coverage_complete
    )

    report = {
        "module_version": MODULE_VERSION,
        "total_tests": len(results),
        "passed_tests": passed_tests,
        "failed_tests": len(results) - passed_tests,
        "covered_families": len(covered_families),
        "expected_families": len(EXPECTED_FAMILIES),
        "family_coverage_complete": coverage_complete,
        "results": results,
        "passed": passed,
    }

    if strict and not passed:

        raise RuntimeError(
            "Independent validator self-tests failed."
        )

    return report


# ============================================================
# 11. MODULE METADATA
# ============================================================

def get_module_metadata():
    """Return validation capabilities and limitations."""

    return {
        "module_version": MODULE_VERSION,
        "validation_method": (
            "independent_parameter_based_recomputation"
        ),
        "supported_categories": list(
            CATEGORY_FAMILIES
        ),
        "supported_families": sorted(
            SOLVER_REGISTRY
        ),
        "total_supported_categories": len(
            CATEGORY_FAMILIES
        ),
        "total_supported_families": len(
            SOLVER_REGISTRY
        ),
        "imports_generator_modules": False,
        "uses_external_datasets": False,
        "uses_external_teacher_models": False,
        "supports_schema_validation": True,
        "supports_content_validation": True,
        "supports_independent_answer_validation": True,
        "supports_determinism_checks": True,
        "supports_record_preservation_checks": True,
        "supports_dataset_validation": True,
        "supports_self_tests": True,
        "supports_exact_fraction_arithmetic": True,
        "supports_decimal_currency_arithmetic": True,
        "supports_exhaustive_logical_validation": True,
        "supports_semantic_reasoning_validation": False,
        "supports_question_parameter_alignment": False,
        "supports_benchmark_contamination_checks": False,
    }


# References --> ChatGPT
