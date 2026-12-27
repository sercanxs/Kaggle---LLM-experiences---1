
"""Procedural logical reasoning problem generators."""

from random import Random
from itertools import product


MODULE_VERSION = "1.0.0"

CATEGORY = "logical_reasoning"

FAMILIES = (
    "syllogisms",
    "set_operations",
    "conditional_inference",
    "ordering_problems",
    "truth_value_reasoning",
    "logical_constraints",
)

DIFFICULTIES = (
    "easy",
    "medium",
    "hard",
)

TEMPLATES_PER_DIFFICULTY = 6


# ============================================================
# 1. COMMON UTILITIES
# ============================================================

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
    """Construct a standardized logical reasoning record."""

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


def format_boolean(value):
    """Format a Boolean value consistently."""

    return "True" if value else "False"


def format_set(values):
    """Return a deterministic representation of a set."""

    values = sorted(values)

    if not values:
        return "{}"

    return "{" + ", ".join(map(str, values)) + "}"


def format_list(values):
    """Format an ordered collection."""

    return ", ".join(map(str, values))


def format_statement_list(statements):
    """Format a sequence of logical premises."""

    return "\n".join(
        f"{index + 1}. {statement}"
        for index, statement in enumerate(statements)
    )


def generate_entity_names(rng, count):
    """Generate distinct fictional entity identifiers."""

    identifiers = rng.sample(
        range(100, 100_000),
        count,
    )

    return [
        f"Entity{identifier}"
        for identifier in identifiers
    ]


def generate_class_names(rng, count):
    """Generate distinct fictional class identifiers."""

    identifiers = rng.sample(
        range(100, 100_000),
        count,
    )

    return [
        f"Class{identifier}"
        for identifier in identifiers
    ]


def build_question_templates(premises, query):
    """Construct alternative premise-based question templates."""

    premise_text = format_statement_list(premises)

    return (
        f"Consider the following premises:\n"
        f"{premise_text}\n{query}",

        f"Use the statements below to answer the question.\n"
        f"{premise_text}\n{query}",

        f"Assume all the following statements are true:\n"
        f"{premise_text}\n{query}",

        f"Given these logical conditions:\n"
        f"{premise_text}\nDetermine the answer. {query}",

        f"Analyze the following information:\n"
        f"{premise_text}\n{query}",

        f"Reason only from the supplied premises:\n"
        f"{premise_text}\n{query}",
    )


# ============================================================
# 2. SYLLOGISMS
# ============================================================

def generate_syllogisms(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate categorical deduction problems."""

    chain_length = {
        "easy": 2,
        "medium": 3,
        "hard": 5,
    }[difficulty]

    classes = generate_class_names(
        rng,
        chain_length,
    )

    entity = generate_entity_names(rng, 1)[0]

    mode = rng.choice([
        "entailed",
        "contradicted",
        "undetermined",
    ])

    implications = [
        [classes[index], classes[index + 1]]
        for index in range(len(classes) - 1)
    ]

    premises = [
        f"Every member of {source} is a member of {target}."
        for source, target in implications
    ]

    premises.append(
        f"{entity} is a member of {classes[0]}."
    )

    negative_classes = []

    if mode == "entailed":

        target_class = classes[-1]
        answer = "Yes"

    else:

        target_class = generate_class_names(rng, 1)[0]

        while target_class in classes:
            target_class = generate_class_names(rng, 1)[0]

        if mode == "contradicted":

            negative_classes.append(target_class)

            premises.append(
                f"No member of {classes[-1]} "
                f"is a member of {target_class}."
            )

            answer = "No"

        else:

            answer = "Cannot be determined"

    rng.shuffle(premises)

    query = (
        f"Is {entity} a member of {target_class}? "
        f"Answer Yes, No, or Cannot be determined."
    )

    reasoning_steps = [
        f"Step 1: {entity} belongs to {classes[0]}."
    ]

    for index, (source, target) in enumerate(
        implications,
        start=2,
    ):

        reasoning_steps.append(
            f"Step {index}: Every member of {source} "
            f"belongs to {target}, so {entity} "
            f"also belongs to {target}."
        )

    final_step = len(reasoning_steps) + 1

    if mode == "entailed":

        reasoning_steps.append(
            f"Step {final_step}: Membership in "
            f"{target_class} follows from the premises."
        )

    elif mode == "contradicted":

        reasoning_steps.append(
            f"Step {final_step}: Members of "
            f"{classes[-1]} cannot belong to "
            f"{target_class}. Therefore, {entity} "
            f"is not a member of {target_class}."
        )

    else:

        reasoning_steps.append(
            f"Step {final_step}: No premise establishes "
            f"or excludes membership in {target_class}. "
            f"The answer cannot be determined."
        )

    templates = build_question_templates(
        premises,
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="syllogisms",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning="\n".join(reasoning_steps),
        answer=answer,
        parameters={
            "entity": entity,
            "initial_class": classes[0],
            "classes": classes,
            "implications": implications,
            "excluded_from_class": classes[-1],
            "negative_classes": negative_classes,
            "target_class": target_class,
        },
    )


# ============================================================
# 3. SET OPERATIONS
# ============================================================

def generate_set_operations(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate finite set reasoning problems."""

    set_size = {
        "easy": 4,
        "medium": 6,
        "hard": 10,
    }[difficulty]

    universe_size = {
        "easy": 20,
        "medium": 50,
        "hard": 100,
    }[difficulty]

    universe = list(
        range(1, universe_size + 1)
    )

    set_a = set(
        rng.sample(universe, set_size)
    )

    set_b = set(
        rng.sample(universe, set_size)
    )

    if difficulty == "easy":

        operation = "intersection"

    elif difficulty == "medium":

        operation = rng.choice([
            "union",
            "difference",
        ])

    else:

        operation = rng.choice([
            "symmetric_difference",
            "combined_difference",
        ])

    set_c = set()

    if operation == "intersection":

        expression = "A intersection B"

        result = set_a & set_b

        reasoning = (
            f"Step 1: Compare the elements of A and B.\n"
            f"Step 2: Retain only elements present "
            f"in both sets.\n"
            f"Step 3: The intersection is "
            f"{format_set(result)}."
        )

    elif operation == "union":

        expression = "A union B"

        result = set_a | set_b

        reasoning = (
            f"Step 1: Collect all elements of A and B.\n"
            f"Step 2: Remove repeated elements.\n"
            f"Step 3: The union is "
            f"{format_set(result)}."
        )

    elif operation == "difference":

        expression = "A minus B"

        result = set_a - set_b

        reasoning = (
            f"Step 1: Start with A = "
            f"{format_set(set_a)}.\n"
            f"Step 2: Remove elements also present "
            f"in B: {format_set(set_a & set_b)}.\n"
            f"Step 3: The remaining set is "
            f"{format_set(result)}."
        )

    elif operation == "symmetric_difference":

        expression = "the symmetric difference of A and B"

        only_a = set_a - set_b
        only_b = set_b - set_a

        result = only_a | only_b

        reasoning = (
            f"Step 1: Elements exclusive to A are "
            f"{format_set(only_a)}.\n"
            f"Step 2: Elements exclusive to B are "
            f"{format_set(only_b)}.\n"
            f"Step 3: Combine these exclusive elements.\n"
            f"Step 4: The result is "
            f"{format_set(result)}."
        )

    else:

        set_c = set(
            rng.sample(universe, set_size)
        )

        expression = "(A union B) minus C"

        intermediate = set_a | set_b

        result = intermediate - set_c

        reasoning = (
            f"Step 1: Compute A union B: "
            f"{format_set(intermediate)}.\n"
            f"Step 2: Identify elements also in C: "
            f"{format_set(intermediate & set_c)}.\n"
            f"Step 3: Remove those elements.\n"
            f"Step 4: The result is "
            f"{format_set(result)}."
        )

    premises = [
        f"A = {format_set(set_a)}.",
        f"B = {format_set(set_b)}.",
    ]

    if operation == "combined_difference":

        premises.append(
            f"C = {format_set(set_c)}."
        )

    query = (
        f"Find {expression}. "
        f"List the resulting elements in ascending order "
        f"using set notation."
    )

    templates = build_question_templates(
        premises,
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="set_operations",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=format_set(result),
        parameters={
            "operation": operation,
            "set_a": sorted(set_a),
            "set_b": sorted(set_b),
            "set_c": sorted(set_c),
        },
    )


# ============================================================
# 4. CONDITIONAL INFERENCE
# ============================================================

def generate_conditional_inference(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate implication-based inference problems."""

    proposition_count = {
        "easy": 2,
        "medium": 3,
        "hard": 5,
    }[difficulty]

    propositions = [
        f"P{identifier}"
        for identifier in rng.sample(
            range(100, 100_000),
            proposition_count,
        )
    ]

    implications = [
        [propositions[index], propositions[index + 1]]
        for index in range(proposition_count - 1)
    ]

    premises = [
        f"If {source} is true, then {target} is true."
        for source, target in implications
    ]

    if difficulty == "easy":

        operation = rng.choice([
            "modus_ponens",
            "affirming_consequent",
        ])

    elif difficulty == "medium":

        operation = rng.choice([
            "modus_tollens",
            "denying_antecedent",
        ])

    else:

        operation = rng.choice([
            "modus_ponens",
            "modus_tollens",
            "affirming_consequent",
            "denying_antecedent",
        ])

    first = propositions[0]
    last = propositions[-1]

    if operation == "modus_ponens":

        known_proposition = first
        known_value = True

        target = last

        answer = "True"

        reasoning_steps = [
            f"Step 1: {first} is true."
        ]

        for index, (source, destination) in enumerate(
            implications,
            start=2,
        ):

            reasoning_steps.append(
                f"Step {index}: Since {source} is true "
                f"and implies {destination}, "
                f"{destination} must be true."
            )

    elif operation == "modus_tollens":

        known_proposition = last
        known_value = False

        target = first

        answer = "False"

        reasoning_steps = [
            f"Step 1: {last} is false."
        ]

        for index, (source, destination) in enumerate(
            reversed(implications),
            start=2,
        ):

            reasoning_steps.append(
                f"Step {index}: If {source} were true, "
                f"{destination} would be true. "
                f"Since {destination} is false, "
                f"{source} must be false."
            )

    elif operation == "affirming_consequent":

        known_proposition = last
        known_value = True

        target = first

        answer = "Cannot be determined"

        reasoning_steps = [
            f"Step 1: {last} is true.",

            f"Step 2: The implication chain establishes "
            f"that {first} being true is sufficient "
            f"for {last} being true.",

            f"Step 3: It does not establish that "
            f"{first} must be true whenever "
            f"{last} is true.",

            f"Step 4: The truth value of {first} "
            f"cannot be determined.",
        ]

    else:

        known_proposition = first
        known_value = False

        target = last

        answer = "Cannot be determined"

        reasoning_steps = [
            f"Step 1: {first} is false.",

            f"Step 2: The implication chain only "
            f"requires the consequent to be true "
            f"when the antecedent is true.",

            f"Step 3: A false antecedent does not "
            f"force its consequent to be false.",

            f"Step 4: The truth value of {last} "
            f"cannot be determined.",
        ]

    premises.append(
        f"{known_proposition} is "
        f"{format_boolean(known_value).lower()}."
    )

    rng.shuffle(premises)

    query = (
        f"What is the truth value of {target}? "
        f"Answer True, False, or Cannot be determined."
    )

    templates = build_question_templates(
        premises,
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="conditional_inference",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning="\n".join(reasoning_steps),
        answer=answer,
        parameters={
            "operation": operation,
            "propositions": propositions,
            "implications": implications,
            "known_proposition": known_proposition,
            "known_value": known_value,
            "target": target,
        },
    )


# ============================================================
# 5. ORDERING PROBLEMS
# ============================================================

def generate_ordering_problems(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate transitive ordering problems."""

    entity_count = {
        "easy": 3,
        "medium": 5,
        "hard": 8,
    }[difficulty]

    entities = generate_entity_names(
        rng,
        entity_count,
    )

    ordered_entities = entities.copy()

    rng.shuffle(ordered_entities)

    constraints = [
        [
            ordered_entities[index],
            ordered_entities[index + 1],
        ]
        for index in range(entity_count - 1)
    ]

    premises = [
        f"{first} comes before {second}."
        for first, second in constraints
    ]

    rng.shuffle(premises)

    if difficulty == "easy":

        operation = rng.choice([
            "first",
            "last",
        ])

    elif difficulty == "medium":

        operation = rng.choice([
            "position",
            "comparison",
        ])

    else:

        operation = rng.choice([
            "full_order",
            "position",
            "comparison",
        ])

    parameters = {
        "operation": operation,
        "entities": sorted(entities),
        "constraints": constraints,
    }

    if operation == "first":

        query = "Which entity comes first?"

        answer = ordered_entities[0]

    elif operation == "last":

        query = "Which entity comes last?"

        answer = ordered_entities[-1]

    elif operation == "position":

        position = rng.randint(
            1,
            entity_count,
        )

        query = (
            f"Which entity occupies position "
            f"{position}, counting from the beginning?"
        )

        answer = ordered_entities[position - 1]

        parameters["position"] = position

    elif operation == "comparison":

        first, second = rng.sample(
            entities,
            2,
        )

        query = (
            f"Which comes earlier, "
            f"{first} or {second}?"
        )

        if ordered_entities.index(first) < (
            ordered_entities.index(second)
        ):

            answer = first

        else:

            answer = second

        parameters["comparison_entities"] = [
            first,
            second,
        ]

    else:

        query = (
            "List all entities in order, "
            "from first to last, separated by commas."
        )

        answer = format_list(
            ordered_entities
        )

    reasoning = (
        f"Step 1: Interpret each premise as "
        f"a precedence constraint.\n"
        f"Step 2: Combine the constraints using "
        f"transitivity.\n"
        f"Step 3: The complete order is "
        f"{' -> '.join(ordered_entities)}.\n"
        f"Step 4: The requested answer is {answer}."
    )

    templates = build_question_templates(
        premises,
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="ordering_problems",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 6. TRUTH-VALUE REASONING
# ============================================================

def apply_boolean_operator(operator, left, right):
    """Apply a supported binary Boolean operator."""

    if operator == "AND":
        return left and right

    if operator == "OR":
        return left or right

    if operator == "XOR":
        return left != right

    raise ValueError(
        f"Unsupported Boolean operator: {operator}"
    )


def evaluate_boolean_expression(expression, values):
    """Evaluate a structured Boolean expression."""

    if isinstance(expression, str):

        return values[expression]

    operator = expression[0]

    if operator == "NOT":

        return not evaluate_boolean_expression(
            expression[1],
            values,
        )

    left = evaluate_boolean_expression(
        expression[1],
        values,
    )

    right = evaluate_boolean_expression(
        expression[2],
        values,
    )

    return apply_boolean_operator(
        operator,
        left,
        right,
    )


def render_boolean_expression(expression):
    """Render a structured Boolean expression as text."""

    if isinstance(expression, str):

        return expression

    operator = expression[0]

    if operator == "NOT":

        operand = render_boolean_expression(
            expression[1]
        )

        return f"(NOT {operand})"

    left = render_boolean_expression(
        expression[1]
    )

    right = render_boolean_expression(
        expression[2]
    )

    return f"({left} {operator} {right})"


def explain_boolean_expression(
    expression,
    values,
    steps,
):
    """Generate a bottom-up Boolean evaluation trace."""

    if isinstance(expression, str):

        return values[expression]

    operator = expression[0]

    if operator == "NOT":

        operand = explain_boolean_expression(
            expression[1],
            values,
            steps,
        )

        result = not operand

        steps.append(
            f"Evaluate "
            f"{render_boolean_expression(expression)}: "
            f"NOT {format_boolean(operand)} = "
            f"{format_boolean(result)}."
        )

        return result

    left = explain_boolean_expression(
        expression[1],
        values,
        steps,
    )

    right = explain_boolean_expression(
        expression[2],
        values,
        steps,
    )

    result = apply_boolean_operator(
        operator,
        left,
        right,
    )

    steps.append(
        f"Evaluate "
        f"{render_boolean_expression(expression)}: "
        f"{format_boolean(left)} {operator} "
        f"{format_boolean(right)} = "
        f"{format_boolean(result)}."
    )

    return result


def generate_truth_value_reasoning(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate structured Boolean reasoning problems."""

    variable_count = {
        "easy": 2,
        "medium": 3,
        "hard": 6,
    }[difficulty]

    variables = [
        f"V{identifier}"
        for identifier in rng.sample(
            range(100, 100_000),
            variable_count,
        )
    ]

    values = {
        variable: rng.choice([True, False])
        for variable in variables
    }

    operators = (
        "AND",
        "OR",
        "XOR",
    )

    if difficulty == "easy":

        expression = [
            rng.choice(["AND", "OR"]),
            variables[0],
            variables[1],
        ]

    elif difficulty == "medium":

        expression = [
            rng.choice(operators),
            [
                rng.choice(operators),
                variables[0],
                ["NOT", variables[1]],
            ],
            variables[2],
        ]

    else:

        expression = [
            rng.choice(operators),
            [
                rng.choice(operators),
                [
                    rng.choice(operators),
                    variables[0],
                    variables[1],
                ],
                ["NOT", variables[2]],
            ],
            [
                rng.choice(operators),
                variables[3],
                [
                    rng.choice(operators),
                    variables[4],
                    ["NOT", variables[5]],
                ],
            ],
        ]

    answer = evaluate_boolean_expression(
        expression,
        values,
    )

    premises = [
        f"{variable} = {format_boolean(value)}."
        for variable, value in values.items()
    ]

    premises.append(
        "XOR is true exactly when its two operands differ."
    )

    rng.shuffle(premises)

    expression_text = render_boolean_expression(
        expression
    )

    query = (
        f"Evaluate {expression_text}. "
        f"Answer True or False."
    )

    reasoning_steps = []

    explain_boolean_expression(
        expression,
        values,
        reasoning_steps,
    )

    reasoning = "\n".join(
        f"Step {index + 1}: {step}"
        for index, step in enumerate(reasoning_steps)
    )

    templates = build_question_templates(
        premises,
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="truth_value_reasoning",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=reasoning,
        answer=format_boolean(answer),
        parameters={
            "values": values,
            "expression": expression,
        },
    )


# ============================================================
# 7. LOGICAL CONSTRAINTS
# ============================================================

def satisfies_constraint(assignment, constraint):
    """Evaluate a single logical constraint."""

    constraint_type = constraint["type"]

    if constraint_type == "fixed":

        return (
            assignment[constraint["variable"]]
            == constraint["value"]
        )

    left = assignment[constraint["left"]]
    right = assignment[constraint["right"]]

    if constraint_type == "equal":

        return left == right

    if constraint_type == "different":

        return left != right

    if constraint_type == "implies":

        return (not left) or right

    raise ValueError(
        f"Unknown constraint type: {constraint_type}"
    )


def enumerate_valid_assignments(
    variables,
    constraints,
):
    """Enumerate assignments satisfying every constraint."""

    valid_assignments = []

    for values in product(
        (False, True),
        repeat=len(variables),
    ):

        assignment = dict(
            zip(variables, values)
        )

        if all(
            satisfies_constraint(
                assignment,
                constraint,
            )
            for constraint in constraints
        ):

            valid_assignments.append(
                assignment
            )

    return valid_assignments


def render_constraint(constraint):
    """Render a structured constraint as natural language."""

    constraint_type = constraint["type"]

    if constraint_type == "fixed":

        return (
            f"{constraint['variable']} must be "
            f"{format_boolean(constraint['value']).lower()}."
        )

    left = constraint["left"]
    right = constraint["right"]

    if constraint_type == "equal":

        return (
            f"{left} and {right} must have "
            f"the same truth value."
        )

    if constraint_type == "different":

        return (
            f"{left} and {right} must have "
            f"different truth values."
        )

    if constraint_type == "implies":

        return (
            f"If {left} is true, "
            f"then {right} must be true."
        )

    raise ValueError(
        f"Unknown constraint type: {constraint_type}"
    )


def generate_logical_constraints(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate finite Boolean constraint problems."""

    variable_count = {
        "easy": 2,
        "medium": 3,
        "hard": 4,
    }[difficulty]

    constraint_count = {
        "easy": 1,
        "medium": 2,
        "hard": 3,
    }[difficulty]

    variables = [
        f"B{identifier}"
        for identifier in rng.sample(
            range(100, 100_000),
            variable_count,
        )
    ]

    constraints = []

    witness = {
        variable: rng.choice([False, True])
        for variable in variables
    }

    available_constraints = []

    for variable in variables:

        available_constraints.append({
            "type": "fixed",
            "variable": variable,
            "value": witness[variable],
        })

    for left_index in range(variable_count):

        for right_index in range(
            left_index + 1,
            variable_count,
        ):

            left = variables[left_index]
            right = variables[right_index]

            relation = (
                "equal"
                if witness[left] == witness[right]
                else "different"
            )

            available_constraints.append({
                "type": relation,
                "left": left,
                "right": right,
            })

    for left in variables:

        for right in variables:

            if left == right:
                continue

            if (not witness[left]) or witness[right]:

                available_constraints.append({
                    "type": "implies",
                    "left": left,
                    "right": right,
                })

    constraints = rng.sample(
        available_constraints,
        constraint_count,
    )

    valid_assignments = enumerate_valid_assignments(
        variables,
        constraints,
    )

    if not valid_assignments:

        raise RuntimeError(
            "Generated constraints are inconsistent."
        )

    premises = [
        f"The Boolean variables are "
        f"{format_list(variables)}.",

        "Each variable can be either true or false.",
    ]

    premises.extend(
        render_constraint(constraint)
        for constraint in constraints
    )

    if difficulty == "easy":

        operation = "count_assignments"

    else:

        operation = rng.choice([
            "count_assignments",
            "forced_value",
        ])

    parameters = {
        "operation": operation,
        "variables": variables,
        "constraints": constraints,
    }

    total_assignments = 2 ** variable_count

    reasoning_steps = [
        f"Step 1: There are {variable_count} Boolean "
        f"variables, giving {total_assignments} "
        f"possible assignments.",

        f"Step 2: Evaluate every assignment against "
        f"all {constraint_count} constraints.",

        f"Step 3: Exactly {len(valid_assignments)} "
        f"assignments satisfy every constraint.",
    ]

    if operation == "count_assignments":

        query = (
            "How many distinct assignments satisfy "
            "all the constraints?"
        )

        answer = str(
            len(valid_assignments)
        )

        reasoning_steps.append(
            f"Step 4: The number of valid "
            f"assignments is {answer}."
        )

    else:

        target = rng.choice(variables)

        possible_values = {
            assignment[target]
            for assignment in valid_assignments
        }

        if possible_values == {True}:

            answer = "True"

        elif possible_values == {False}:

            answer = "False"

        else:

            answer = "Cannot be determined"

        query = (
            f"What truth value must {target} have "
            f"in every valid assignment? "
            f"Answer True, False, or Cannot be determined."
        )

        parameters["target"] = target

        if len(possible_values) == 1:

            reasoning_steps.append(
                f"Step 4: Every valid assignment "
                f"gives {target} the value {answer}."
            )

        else:

            reasoning_steps.append(
                f"Step 4: Some valid assignments give "
                f"{target} the value True, while others "
                f"give it the value False. Therefore, "
                f"its value cannot be determined."
            )

    templates = build_question_templates(
        premises,
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="logical_constraints",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning="\n".join(reasoning_steps),
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 8. GENERATOR REGISTRY
# ============================================================

GENERATOR_REGISTRY = {
    "syllogisms": generate_syllogisms,
    "set_operations": generate_set_operations,
    "conditional_inference": generate_conditional_inference,
    "ordering_problems": generate_ordering_problems,
    "truth_value_reasoning": generate_truth_value_reasoning,
    "logical_constraints": generate_logical_constraints,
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
    """Generate one reproducible logical reasoning example."""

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
            f"Unknown logical family: {family}"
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
        "supports_categorical_deduction": True,
        "supports_set_operations": True,
        "supports_conditional_inference": True,
        "supports_transitive_ordering": True,
        "supports_boolean_expressions": True,
        "supports_constraint_enumeration": True,
        "supports_undetermined_answers": True,
        "independent_answer_validation": "pending",
    }


# References --> ChatGPT
