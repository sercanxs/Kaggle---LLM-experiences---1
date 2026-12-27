
"""Procedural commonsense reasoning problem generators."""

from random import Random


MODULE_VERSION = "1.0.0"

CATEGORY = "commonsense_reasoning"

FAMILIES = (
    "temporal_reasoning",
    "spatial_relationships",
    "object_properties",
    "everyday_constraints",
    "rule_based_scenarios",
    "cause_and_effect",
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

ACTIVITIES = (
    "reading",
    "organizing documents",
    "preparing a meal",
    "cleaning a room",
    "packing a bag",
    "sorting supplies",
    "watering plants",
    "writing notes",
    "checking equipment",
    "arranging books",
    "preparing materials",
    "folding clothes",
)

OBJECT_TYPES = (
    "box",
    "container",
    "bag",
    "folder",
    "basket",
    "case",
    "tray",
    "package",
)

COLORS = (
    "red",
    "blue",
    "green",
    "yellow",
    "white",
    "black",
    "orange",
    "purple",
)

MATERIALS = (
    "wood",
    "plastic",
    "metal",
    "cardboard",
)

SIZES = (
    "small",
    "medium",
    "large",
)

RESOURCE_TYPES = (
    "notebooks",
    "pencils",
    "folders",
    "envelopes",
    "labels",
    "cards",
    "storage boxes",
    "sheets of paper",
)

DIRECTION_VECTORS = {
    "north": (0, 1),
    "south": (0, -1),
    "east": (1, 0),
    "west": (-1, 0),
}


# ============================================================
# 1. COMMON UTILITIES
# ============================================================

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
    """Construct a standardized commonsense reasoning record."""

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


def format_yes_no(value):
    """Return a standardized binary answer."""

    return "Yes" if value else "No"


def format_steps(steps):
    """Format a sequence of reasoning steps."""

    return "\n".join(
        f"Step {index + 1}: {step}"
        for index, step in enumerate(steps)
    )


def format_clock(minutes):
    """Convert minutes since midnight to a 24-hour time."""

    if not 0 <= minutes < 1440:
        raise ValueError("Time must be within one day.")

    hours, remaining_minutes = divmod(minutes, 60)

    return f"{hours:02d}:{remaining_minutes:02d}"


def format_items(items):
    """Format a collection of items deterministically."""

    items = list(items)

    if not items:
        return "None"

    return ", ".join(map(str, items))


def build_scenario_templates(scenario, query):
    """Construct six alternative scenario presentations."""

    return (
        f"{scenario}\n{query}",

        f"Consider this situation:\n"
        f"{scenario}\n{query}",

        f"Read the following scenario carefully.\n"
        f"{scenario}\n{query}",

        f"Use the information below to answer the question.\n"
        f"{scenario}\n{query}",

        f"Given the following conditions:\n"
        f"{scenario}\n{query}",

        f"Reason from the stated facts only.\n"
        f"{scenario}\n{query}",
    )


# ============================================================
# 2. TEMPORAL REASONING
# ============================================================

def generate_temporal_reasoning(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate daily scheduling and temporal reasoning problems."""

    person = rng.choice(PERSON_NAMES)

    start_time = rng.randint(
        7 * 60,
        14 * 60,
    )

    activity_count = {
        "easy": 1,
        "medium": 2,
        "hard": 3,
    }[difficulty]

    activities = rng.sample(
        ACTIVITIES,
        activity_count,
    )

    durations = [
        rng.randint(5, 60)
        for _ in activities
    ]

    gaps = [
        rng.randint(0, 20)
        for _ in range(activity_count - 1)
    ]

    finish_time = (
        start_time
        + sum(durations)
        + sum(gaps)
    )

    scenario_parts = [
        f"{person} starts at {format_clock(start_time)}."
    ]

    for index, (activity, duration) in enumerate(
        zip(activities, durations)
    ):

        scenario_parts.append(
            f"Activity {index + 1} is {activity}, "
            f"which takes {duration} minutes."
        )

        if index < len(gaps):

            scenario_parts.append(
                f"After this activity, there is a "
                f"{gaps[index]}-minute break."
            )

    scenario_parts.append(
        "The activities occur in the stated order "
        "without any additional delays or overlap."
    )

    parameters = {
        "person": person,
        "start_time": start_time,
        "activities": activities,
        "durations": durations,
        "gaps": gaps,
    }

    reasoning_steps = [
        f"The total activity duration is "
        f"{sum(durations)} minutes.",

        f"The total break duration is "
        f"{sum(gaps)} minutes.",

        f"The total elapsed time is "
        f"{sum(durations) + sum(gaps)} minutes.",

        f"Adding the elapsed time to "
        f"{format_clock(start_time)} gives "
        f"{format_clock(finish_time)}.",
    ]

    if difficulty == "hard":

        operation = "deadline_feasibility"

        deadline = finish_time + rng.randint(-45, 45)

        scenario_parts.append(
            f"The deadline is {format_clock(deadline)}."
        )

        query = (
            f"Will {person} finish all activities "
            f"at or before the deadline? "
            f"Answer Yes or No."
        )

        answer = format_yes_no(
            finish_time <= deadline
        )

        reasoning_steps.append(
            f"Compare the finish time "
            f"{format_clock(finish_time)} with the deadline "
            f"{format_clock(deadline)}. "
            f"The answer is {answer}."
        )

        parameters["deadline"] = deadline

    else:

        operation = "finish_time"

        query = (
            f"At what time will {person} finish? "
            f"Use 24-hour HH:MM format."
        )

        answer = format_clock(finish_time)

    parameters["operation"] = operation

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
        family="temporal_reasoning",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 3. SPATIAL RELATIONSHIPS
# ============================================================

def calculate_position(start, movements):
    """Calculate the final position after grid movements."""

    x, y = start

    for direction, distance in movements:

        dx, dy = DIRECTION_VECTORS[direction]

        x += dx * distance
        y += dy * distance

    return x, y


def describe_relative_direction(dx, dy):
    """Describe the relative direction between two positions."""

    if dx == 0 and dy == 0:
        return "same position"

    vertical = ""

    if dy > 0:
        vertical = "north"
    elif dy < 0:
        vertical = "south"

    horizontal = ""

    if dx > 0:
        horizontal = "east"
    elif dx < 0:
        horizontal = "west"

    return vertical + horizontal


def generate_spatial_relationships(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate spatial reasoning problems on a coordinate grid."""

    person = rng.choice(PERSON_NAMES)

    start = [
        rng.randint(-20, 20),
        rng.randint(-20, 20),
    ]

    movement_count = {
        "easy": 1,
        "medium": 3,
        "hard": 5,
    }[difficulty]

    movements = [
        [
            rng.choice(tuple(DIRECTION_VECTORS)),
            rng.randint(1, 20),
        ]
        for _ in range(movement_count)
    ]

    final_x, final_y = calculate_position(
        start,
        movements,
    )

    scenario_parts = [
        "A square grid uses east as positive x "
        "and north as positive y.",

        f"{person} starts at coordinate "
        f"({start[0]}, {start[1]}).",
    ]

    for direction, distance in movements:

        scenario_parts.append(
            f"{person} then moves {distance} "
            f"grid units {direction}."
        )

    reasoning_steps = [
        f"The starting position is "
        f"({start[0]}, {start[1]})."
    ]

    x, y = start

    for direction, distance in movements:

        dx, dy = DIRECTION_VECTORS[direction]

        x += dx * distance
        y += dy * distance

        reasoning_steps.append(
            f"Moving {distance} units {direction} "
            f"changes the position to ({x}, {y})."
        )

    parameters = {
        "person": person,
        "start": start,
        "movements": movements,
    }

    if difficulty == "hard":

        operation = "relative_direction"

        reference = [
            rng.randint(-30, 30),
            rng.randint(-30, 30),
        ]

        scenario_parts.append(
            f"A stationary marker is located at "
            f"({reference[0]}, {reference[1]})."
        )

        dx = final_x - reference[0]
        dy = final_y - reference[1]

        answer = describe_relative_direction(
            dx,
            dy,
        )

        query = (
            f"In which direction is {person} from the marker? "
            f"Answer north, south, east, west, northeast, "
            f"northwest, southeast, southwest, "
            f"or same position."
        )

        reasoning_steps.append(
            f"Relative to the marker, the horizontal "
            f"displacement is {dx} and the vertical "
            f"displacement is {dy}."
        )

        reasoning_steps.append(
            f"The relative direction is {answer}."
        )

        parameters["reference"] = reference

    else:

        operation = "final_position"

        query = (
            f"What is {person}'s final coordinate? "
            f"Use the format (x, y)."
        )

        answer = f"({final_x}, {final_y})"

    parameters["operation"] = operation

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
        family="spatial_relationships",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 4. OBJECT PROPERTIES
# ============================================================

def matches_property_conditions(obj, conditions):
    """Determine whether an object satisfies every condition."""

    for condition in conditions:

        field = condition["field"]
        operator = condition["operator"]
        value = condition["value"]

        if operator == "equal":

            if obj[field] != value:
                return False

        elif operator == "not_equal":

            if obj[field] == value:
                return False

        else:

            raise ValueError(
                f"Unknown property operator: {operator}"
            )

    return True


def generate_object_properties(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate object selection and property filtering problems."""

    object_count = {
        "easy": 3,
        "medium": 5,
        "hard": 6,
    }[difficulty]

    object_type = rng.choice(OBJECT_TYPES)

    identifiers = rng.sample(
        range(100, 10_000),
        object_count,
    )

    objects = []

    for identifier in identifiers:

        objects.append({
            "id": f"Item{identifier}",
            "color": rng.choice(COLORS),
            "material": rng.choice(MATERIALS),
            "size": rng.choice(SIZES),
        })

    witness = rng.choice(objects)

    property_values = {
        "color": COLORS,
        "material": MATERIALS,
        "size": SIZES,
    }

    fields = list(property_values)

    rng.shuffle(fields)

    condition_count = {
        "easy": 1,
        "medium": 2,
        "hard": 3,
    }[difficulty]

    conditions = []

    for index, field in enumerate(
        fields[:condition_count]
    ):

        if difficulty == "hard" and index == 2:

            excluded_value = rng.choice([
                value
                for value in property_values[field]
                if value != witness[field]
            ])

            conditions.append({
                "field": field,
                "operator": "not_equal",
                "value": excluded_value,
            })

        else:

            conditions.append({
                "field": field,
                "operator": "equal",
                "value": witness[field],
            })

    matching_ids = sorted(
        obj["id"]
        for obj in objects
        if matches_property_conditions(
            obj,
            conditions,
        )
    )

    scenario_parts = [
        f"There are {object_count} objects "
        f"of type {object_type}."
    ]

    for obj in objects:

        scenario_parts.append(
            f"{obj['id']}: color {obj['color']}, "
            f"material {obj['material']}, "
            f"size {obj['size']}."
        )

    condition_texts = []

    for condition in conditions:

        field = condition["field"]
        value = condition["value"]

        if condition["operator"] == "equal":

            condition_texts.append(
                f"{field} must be {value}"
            )

        else:

            condition_texts.append(
                f"{field} must not be {value}"
            )

    scenario_parts.append(
        "The required conditions are: "
        + "; ".join(condition_texts)
        + "."
    )

    if difficulty == "easy":

        operation = "count_matching_objects"

        query = (
            "How many objects satisfy "
            "all the required conditions?"
        )

        answer = str(len(matching_ids))

    else:

        operation = "list_matching_objects"

        query = (
            "Which objects satisfy all the required conditions? "
            "List their identifiers in lexicographic order, "
            "separated by commas."
        )

        answer = format_items(matching_ids)

    reasoning_steps = [
        "Check each object against every required condition."
    ]

    for obj in objects:

        matched = matches_property_conditions(
            obj,
            conditions,
        )

        status = (
            "satisfies all conditions"
            if matched
            else "fails at least one condition"
        )

        reasoning_steps.append(
            f"{obj['id']} {status}."
        )

    reasoning_steps.append(
        f"The matching objects are "
        f"{format_items(matching_ids)}."
    )

    reasoning_steps.append(
        f"The requested answer is {answer}."
    )

    templates = build_scenario_templates(
        "\n".join(scenario_parts),
        query,
    )

    index, question = select_template(
        rng,
        templates,
        template_variant,
    )

    return build_record(
        family="object_properties",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters={
            "operation": operation,
            "object_type": object_type,
            "objects": objects,
            "conditions": conditions,
        },
    )


# ============================================================
# 5. EVERYDAY CONSTRAINTS
# ============================================================

def generate_everyday_constraints(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate capacity and resource feasibility problems."""

    person = rng.choice(PERSON_NAMES)

    if difficulty == "easy":

        operation = "capacity_feasibility"

        resource = rng.choice(RESOURCE_TYPES)

        capacity = rng.randint(5, 100)

        required = max(
            1,
            capacity + rng.randint(-20, 20),
        )

        scenario = (
            f"{person} has a container that can hold "
            f"at most {capacity} {resource}. "
            f"The container is initially empty. "
            f"{person} needs to store {required} "
            f"{resource}. No other objects will be added."
        )

        query = (
            "Can all the items fit in the container? "
            "Answer Yes or No."
        )

        answer = format_yes_no(
            required <= capacity
        )

        reasoning_steps = [
            f"The maximum capacity is {capacity}.",
            f"The required number of items is {required}.",
            f"All items fit exactly when the required "
            f"number does not exceed the capacity.",
            f"The answer is {answer}.",
        ]

        parameters = {
            "operation": operation,
            "resource": resource,
            "capacity": capacity,
            "required": required,
        }

    elif difficulty == "medium":

        operation = "resource_availability"

        resource = rng.choice(RESOURCE_TYPES)

        group_count = rng.randint(2, 12)

        per_group = rng.randint(2, 15)

        required = group_count * per_group

        available = max(
            0,
            required + rng.randint(-30, 30),
        )

        scenario = (
            f"{person} is preparing supplies for "
            f"{group_count} groups. Each group needs "
            f"exactly {per_group} {resource}. "
            f"There are {available} {resource} available. "
            f"Each item can be assigned to only one group."
        )

        query = (
            "Are there enough items for every group? "
            "Answer Yes or No."
        )

        answer = format_yes_no(
            available >= required
        )

        reasoning_steps = [
            f"There are {group_count} groups.",

            f"Each group requires {per_group} items.",

            f"The total requirement is "
            f"{group_count} * {per_group} = {required}.",

            f"Compare the required {required} items "
            f"with the available {available} items.",

            f"The answer is {answer}.",
        ]

        parameters = {
            "operation": operation,
            "resource": resource,
            "group_count": group_count,
            "per_group": per_group,
            "available": available,
        }

    else:

        operation = "multiple_resource_feasibility"

        resources = rng.sample(
            RESOURCE_TYPES,
            3,
        )

        group_count = rng.randint(3, 20)

        requirements = {}

        available_resources = {}

        for resource in resources:

            per_group = rng.randint(1, 10)

            requirements[resource] = per_group

            total_required = (
                group_count * per_group
            )

            available_resources[resource] = max(
                0,
                total_required + rng.randint(-20, 40),
            )

        scenario_parts = [
            f"{person} is preparing complete supply kits "
            f"for {group_count} groups.",

            "Every group must receive one complete kit.",

            "Different resource types cannot substitute "
            "for one another.",
        ]

        reasoning_steps = []

        resource_checks = []

        for resource in resources:

            per_group = requirements[resource]

            available = available_resources[resource]

            required = group_count * per_group

            enough = available >= required

            resource_checks.append(enough)

            scenario_parts.append(
                f"Each kit requires {per_group} {resource}, "
                f"and {available} are available."
            )

            reasoning_steps.append(
                f"For {resource}, the total requirement "
                f"is {group_count} * {per_group} = "
                f"{required}. Available: {available}. "
                f"Sufficient: {format_yes_no(enough)}."
            )

        scenario = " ".join(scenario_parts)

        query = (
            "Can every group receive a complete kit? "
            "Answer Yes or No."
        )

        answer = format_yes_no(
            all(resource_checks)
        )

        reasoning_steps.append(
            "Every resource requirement must be satisfied."
        )

        reasoning_steps.append(
            f"The answer is {answer}."
        )

        parameters = {
            "operation": operation,
            "group_count": group_count,
            "requirements": requirements,
            "available_resources": available_resources,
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
        family="everyday_constraints",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 6. RULE-BASED SCENARIOS
# ============================================================

RULE_SCENARIOS = (
    (
        "enter a storage room",
        "has a valid access card",
        "has completed the safety briefing",
        "has a temporary authorization",
        "is subject to an access restriction",
    ),
    (
        "borrow a piece of equipment",
        "has a valid membership",
        "has completed the required training",
        "has a supervisor's authorization",
        "has an active borrowing restriction",
    ),
    (
        "reserve a meeting room",
        "has a registered account",
        "has an approved reservation request",
        "has an administrator's authorization",
        "has an active reservation restriction",
    ),
    (
        "collect a prepared package",
        "has a valid collection code",
        "has a matching registration",
        "has a staff authorization",
        "is subject to a collection restriction",
    ),
    (
        "use a shared workstation",
        "has an active account",
        "has completed the orientation",
        "has a temporary authorization",
        "has an active usage restriction",
    ),
)


def generate_rule_based_scenarios(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate permission decisions under explicit rules."""

    person = rng.choice(PERSON_NAMES)

    (
        action,
        primary_text,
        secondary_text,
        exception_text,
        restriction_text,
    ) = rng.choice(RULE_SCENARIOS)

    primary = rng.choice([True, False])

    secondary = rng.choice([True, False])

    exception = rng.choice([True, False])

    restriction = rng.choice([True, False])

    scenario_parts = [
        f"A fictional facility has explicit rules "
        f"for whether a person may {action}."
    ]

    reasoning_steps = []

    if difficulty == "easy":

        operation = "single_rule"

        scenario_parts.append(
            f"Permission is granted if and only if "
            f"the person {primary_text}."
        )

        scenario_parts.append(
            f"The statement '{person} {primary_text}' "
            f"is {str(primary).lower()}."
        )

        allowed = primary

        reasoning_steps.append(
            f"The required condition is "
            f"{str(primary).lower()}."
        )

        reasoning_steps.append(
            "Permission depends only on that condition."
        )

        parameters = {
            "operation": operation,
            "primary": primary,
        }

    elif difficulty == "medium":

        operation = "combined_rules"

        scenario_parts.append(
            f"Permission is granted if and only if "
            f"the person {primary_text} "
            f"and {secondary_text}."
        )

        scenario_parts.append(
            f"The statement '{person} {primary_text}' "
            f"is {str(primary).lower()}."
        )

        scenario_parts.append(
            f"The statement '{person} {secondary_text}' "
            f"is {str(secondary).lower()}."
        )

        allowed = primary and secondary

        reasoning_steps = [
            f"The first condition is "
            f"{str(primary).lower()}.",

            f"The second condition is "
            f"{str(secondary).lower()}.",

            "Both conditions must be true "
            "for permission to be granted.",
        ]

        parameters = {
            "operation": operation,
            "primary": primary,
            "secondary": secondary,
        }

    else:

        operation = "rules_with_exception"

        scenario_parts.append(
            f"Permission is normally granted when "
            f"the person {primary_text} "
            f"and {secondary_text}."
        )

        scenario_parts.append(
            f"A person who {exception_text} "
            f"may bypass both normal requirements."
        )

        scenario_parts.append(
            f"However, a person who {restriction_text} "
            f"is always denied permission, even with "
            f"an authorization."
        )

        scenario_parts.append(
            "No other rule affects permission."
        )

        facts = (
            (primary_text, primary),
            (secondary_text, secondary),
            (exception_text, exception),
            (restriction_text, restriction),
        )

        for fact_text, value in facts:

            scenario_parts.append(
                f"The statement '{person} {fact_text}' "
                f"is {str(value).lower()}."
            )

        normal_permission = primary and secondary

        allowed = (
            normal_permission or exception
        ) and not restriction

        reasoning_steps = [
            f"The combined normal requirements are "
            f"{str(normal_permission).lower()}.",

            f"The exception is "
            f"{str(exception).lower()}.",

            f"The overriding restriction is "
            f"{str(restriction).lower()}.",

            "Permission requires either the normal "
            "conditions or the exception, and no "
            "overriding restriction.",
        ]

        parameters = {
            "operation": operation,
            "primary": primary,
            "secondary": secondary,
            "exception": exception,
            "restriction": restriction,
        }

    answer = format_yes_no(allowed)

    reasoning_steps.append(
        f"The permission decision is {answer}."
    )

    query = (
        f"Is {person} permitted to {action}? "
        f"Answer Yes or No."
    )

    parameters["person"] = person
    parameters["action"] = action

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
        family="rule_based_scenarios",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters=parameters,
    )


# ============================================================
# 7. CAUSE AND EFFECT
# ============================================================

CAUSAL_SCENARIOS = (
    {
        "system": "an automatic garden watering system",
        "states": [
            "the timer activates",
            "the water valve opens",
            "water flows through the pipe",
            "the soil receives water",
        ],
        "blocker": "the water supply is unavailable",
    },
    {
        "system": "an automatic notification system",
        "states": [
            "an event is detected",
            "a notification is created",
            "the notification is transmitted",
            "the recipient receives the notification",
        ],
        "blocker": "the communication connection is unavailable",
    },
    {
        "system": "an automatic room lighting system",
        "states": [
            "the motion sensor activates",
            "the controller sends a signal",
            "the lighting circuit switches on",
            "the room becomes illuminated",
        ],
        "blocker": "the electrical supply is unavailable",
    },
    {
        "system": "an automatic document processing system",
        "states": [
            "a document is submitted",
            "the processing task starts",
            "the output document is created",
            "the output document becomes available",
        ],
        "blocker": "the processing service is unavailable",
    },
    {
        "system": "an automatic ventilation system",
        "states": [
            "the temperature sensor activates",
            "the controller issues a command",
            "the ventilation fan starts",
            "air moves through the ventilation duct",
        ],
        "blocker": "the fan is disconnected",
    },
    {
        "system": "an automatic sorting system",
        "states": [
            "an item reaches the sensor",
            "the sensor sends a signal",
            "the sorting mechanism activates",
            "the item reaches the assigned compartment",
        ],
        "blocker": "the sorting mechanism is unavailable",
    },
)


def generate_cause_and_effect(
    rng,
    difficulty,
    template_variant=None,
):
    """Generate deterministic causal-chain scenarios."""

    scenario_definition = rng.choice(
        CAUSAL_SCENARIOS
    )

    chain_length = {
        "easy": 2,
        "medium": 3,
        "hard": 4,
    }[difficulty]

    states = list(
        scenario_definition["states"][:chain_length]
    )

    system = scenario_definition["system"]

    initial_active = rng.choice([True, False])

    blocked = False

    blocked_edge = None

    scenario_parts = [
        f"Consider a simplified model of {system}.",

        "Only the stated mechanisms can produce "
        "the listed events.",

        "All events other than the initial event "
        "are initially absent.",
    ]

    if difficulty == "hard":

        operation = "conditional_causal_chain"

        blocked = rng.choice([True, False])

        blocked_edge = rng.randrange(
            chain_length - 1
        )

    elif difficulty == "medium":

        operation = "sequential_causal_chain"

    else:

        operation = "direct_causal_effect"

    for edge_index in range(chain_length - 1):

        source = states[edge_index]

        target = states[edge_index + 1]

        if edge_index == blocked_edge:

            blocker_text = scenario_definition["blocker"]

            scenario_parts.append(
                f"The event '{target}' occurs if and only if "
                f"'{source}' occurs and the condition "
                f"'{blocker_text}' is false."
            )

        else:

            scenario_parts.append(
                f"The event '{target}' occurs if and only if "
                f"'{source}' occurs."
            )

    scenario_parts.append(
        f"The initial event '{states[0]}' "
        f"{'occurs' if initial_active else 'does not occur'}."
    )

    if blocked_edge is not None:

        scenario_parts.append(
            f"The condition "
            f"'{scenario_definition['blocker']}' "
            f"is {str(blocked).lower()}."
        )

    scenario_parts.append(
        "Assume enough time passes for all permitted "
        "effects to occur."
    )

    active = initial_active

    reasoning_steps = [
        f"The initial event is "
        f"{'present' if active else 'absent'}."
    ]

    for edge_index in range(chain_length - 1):

        source = states[edge_index]

        target = states[edge_index + 1]

        if edge_index == blocked_edge:

            active = active and not blocked

            reasoning_steps.append(
                f"The transition from '{source}' to "
                f"'{target}' also requires the blocking "
                f"condition to be false. The blocking "
                f"condition is {str(blocked).lower()}."
            )

        reasoning_steps.append(
            f"The event '{target}' is "
            f"{'present' if active else 'absent'}."
        )

    answer = format_yes_no(active)

    reasoning_steps.append(
        f"The final event occurs: {answer}."
    )

    query = (
        f"Will the event '{states[-1]}' occur? "
        f"Answer Yes or No."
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
        family="cause_and_effect",
        difficulty=difficulty,
        template_index=index,
        question=question,
        reasoning=format_steps(reasoning_steps),
        answer=answer,
        parameters={
            "operation": operation,
            "system": system,
            "states": states,
            "initial_active": initial_active,
            "blocked": blocked,
            "blocked_edge": blocked_edge,
            "blocker": scenario_definition["blocker"],
        },
    )


# ============================================================
# 8. GENERATOR REGISTRY
# ============================================================

GENERATOR_REGISTRY = {
    "temporal_reasoning": generate_temporal_reasoning,
    "spatial_relationships": generate_spatial_relationships,
    "object_properties": generate_object_properties,
    "everyday_constraints": generate_everyday_constraints,
    "rule_based_scenarios": generate_rule_based_scenarios,
    "cause_and_effect": generate_cause_and_effect,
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
    """Generate one reproducible commonsense reasoning example."""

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
            f"Unknown commonsense family: {family}"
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
        "supports_temporal_reasoning": True,
        "supports_spatial_reasoning": True,
        "supports_property_filtering": True,
        "supports_resource_constraints": True,
        "supports_rule_exceptions": True,
        "supports_causal_chains": True,
        "explicit_scenario_assumptions": True,
        "open_world_reasoning": False,
        "independent_answer_validation": "pending",
    }


# References --> ChatGPT
