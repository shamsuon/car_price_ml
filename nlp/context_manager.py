import re


def detect_intent(message: str) -> str:
    """
    Detect the user's intent from a car-related message.

    Possible intents:
        UPDATE
        COMPARE
        HYPOTHETICAL
        QUESTION
    """

    message = message.lower().strip()

    # Comparison intent
    comparison_patterns = [
        r"قارن",
        r"مقارنه",
        r"مقارنة",
        r"الفرق بين",
        r"compare",
        r"comparison",
    ]

    for pattern in comparison_patterns:
        if re.search(pattern, message):
            return "COMPARE"

    # Hypothetical intent
    hypothetical_patterns = [
        r"لو كانت",
        r"لو كان",
        r"طب لو",
        r"ماذا لو",
        r"افترض",
        r"what if",
        r"suppose",
    ]

    for pattern in hypothetical_patterns:
        if re.search(pattern, message):
            return "HYPOTHETICAL"

    # Question intent
    question_patterns = [
        r"كام سعر",
        r"ايه السعر",
        r"كم السعر",
        r"(?<!\w)ليه(?!\w)",
        r"(?<!\w)لماذا(?!\w)",
        r"(?<!\w)why(?!\w)",
        r"(?<!\w)what(?!\w)",
        r"how much",
    ]

    for pattern in question_patterns:
        if re.search(pattern, message):
            return "QUESTION"

    # Default intent
    return "UPDATE"


def merge_car_data(current_data: dict, new_data: dict) -> dict:
    """
    Merge new car information with existing car data.

    Only non-None values are applied.
    """

    merged_data = current_data.copy()

    for field, value in new_data.items():
        if value is not None:
            merged_data[field] = value

    return merged_data


def prepare_context(
    intent: str,
    current_data: dict,
    new_data: dict,
) -> dict:
    """
    Prepare car data according to the detected intent.

    UPDATE:
        Modify the original context.

    HYPOTHETICAL:
        Create a temporary scenario without modifying
        the original context.

    COMPARE:
        Keep the original context unchanged.

    QUESTION:
        Read the original context without modifying it.
    """

    original_data = current_data.copy()

    # UPDATE
    if intent == "UPDATE":

        updated_data = merge_car_data(
            original_data,
            new_data,
        )

        return {
            "intent": intent,
            "working_data": updated_data,
            "updated_context": updated_data,
            "should_update": True,
        }

    # HYPOTHETICAL
    if intent == "HYPOTHETICAL":

        scenario_data = merge_car_data(
            original_data,
            new_data,
        )

        return {
            "intent": intent,
            "working_data": scenario_data,
            "updated_context": original_data,
            "should_update": False,
        }

    # COMPARE
    if intent == "COMPARE":

        return {
            "intent": intent,
            "working_data": original_data.copy(),
            "updated_context": original_data,
            "comparison_data": new_data.copy(),
            "should_update": False,
        }

    # QUESTION
    if intent == "QUESTION":

        return {
            "intent": intent,
            "working_data": original_data.copy(),
            "updated_context": original_data,
            "should_update": False,
        }

    raise ValueError(
        f"Unsupported intent: {intent}"
    )


def extract_comparison_options(message: str) -> list:
    """
    Extract independent comparison options.

    Supported examples:

        قارن بين موديل 2020 وموديل 2022

        قارن بين كامري 2020 وكامري 2022

        قارن بين كامري 2020 ماشية 50 ألف
        وكامري 2022 ماشية 80 ألف

    Returns:

        [
            {"year": 2020},
            {"year": 2022},
        ]

        or:

        [
            {"year": 2020, "odometer": 50000},
            {"year": 2022, "odometer": 80000},
        ]
    """

    message = message.lower().strip()

    # Remove comparison prefixes.
    message = re.sub(
        r"^\s*(قارن|مقارنة|مقارنه|compare|comparison)\s+",
        "",
        message,
    )

    message = re.sub(
        r"^\s*الفرق بين\s+",
        "",
        message,
    )

    # Normalize Arabic "و" before comparison markers.
    message = re.sub(
        r"\s+و(?=\s*(?:موديل|عربية|عربيه|كامري|اكورد|تويوتا|هوندا|ford|toyota|honda|\d{4}))",
        "|||",
        message,
    )

    # Normalize "vs" / "versus".
    message = re.sub(
        r"\s+(?:vs|versus)\s+",
        "|||",
        message,
    )

    # Split comparison options.
    parts = [
        part.strip()
        for part in message.split("|||")
        if part.strip()
    ]

    options = []

    for part in parts:

        option = {}

        # ------------------------------------------
        # Year
        # ------------------------------------------

        year_match = re.search(
            r"\b(?:19|20)\d{2}\b",
            part,
        )

        if year_match:
            option["year"] = int(year_match.group())

        # ------------------------------------------
        # Odometer
        # ------------------------------------------

        # We only consider numbers that are followed
        # by an odometer unit.
        #
        # Examples:
        #   50 ألف
        #   50 الف
        #   50 آلاف
        #   50k
        #   50 km
        #   50000 km
        #   50000 كيلو
        #
        odometer_match = re.search(
            r"(\d+(?:\.\d+)?)\s*"
            r"(ألف|الف|آلاف|k|km|كيلو|كم|كيلومتر|كيلومترات)",
            part,
        )

        if odometer_match:

            number = float(
                odometer_match.group(1)
            )

            unit = odometer_match.group(2)

            if unit in [
                "ألف",
                "الف",
                "آلاف",
                "k",
            ]:
                number *= 1000

            option["odometer"] = int(number)

        # ------------------------------------------
        # Keep valid options only
        # ------------------------------------------

        if option:
            options.append(option)

    return options

def build_comparison_contexts(
    current_data: dict,
    comparison_options: list,
) -> list:
    """
    Build independent car-data contexts for comparison.

    The original context is never modified.
    """

    comparison_contexts = []

    for option in comparison_options:
        context = merge_car_data(
            current_data,
            option,
        )

        comparison_contexts.append(context)

    return comparison_contexts