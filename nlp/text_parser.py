
import re
from pathlib import Path

import pandas as pd


# Dataset path
DATASET = Path(__file__).resolve().parent.parent / "vehicles.csv"

# Load manufacturer and model data
car_data = pd.read_csv(
    DATASET,
    usecols=["manufacturer", "model"],
    low_memory=False,
)

car_data["manufacturer"] = (
    car_data["manufacturer"]
    .astype(str)
    .str.lower()
    .str.strip()
)

car_data["model"] = (
    car_data["model"]
    .astype(str)
    .str.lower()
    .str.strip()
)


# Build manufacturer -> models dictionary
car_models = (
    car_data
    .dropna()
    .drop_duplicates()
    .groupby("manufacturer")["model"]
    .apply(list)
    .to_dict()
)


# Required fields before price prediction
REQUIRED_FIELDS = {
    "year": "سنة الصنع",
    "manufacturer": "الشركة المصنعة",
    "model": "موديل العربية",
    "odometer": "عدد الكيلومترات",
    "state": "الولاية",
}


def parse_car_message(message: str) -> dict:
    text = message.lower().strip()

    result = {
        "year": None,
        "manufacturer": None,
        "model": None,
        "condition": None,
        "cylinders": None,
        "fuel": None,
        "odometer": None,
        "title_status": None,
        "transmission": None,
        "drive": None,
        "type": None,
        "paint_color": None,
        "state": None,
    }

    # ==========================================================
    # Year
    # ==========================================================

    year_match = re.search(
        r"\b(19\d{2}|20\d{2})\b",
        text,
    )

    if year_match:
        result["year"] = int(year_match.group(1))

    # ==========================================================
    # Odometer
    # ==========================================================

    odometer_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:الف|ألف|الاف|آلاف|k|km|كيلو|كم)",
        text,
    )

    if odometer_match:
        value = float(odometer_match.group(1))

        if re.search(
            r"(الف|ألف|الاف|آلاف|k)",
            odometer_match.group(0),
        ):
            value *= 1000

        result["odometer"] = int(value)

    # ==========================================================
    # Condition
    # ==========================================================

    condition_map = {
        "excellent": ["ممتاز", "ممتازه", "ممتازة", "excellent"],
        "good": ["كويس", "كويسه", "كويسة", "جيد", "جيده", "جيدة", "good"],
        "fair": ["متوسط", "متوسطه", "متوسطة", "fair"],
        "like new": ["جديد", "جديده", "جديدة", "شبه جديد", "شبه جديدة", "like new"],
        "salvage": ["خرده", "خردة", "salvage"],
    }

    for condition, keywords in condition_map.items():
        if any(keyword in text for keyword in keywords):
            result["condition"] = condition
            break

    # ==========================================================
    # Transmission
    # ==========================================================

    if any(word in text for word in ["اوتوماتيك", "أوتوماتيك", "automatic"]):
        result["transmission"] = "automatic"

    elif any(word in text for word in ["مانيوال", "يدوي", "manual"]):
        result["transmission"] = "manual"

    # ==========================================================
    # Drive
    # ==========================================================

    if any(word in text for word in [
        "دفع امامي", "دفع أمامي", "امامي", "أمامي",
        "fwd", "front wheel drive"
    ]):
        result["drive"] = "fwd"

    elif any(word in text for word in [
        "دفع خلفي", "خلفي", "rwd", "rear wheel drive"
    ]):
        result["drive"] = "rwd"

    elif any(word in text for word in [
        "دفع رباعي", "دفع كلي", "4x4", "4wd",
        "awd", "all wheel drive"
    ]):
        result["drive"] = "4wd"

    # ==========================================================
    # Vehicle Type
    # ==========================================================

    type_map = {
        "sedan": ["سيدان", "sedan"],
        "SUV": ["suv", "اس يو في", "دفع رباعي"],
        "pickup": ["بيك اب", "بيك أب", "pickup", "وانيت"],
        "coupe": ["كوبيه", "coupe"],
        "hatchback": ["هاتشباك", "hatchback"],
        "van": ["فان", "van"],
        "truck": ["شاحنة", "شاحنه", "truck"],
        "convertible": ["كونفرتبل", "قابلة للكشف", "convertible"],
    }

    for vehicle_type, keywords in type_map.items():
        if any(keyword in text for keyword in keywords):
            result["type"] = vehicle_type
            break

    # ==========================================================
    # Paint Color
    # ==========================================================

    paint_color_map = {
        "black": ["اسود", "أسود", "اسوداء", "black"],
        "white": ["ابيض", "أبيض", "white"],
        "red": ["احمر", "أحمر", "red"],
        "blue": ["ازرق", "أزرق", "blue"],
        "silver": ["فضي", "silver"],
        "grey": ["رمادي", "gray", "grey"],
        "green": ["اخضر", "أخضر", "green"],
        "brown": ["بني", "brown"],
        "orange": ["برتقالي", "orange"],
        "yellow": ["اصفر", "أصفر", "yellow"],
        "purple": ["بنفسجي", "purple"],
    }

    for color, keywords in paint_color_map.items():
        if any(keyword in text for keyword in keywords):
            result["paint_color"] = color
            break

    # ==========================================================
    # Title Status
    # ==========================================================

    title_status_map = {
        "clean": ["clean", "نضيف", "نظيف", "سليم"],
        "salvage": ["salvage", "خرده", "خردة"],
        "rebuilt": ["rebuilt", "معاد بناؤها", "معاد بنائها", "متصلحة"],
        "parts only": ["parts only", "قطع غيار"],
        "lien": ["lien", "عليها حجز", "حجز"],
    }

    for status, keywords in title_status_map.items():
        if any(keyword in text for keyword in keywords):
            result["title_status"] = status
            break

    # ==========================================================
    # Fuel
    # ==========================================================

    if any(word in text for word in ["بنزين", "gas", "gasoline"]):
        result["fuel"] = "gas"

    elif any(word in text for word in ["ديزل", "diesel"]):
        result["fuel"] = "diesel"

    elif any(word in text for word in ["كهربا", "كهرباء", "electric"]):
        result["fuel"] = "electric"

    elif any(word in text for word in ["هايبرد", "هجين", "hybrid"]):
        result["fuel"] = "hybrid"

    # ==========================================================
    # Cylinders
    # ==========================================================

    cylinder_match = re.search(
        r"(3|4|5|6|8|10|12)\s*(سلندر|سلندرات|cylinders?|cyl)",
        text,
    )

    if cylinder_match:
        result["cylinders"] = (
            f"{cylinder_match.group(1)} cylinders"
        )

    # ==========================================================
    # Manufacturer
    # ==========================================================

    manufacturers = [
        "toyota", "honda", "bmw", "mercedes",
        "audi", "ford", "chevrolet", "nissan",
        "hyundai", "kia", "volkswagen", "lexus",
        "mazda", "jeep", "volvo", "tesla",
    ]

    manufacturer_arabic = {
        "تويوتا": "toyota",
        "هوندا": "honda",
        "بي ام دبليو": "bmw",
        "مرسيدس": "mercedes",
        "اودي": "audi",
        "أودي": "audi",
        "فورد": "ford",
        "شيفروليه": "chevrolet",
        "نيسان": "nissan",
        "هيونداي": "hyundai",
        "كيا": "kia",
        "فولكس": "volkswagen",
        "لكزس": "lexus",
        "مازدا": "mazda",
        "جيب": "jeep",
        "فولفو": "volvo",
        "تسلا": "tesla",
    }

    for arabic_name, english_name in manufacturer_arabic.items():
        if arabic_name in text:
            result["manufacturer"] = english_name
            break

    if result["manufacturer"] is None:
        for manufacturer in manufacturers:
            if manufacturer in text:
                result["manufacturer"] = manufacturer
                break

    # ==========================================================
    # Model
    # ==========================================================

    model_arabic = {
        "toyota": {
            "كامري": "camry",
            "كورولا": "corolla",
            "يارس": "yaris",
            "راف فور": "rav4",
            "راڤ فور": "rav4",
            "لاندكروزر": "land cruiser",
            "هايلاندر": "highlander",
            "برادو": "prado",
        },
        "honda": {
            "سيفيك": "civic",
            "اكورد": "accord",
            "أكورد": "accord",
            "سي آر في": "cr-v",
            "crv": "cr-v",
        },
        "bmw": {
            "الفئة الثالثة": "3 series",
            "الفئة الخامسة": "5 series",
            "الفئة السابعة": "7 series",
            "x3": "x3",
            "x5": "x5",
        },
        "mercedes": {
            "سي كلاس": "c-class",
            "اي كلاس": "e-class",
            "إي كلاس": "e-class",
            "اس كلاس": "s-class",
            "gla": "gla-class",
            "glc": "glc-class",
        },
        "ford": {
            "موستانج": "mustang",
            "اكسبلورر": "explorer",
            "إكسبلورر": "explorer",
            "اف 150": "f-150",
            "f150": "f-150",
        },
        "chevrolet": {
            "كروز": "cruze",
            "ماليبو": "malibu",
            "تاهو": "tahoe",
            "سوبربان": "suburban",
        },
        "nissan": {
            "صني": "sentra",
            "باترول": "patrol",
            "قشقاي": "qashqai",
            "اكس تريل": "x-trail",
            "إكس تريل": "x-trail",
        },
        "hyundai": {
            "النترا": "elantra",
            "إلنترا": "elantra",
            "توسان": "tucson",
            "سانتافي": "santa fe",
            "سانتا في": "santa fe",
        },
        "kia": {
            "سيراتو": "forte",
            "سبورتاج": "sportage",
            "ريو": "rio",
            "سورينتو": "sorento",
        },
    }

    if result["manufacturer"]:
        manufacturer = result["manufacturer"]

        arabic_models = model_arabic.get(manufacturer, {})

        for arabic_model, english_model in sorted(
            arabic_models.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        ):
            if arabic_model in text:
                result["model"] = english_model
                break

        if result["model"] is None:
            models = car_models.get(manufacturer, [])

            models = sorted(models, key=len, reverse=True)

            for model in models:
                if re.search(
                    rf"\b{re.escape(model)}\b",
                    text,
                ):
                    result["model"] = model
                    break

    # ==========================================================
    # State
    # ==========================================================

    state_map = {
    # California
    "california": "ca",
    "calif": "ca",
    "كاليفورنيا": "ca",

    # Texas
    "texas": "tx",
    "تكساس": "tx",

    # Florida
    "florida": "fl",
    "فلوريدا": "fl",

    # New York
    "new york": "ny",
    "نيويورك": "ny",

    # Ohio
    "ohio": "oh",
    "اوهايو": "oh",
    "أوهايو": "oh",

    # Illinois
    "illinois": "il",
    "إلينوي": "il",
    "ايلينوي": "il",

    # Georgia
    "georgia": "ga",
    "جورجيا": "ga",

    # Michigan
    "michigan": "mi",
    "ميشيغان": "mi",

    # Virginia
    "virginia": "va",
    "فرجينيا": "va",

    # Washington
    "washington": "wa",
    "واشنطن": "wa",

    # North Carolina
    "north carolina": "nc",
    "كارولاينا الشمالية": "nc",

    # South Carolina
    "south carolina": "sc",
    "كارولاينا الجنوبية": "sc",

    # Colorado
    "colorado": "co",
    "كولورادو": "co",

    # Tennessee
    "tennessee": "tn",
    "تينيسي": "tn",

    # Maryland
    "maryland": "md",
    "ماريلاند": "md",

    # Pennsylvania
    "pennsylvania": "pa",
    "بنسلفانيا": "pa",
}

    for state_name, state_code in state_map.items():
        if state_name in text:
            result["state"] = state_code
            break

    return result


# ==========================================================
# Missing Fields Validation
# ==========================================================

def get_missing_fields(car_data: dict) -> list:
    missing_fields = []

    for field, arabic_name in REQUIRED_FIELDS.items():
        if car_data.get(field) is None:
            missing_fields.append(arabic_name)

    return missing_fields


# ==========================================================
# Testing
# ==========================================================

if __name__ == "__main__":

    message = (
        "عايز اعرف سعر تويوتا كامري 2018 سيدان "
        "لونها ابيض حالتها ممتازة وماشية 60 ألف "
        "وأوتوماتيك وبنزين و4 سلندر ودفع امامي "
        "والعنوان نضيف في California"
    )

    result = parse_car_message(message)

    print("Input:")
    print(message)

    print("\nExtracted data:")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nMissing fields:")
    print(get_missing_fields(result))
