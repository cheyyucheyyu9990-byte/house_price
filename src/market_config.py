"""Indian real estate states/UTs, PIN tier profiles, and INR formatting helpers."""

from dataclasses import dataclass
import sys


VALID_LOCATIONS = ("Urban", "Semi-Urban", "Rural")

LOCATION_ALIASES: dict[str, str] = {
    "urban": "Urban",
    "semi-urban": "Semi-Urban",
    "semi urban": "Semi-Urban",
    "semiurban": "Semi-Urban",
    "suburban": "Semi-Urban",
    "rural": "Rural",
}

PIN_TIERS = (
    "Prime Metro Core",
    "Metro Urban",
    "Tier-2 City Hub",
    "District Town",
    "Regional / Rural PIN",
)

PIN_TIER_BASE_PRICE_INR = {
    "Prime Metro Core": 54_00_000,
    "Metro Urban": 28_00_000,
    "Tier-2 City Hub": 14_00_000,
    "District Town": 5_00_000,
    "Regional / Rural PIN": 0,
}

PIN_TIER_SQFT_ADJ_INR = {
    "Prime Metro Core": 1_150,
    "Metro Urban": 620,
    "Tier-2 City Hub": 320,
    "District Town": 120,
    "Regional / Rural PIN": 0,
}

LOCATION_BASE_PRICE_INR = {
    "Urban": 28_00_000,
    "Semi-Urban": 12_00_000,
    "Rural": 0,
}

LOCATION_PRICE_PER_SQFT_INR = {
    "Urban": 2_250,
    "Semi-Urban": 1_850,
    "Rural": 1_500,
}

BEDROOM_PRICE_INR = 2_50_000
BATHROOM_PRICE_INR = 1_50_000


@dataclass(frozen=True)
class StatePricingProfile:
    """Synthetic Indian real estate pricing parameters for a state or UT (in INR)."""

    name: str
    tier: str
    base_price_inr: int
    sqft_adj_inr: int
    default_pincode: str


STATE_PROFILES: tuple[StatePricingProfile, ...] = (
    StatePricingProfile("Andaman & Nicobar Islands", "Tier 3", 9_00_000, 120, "744101"),
    StatePricingProfile("Andhra Pradesh", "Tier 2", 12_50_000, 140, "530001"),
    StatePricingProfile("Arunachal Pradesh", "Tier 3", 4_20_000, 35, "791111"),
    StatePricingProfile("Assam", "Tier 3", 7_20_000, 75, "781001"),
    StatePricingProfile("Bihar", "Tier 3", 2_00_000, 0, "800001"),
    StatePricingProfile("Chandigarh", "Tier 1", 21_50_000, 290, "160017"),
    StatePricingProfile("Chhattisgarh", "Tier 3", 6_00_000, 55, "492001"),
    StatePricingProfile("Dadra & Nagar Haveli and Daman & Diu", "Tier 2", 11_00_000, 120, "396210"),
    StatePricingProfile("Delhi (NCR)", "Tier 1", 24_50_000, 340, "110001"),
    StatePricingProfile("Goa", "Tier 1", 22_00_000, 300, "403001"),
    StatePricingProfile("Gujarat", "Tier 1", 17_00_000, 210, "380001"),
    StatePricingProfile("Haryana", "Tier 1", 19_50_000, 250, "122001"),
    StatePricingProfile("Himachal Pradesh", "Tier 2", 10_50_000, 115, "171001"),
    StatePricingProfile("Jammu & Kashmir", "Tier 2", 9_80_000, 105, "190001"),
    StatePricingProfile("Jharkhand", "Tier 3", 5_60_000, 50, "834001"),
    StatePricingProfile("Karnataka", "Tier 1", 21_00_000, 280, "560001"),
    StatePricingProfile("Kerala", "Tier 1", 17_50_000, 220, "682001"),
    StatePricingProfile("Ladakh", "Tier 3", 6_50_000, 60, "194101"),
    StatePricingProfile("Lakshadweep", "Tier 3", 7_50_000, 80, "682555"),
    StatePricingProfile("Madhya Pradesh", "Tier 3", 8_50_000, 90, "452001"),
    StatePricingProfile("Maharashtra", "Tier 1", 25_00_000, 350, "400001"),
    StatePricingProfile("Manipur", "Tier 3", 3_80_000, 25, "795001"),
    StatePricingProfile("Meghalaya", "Tier 3", 5_00_000, 45, "793001"),
    StatePricingProfile("Mizoram", "Tier 3", 3_20_000, 15, "796001"),
    StatePricingProfile("Nagaland", "Tier 3", 3_50_000, 20, "797001"),
    StatePricingProfile("Odisha", "Tier 3", 7_80_000, 85, "751001"),
    StatePricingProfile("Puducherry", "Tier 2", 13_00_000, 150, "605001"),
    StatePricingProfile("Punjab", "Tier 2", 14_50_000, 170, "141001"),
    StatePricingProfile("Rajasthan", "Tier 2", 13_00_000, 145, "302001"),
    StatePricingProfile("Sikkim", "Tier 2", 10_00_000, 105, "737101"),
    StatePricingProfile("Tamil Nadu", "Tier 1", 18_50_000, 235, "600001"),
    StatePricingProfile("Telangana", "Tier 1", 20_00_000, 265, "500001"),
    StatePricingProfile("Tripura", "Tier 3", 2_80_000, 10, "799001"),
    StatePricingProfile("Uttar Pradesh", "Tier 2", 13_50_000, 155, "226001"),
    StatePricingProfile("Uttarakhand", "Tier 2", 11_50_000, 125, "248001"),
    StatePricingProfile("West Bengal", "Tier 2", 15_00_000, 180, "700001"),
)

VALID_STATES: tuple[str, ...] = tuple(profile.name for profile in STATE_PROFILES)
STATE_PROFILE_BY_NAME: dict[str, StatePricingProfile] = {
    profile.name: profile for profile in STATE_PROFILES
}

STATE_ALIASES: dict[str, str] = {
    **{state.lower(): state for state in VALID_STATES},
    "delhi": "Delhi (NCR)",
    "delhi ncr": "Delhi (NCR)",
    "new delhi": "Delhi (NCR)",
    "ncr": "Delhi (NCR)",
    "orissa": "Odisha",
    "uttaranchal": "Uttarakhand",
    "jammu and kashmir": "Jammu & Kashmir",
    "j&k": "Jammu & Kashmir",
    "pondicherry": "Puducherry",
    "andaman and nicobar": "Andaman & Nicobar Islands",
    "andaman and nicobar islands": "Andaman & Nicobar Islands",
    "daman and diu": "Dadra & Nagar Haveli and Daman & Diu",
    "dadra and nagar haveli": "Dadra & Nagar Haveli and Daman & Diu",
}


def normalize_location_category(location: str) -> str:
    """Normalize and validate an Indian property location category."""
    if not isinstance(location, str):
        raise ValueError("Location category must be a string.")
    cleaned = " ".join(location.strip().split()).lower()
    canonical = LOCATION_ALIASES.get(cleaned)
    if canonical is None:
        options = ", ".join(VALID_LOCATIONS)
        raise ValueError(f"Invalid location '{location}'. Choose one of: {options}.")
    return canonical


def normalize_state_name(state: str) -> str:
    """Normalize and validate an Indian state or union territory name."""
    if not isinstance(state, str):
        raise ValueError("State must be a string.")
    cleaned = " ".join(state.strip().split()).lower()
    canonical = STATE_ALIASES.get(cleaned)
    if canonical is None:
        raise ValueError(
            f"Invalid state '{state}'. Choose a valid Indian state or union territory."
        )
    return canonical


def compute_baseline_price_inr(
    area: float,
    bedrooms: int,
    bathrooms: int,
    location_category: str,
    state: str,
    pin_tier: str,
) -> float:
    """Compute the deterministic baseline INR property valuation from state, PIN tier, and specs."""
    profile = STATE_PROFILE_BY_NAME[state]
    sqft_rate = (
        LOCATION_PRICE_PER_SQFT_INR[location_category]
        + profile.sqft_adj_inr
        + PIN_TIER_SQFT_ADJ_INR[pin_tier]
    )
    return float(
        profile.base_price_inr
        + LOCATION_BASE_PRICE_INR[location_category]
        + PIN_TIER_BASE_PRICE_INR[pin_tier]
        + area * sqft_rate
        + bedrooms * BEDROOM_PRICE_INR
        + bathrooms * BATHROOM_PRICE_INR
    )


def format_indian_number(amount: float, decimals: int = 2) -> str:
    """Format a number using the Indian numbering system (lakhs/crores commas)."""
    sign = "-" if amount < 0 else ""
    abs_val = abs(amount)
    fixed = f"{abs_val:.{decimals}f}"
    if "." in fixed:
        int_part, dec_part = fixed.split(".")
        dec_suffix = f".{dec_part}"
    else:
        int_part = fixed
        dec_suffix = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        grouped = ",".join(reversed(groups)) + "," + last_three

    return f"{sign}{grouped}{dec_suffix}"


def format_inr(amount: float, decimals: int = 2, ascii_safe: bool = False) -> str:
    """Format a monetary value in Indian Rupees (INR) with safe console fallback."""
    symbol = "₹"
    if ascii_safe:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        try:
            symbol.encode(encoding)
        except (UnicodeEncodeError, LookupError):
            symbol = "INR "

    formatted = format_indian_number(abs(amount), decimals=decimals)
    prefix = "-" if amount < 0 else ""
    return f"{prefix}{symbol}{formatted}"
