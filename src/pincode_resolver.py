"""Indian 6-digit PIN code validation, full-directory lookup, and prefix-to-state resolution."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any
import pandas as pd

try:
    from src.market_config import PIN_TIERS, STATE_PROFILE_BY_NAME
except ImportError:
    from market_config import PIN_TIERS, STATE_PROFILE_BY_NAME


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDIA_PINCODES_CSV_PATH = PROJECT_ROOT / "data" / "india_pincodes.csv"

PINCODE_PATTERN = re.compile(r"^\d{6}$")

POSTAL_ZONES = {
    "1": "Zone 1 (Northern)",
    "2": "Zone 2 (North-Central)",
    "3": "Zone 3 (Western)",
    "4": "Zone 4 (West-Central)",
    "5": "Zone 5 (Southern)",
    "6": "Zone 6 (South-Eastern)",
    "7": "Zone 7 (Eastern & NE)",
    "8": "Zone 8 (Bihar & Jharkhand)",
}

# Active 2-digit civilian India Post prefixes mapped to primary State/UT
PREFIX2_TO_STATE: dict[str, str] = {
    "11": "Delhi (NCR)",
    "12": "Haryana",
    "13": "Haryana",
    "14": "Punjab",
    "15": "Punjab",
    "16": "Punjab",
    "17": "Himachal Pradesh",
    "18": "Jammu & Kashmir",
    "19": "Jammu & Kashmir",
    **{str(p): "Uttar Pradesh" for p in range(20, 29)},
    **{str(p): "Rajasthan" for p in range(30, 35)},
    **{str(p): "Gujarat" for p in range(36, 40)},
    **{str(p): "Maharashtra" for p in range(40, 45)},
    **{str(p): "Madhya Pradesh" for p in range(45, 49)},
    "49": "Chhattisgarh",
    "50": "Telangana",
    "51": "Andhra Pradesh",
    "52": "Andhra Pradesh",
    "53": "Andhra Pradesh",
    **{str(p): "Karnataka" for p in range(56, 60)},
    **{str(p): "Tamil Nadu" for p in range(60, 65)},
    "67": "Kerala",
    "68": "Kerala",
    "69": "Kerala",
    **{str(p): "West Bengal" for p in range(70, 75)},
    "75": "Odisha",
    "76": "Odisha",
    "77": "Odisha",
    "78": "Assam",
    "79": "Arunachal Pradesh",
    **{str(p): "Bihar" for p in range(80, 86)},
}

# 3-digit prefixes that override 2-digit circle state mapping
PREFIX3_TO_STATE_OVERRIDE: dict[str, str] = {
    "160": "Chandigarh",
    "194": "Ladakh",
    "246": "Uttarakhand",
    "248": "Uttarakhand",
    "249": "Uttarakhand",
    "263": "Uttarakhand",
    "403": "Goa",
    "605": "Puducherry",
    "737": "Sikkim",
    "744": "Andaman & Nicobar Islands",
    "790": "Arunachal Pradesh",
    "791": "Arunachal Pradesh",
    "792": "Arunachal Pradesh",
    "793": "Meghalaya",
    "794": "Meghalaya",
    "795": "Manipur",
    "796": "Mizoram",
    "797": "Nagaland",
    "798": "Nagaland",
    "799": "Tripura",
    **{
        str(p): "Jharkhand"
        for p in (814, 815, 816, 822, 825, 826, 827, 828, 829, 831, 832, 833, 834, 835)
    },
}

# 3-digit sorting districts -> (City/Region label, baseline city tier)
SORTING_DISTRICT_INFO: dict[str, tuple[str, str]] = {
    "110": ("New Delhi / NCT", "Metro Urban"),
    "121": ("Faridabad (NCR)", "Metro Urban"),
    "122": ("Gurugram (NCR)", "Metro Urban"),
    "160": ("Chandigarh Tricity", "Metro Urban"),
    "201": ("Noida / Ghaziabad (NCR)", "Metro Urban"),
    "400": ("Mumbai", "Metro Urban"),
    "401": ("Thane / Palghar Metro", "Metro Urban"),
    "403": ("Goa", "Metro Urban"),
    "411": ("Pune", "Metro Urban"),
    "421": ("Kalyan-Dombivli / Thane", "Metro Urban"),
    "500": ("Hyderabad", "Metro Urban"),
    "560": ("Bengaluru", "Metro Urban"),
    "600": ("Chennai", "Metro Urban"),
    "700": ("Kolkata", "Metro Urban"),
    "711": ("Howrah Metro", "Metro Urban"),
    "140": ("Mohali / Rupnagar", "Tier-2 City Hub"),
    "141": ("Ludhiana", "Tier-2 City Hub"),
    "143": ("Amritsar", "Tier-2 City Hub"),
    "144": ("Jalandhar", "Tier-2 City Hub"),
    "147": ("Patiala", "Tier-2 City Hub"),
    "171": ("Shimla", "Tier-2 City Hub"),
    "180": ("Jammu", "Tier-2 City Hub"),
    "190": ("Srinagar", "Tier-2 City Hub"),
    "194": ("Leh / Ladakh", "District Town"),
    "208": ("Kanpur", "Tier-2 City Hub"),
    "211": ("Prayagraj", "Tier-2 City Hub"),
    "221": ("Varanasi", "Tier-2 City Hub"),
    "226": ("Lucknow", "Tier-2 City Hub"),
    "243": ("Bareilly", "Tier-2 City Hub"),
    "248": ("Dehradun", "Tier-2 City Hub"),
    "249": ("Haridwar / Rishikesh", "Tier-2 City Hub"),
    "250": ("Meerut", "Tier-2 City Hub"),
    "263": ("Nainital / Haldwani", "Tier-2 City Hub"),
    "273": ("Gorakhpur", "Tier-2 City Hub"),
    "282": ("Agra", "Tier-2 City Hub"),
    "302": ("Jaipur", "Tier-2 City Hub"),
    "305": ("Ajmer", "Tier-2 City Hub"),
    "313": ("Udaipur", "Tier-2 City Hub"),
    "324": ("Kota", "Tier-2 City Hub"),
    "342": ("Jodhpur", "Tier-2 City Hub"),
    "360": ("Rajkot", "Tier-2 City Hub"),
    "380": ("Ahmedabad", "Tier-2 City Hub"),
    "382": ("Gandhinagar", "Tier-2 City Hub"),
    "390": ("Vadodara", "Tier-2 City Hub"),
    "395": ("Surat", "Tier-2 City Hub"),
    "422": ("Nashik", "Tier-2 City Hub"),
    "431": ("Chhatrapati Sambhajinagar", "Tier-2 City Hub"),
    "440": ("Nagpur", "Tier-2 City Hub"),
    "452": ("Indore", "Tier-2 City Hub"),
    "462": ("Bhopal", "Tier-2 City Hub"),
    "474": ("Gwalior", "Tier-2 City Hub"),
    "482": ("Jabalpur", "Tier-2 City Hub"),
    "490": ("Bhilai / Durg", "Tier-2 City Hub"),
    "492": ("Raipur", "Tier-2 City Hub"),
    "506": ("Warangal", "Tier-2 City Hub"),
    "517": ("Tirupati", "Tier-2 City Hub"),
    "520": ("Vijayawada", "Tier-2 City Hub"),
    "522": ("Guntur / Amaravati", "Tier-2 City Hub"),
    "530": ("Visakhapatnam", "Tier-2 City Hub"),
    "570": ("Mysuru", "Tier-2 City Hub"),
    "575": ("Mangaluru", "Tier-2 City Hub"),
    "580": ("Hubballi-Dharwad", "Tier-2 City Hub"),
    "590": ("Belagavi", "Tier-2 City Hub"),
    "605": ("Puducherry", "Tier-2 City Hub"),
    "620": ("Tiruchirappalli", "Tier-2 City Hub"),
    "625": ("Madurai", "Tier-2 City Hub"),
    "636": ("Salem", "Tier-2 City Hub"),
    "641": ("Coimbatore", "Tier-2 City Hub"),
    "673": ("Kozhikode", "Tier-2 City Hub"),
    "680": ("Thrissur", "Tier-2 City Hub"),
    "682": ("Kochi / Ernakulam", "Tier-2 City Hub"),
    "695": ("Thiruvananthapuram", "Tier-2 City Hub"),
    "713": ("Durgapur / Asansol", "Tier-2 City Hub"),
    "734": ("Siliguri / Darjeeling", "Tier-2 City Hub"),
    "737": ("Gangtok", "Tier-2 City Hub"),
    "744": ("Port Blair / A&N Islands", "Tier-2 City Hub"),
    "751": ("Bhubaneswar", "Tier-2 City Hub"),
    "753": ("Cuttack", "Tier-2 City Hub"),
    "769": ("Rourkela", "Tier-2 City Hub"),
    "781": ("Guwahati", "Tier-2 City Hub"),
    "791": ("Itanagar / Papum Pare", "Tier-2 City Hub"),
    "793": ("Shillong", "Tier-2 City Hub"),
    "795": ("Imphal", "Tier-2 City Hub"),
    "796": ("Aizawl", "Tier-2 City Hub"),
    "797": ("Dimapur / Kohima", "Tier-2 City Hub"),
    "799": ("Agartala", "Tier-2 City Hub"),
    "800": ("Patna", "Tier-2 City Hub"),
    "823": ("Gaya", "Tier-2 City Hub"),
    "826": ("Dhanbad", "Tier-2 City Hub"),
    "831": ("Jamshedpur", "Tier-2 City Hub"),
    "834": ("Ranchi", "Tier-2 City Hub"),
    "842": ("Muzaffarpur", "Tier-2 City Hub"),
}

EXACT_PIN_LOCALITIES: dict[str, tuple[str, str]] = {
    "400001": ("Mumbai • Fort / Colaba", "Prime Metro Core"),
    "400005": ("Mumbai • Colaba / Navy Nagar", "Prime Metro Core"),
    "400006": ("Mumbai • Malabar Hill", "Prime Metro Core"),
    "400018": ("Mumbai • Worli", "Prime Metro Core"),
    "400021": ("Mumbai • Nariman Point", "Prime Metro Core"),
    "400026": ("Mumbai • Breach Candy / Cumballa Hill", "Prime Metro Core"),
    "400049": ("Mumbai • Juhu", "Prime Metro Core"),
    "400050": ("Mumbai • Bandra West", "Prime Metro Core"),
    "400051": ("Mumbai • Bandra East / BKC", "Prime Metro Core"),
    "400052": ("Mumbai • Khar West", "Prime Metro Core"),
    "400053": ("Mumbai • Andheri West", "Prime Metro Core"),
    "400076": ("Mumbai • Powai", "Prime Metro Core"),
    "400068": ("Mumbai • Dahisar", "Metro Urban"),
    "400092": ("Mumbai • Borivali West", "Metro Urban"),
    "110001": ("New Delhi • Connaught Place", "Prime Metro Core"),
    "110003": ("New Delhi • Jor Bagh / Lodi Road", "Prime Metro Core"),
    "110011": ("New Delhi • Lutyens Delhi", "Prime Metro Core"),
    "110016": ("New Delhi • Hauz Khas", "Prime Metro Core"),
    "110017": ("New Delhi • Saket / Malviya Nagar", "Prime Metro Core"),
    "110021": ("New Delhi • Chanakyapuri", "Prime Metro Core"),
    "110024": ("New Delhi • Defence Colony / Lajpat Nagar", "Prime Metro Core"),
    "110048": ("New Delhi • Greater Kailash", "Prime Metro Core"),
    "110049": ("New Delhi • South Extension / Gulmohar Park", "Prime Metro Core"),
    "110057": ("New Delhi • Vasant Vihar", "Prime Metro Core"),
    "110075": ("New Delhi • Dwarka", "Metro Urban"),
    "110085": ("New Delhi • Rohini", "Metro Urban"),
    "122001": ("Gurugram • Old DLF / Sadar", "Metro Urban"),
    "122002": ("Gurugram • DLF Cyber City / Phase 2", "Prime Metro Core"),
    "122009": ("Gurugram • DLF Phase 4 / Golf Course Rd", "Prime Metro Core"),
    "201301": ("Noida • Sector 18 / Central", "Metro Urban"),
    "201309": ("Noida • Sector 62", "Metro Urban"),
    "560001": ("Bengaluru • MG Road / Shivajinagar", "Prime Metro Core"),
    "560008": ("Bengaluru • Halasuru / Indiranagar", "Prime Metro Core"),
    "560025": ("Bengaluru • Richmond Town / Shanthi Nagar", "Prime Metro Core"),
    "560034": ("Bengaluru • Koramangala", "Prime Metro Core"),
    "560038": ("Bengaluru • Indiranagar", "Prime Metro Core"),
    "560066": ("Bengaluru • Whitefield", "Prime Metro Core"),
    "560071": ("Bengaluru • Domlur", "Prime Metro Core"),
    "560078": ("Bengaluru • JP Nagar", "Metro Urban"),
    "560100": ("Bengaluru • Electronic City", "Metro Urban"),
    "560102": ("Bengaluru • HSR Layout", "Prime Metro Core"),
    "560103": ("Bengaluru • Bellandur", "Prime Metro Core"),
    "500001": ("Hyderabad • Abids / Nampally", "Metro Urban"),
    "500032": ("Hyderabad • Gachibowli / Financial District", "Prime Metro Core"),
    "500033": ("Hyderabad • Jubilee Hills", "Prime Metro Core"),
    "500034": ("Hyderabad • Banjara Hills", "Prime Metro Core"),
    "500081": ("Hyderabad • Madhapur / HITEC City", "Prime Metro Core"),
    "500084": ("Hyderabad • Kondapur", "Prime Metro Core"),
    "600001": ("Chennai • Parrys / George Town", "Metro Urban"),
    "600004": ("Chennai • Mylapore", "Prime Metro Core"),
    "600006": ("Chennai • Nungambakkam / Greams Rd", "Prime Metro Core"),
    "600017": ("Chennai • T. Nagar", "Prime Metro Core"),
    "600018": ("Chennai • Boat Club / Alwarpet", "Prime Metro Core"),
    "600020": ("Chennai • Adyar", "Prime Metro Core"),
    "600040": ("Chennai • Anna Nagar", "Prime Metro Core"),
    "600119": ("Chennai • Sholinganallur (OMR)", "Metro Urban"),
    "700001": ("Kolkata • BBD Bagh / Dalhousie", "Metro Urban"),
    "700016": ("Kolkata • Park Street", "Prime Metro Core"),
    "700019": ("Kolkata • Ballygunge", "Prime Metro Core"),
    "700027": ("Kolkata • Alipore", "Prime Metro Core"),
    "700091": ("Kolkata • Salt Lake City (Bidhannagar)", "Prime Metro Core"),
    "700156": ("Kolkata • New Town / Rajarhat", "Metro Urban"),
    "411001": ("Pune • Camp / MG Road", "Metro Urban"),
    "411004": ("Pune • Deccan / Koregaon Lane", "Prime Metro Core"),
    "411045": ("Pune • Baner / Balewadi", "Metro Urban"),
    "411057": ("Pune • Hinjewadi", "Metro Urban"),
    "403001": ("Goa • Panaji", "Metro Urban"),
    "403516": ("Goa • Calangute / Candolim", "Prime Metro Core"),
    "160017": ("Chandigarh • Sector 17", "Metro Urban"),
    "380001": ("Ahmedabad • Lal Darwaja / Central", "Tier-2 City Hub"),
    "380015": ("Ahmedabad • Satellite / Prahlad Nagar", "Metro Urban"),
    "380054": ("Ahmedabad • Bodakdev / SG Highway", "Metro Urban"),
    "302001": ("Jaipur • Pink City / MI Road", "Tier-2 City Hub"),
    "226001": ("Lucknow • Hazratganj", "Tier-2 City Hub"),
    "682001": ("Kochi • Fort Kochi / Ernakulam", "Tier-2 City Hub"),
    "682011": ("Kochi • Marine Drive / MG Road", "Tier-2 City Hub"),
    "751001": ("Bhubaneswar • Unit 1 / Bapuji Nagar", "Tier-2 City Hub"),
    "781001": ("Guwahati • Pan Bazaar", "Tier-2 City Hub"),
    "800001": ("Patna • GPO / Fraser Road", "Tier-2 City Hub"),
    "834001": ("Ranchi • Main Road / Lalpur", "Tier-2 City Hub"),
    "440001": ("Nagpur • Sitabuldi / Civil Lines", "Tier-2 City Hub"),
    "452001": ("Indore • Rajwada / MG Road", "Tier-2 City Hub"),
    "462001": ("Bhopal • New Market / TT Nagar", "Tier-2 City Hub"),
    "530001": ("Visakhapatnam • One Town / Beach Rd", "Tier-2 City Hub"),
    "641001": ("Coimbatore • Town Hall / Race Course", "Tier-2 City Hub"),
}

PRIME_PREFIX_RANGES: tuple[tuple[int, int, str], ...] = (
    (110001, 110025, "New Delhi • Central / South Core"),
    (400001, 400039, "Mumbai • South / Central Island City"),
    (560001, 560012, "Bengaluru • Central Business Core"),
    (500028, 500034, "Hyderabad • Banjara / Jubilee / Somajiguda"),
    (600002, 600020, "Chennai • Central / Adyar Core"),
    (700016, 700029, "Kolkata • South / Central Core"),
)


@dataclass(frozen=True)
class PincodeInfo:
    """Resolved geographic and pricing metadata for an Indian 6-digit PIN code."""

    pincode: str
    state: str
    city_region: str
    pin_tier: str
    suggested_location: str
    postal_zone: str
    is_exact_locality: bool
    district: str = ""
    subdistrict: str = ""
    latitude: float | None = None
    longitude: float | None = None


@lru_cache(maxsize=1)
def load_pincode_directory(csv_path: Path = INDIA_PINCODES_CSV_PATH) -> dict[str, PincodeInfo]:
    """Load the master All-India PIN code directory CSV into an O(1) lookup map."""
    if not csv_path.exists():
        return {}

    df = pd.read_csv(
        csv_path,
        dtype={
            "pincode": str,
            "locality": str,
            "district": str,
            "subdistrict": str,
            "state": str,
            "pin_tier": str,
            "suggested_location": str,
            "postal_zone": str,
        },
        keep_default_na=False,
    )

    directory: dict[str, PincodeInfo] = {}
    for row in df.itertuples(index=False):
        pin = str(row.pincode)
        curated = EXACT_PIN_LOCALITIES.get(pin)
        district = str(row.district).strip()
        locality = str(row.locality).strip()
        if curated:
            region_label = curated[0]
        elif district and locality and locality.lower() != district.lower():
            region_label = f"{district} • {locality}"
        else:
            region_label = locality or district or str(row.state)

        lat_str = str(row.latitude).strip()
        lon_str = str(row.longitude).strip()
        lat = float(lat_str) if lat_str else None
        lon = float(lon_str) if lon_str else None

        directory[pin] = PincodeInfo(
            pincode=pin,
            state=str(row.state),
            city_region=region_label,
            pin_tier=str(row.pin_tier),
            suggested_location=str(row.suggested_location),
            postal_zone=str(row.postal_zone),
            is_exact_locality=True,
            district=district,
            subdistrict=str(row.subdistrict).strip(),
            latitude=lat,
            longitude=lon,
        )
    return directory


def _resolve_state_from_pincode(pincode: str) -> str:
    pin_int = int(pincode)
    p2 = pincode[:2]
    p3 = pincode[:3]

    if 160055 <= pin_int <= 160071:
        return "Punjab"
    if 244712 <= pin_int <= 244716 or 247661 <= pin_int <= 247668:
        return "Uttarakhand"
    if 262301 <= pin_int <= 262580:
        return "Uttarakhand"
    if 396193 == pin_int or 396210 <= pin_int <= 396240 or pin_int in (362520, 362540):
        return "Dadra & Nagar Haveli and Daman & Diu"
    if pin_int == 533464 or pin_int == 673310 or 609601 <= pin_int <= 609609:
        return "Puducherry"
    if 682551 <= pin_int <= 682559:
        return "Lakshadweep"

    if p3 in PREFIX3_TO_STATE_OVERRIDE:
        return PREFIX3_TO_STATE_OVERRIDE[p3]
    if p2 in PREFIX2_TO_STATE:
        return PREFIX2_TO_STATE[p2]

    raise ValueError(
        f"Unrecognized Indian postal prefix '{p2}' in PIN code '{pincode}'."
    )


def _suggest_location_for_tier(pin_tier: str, pincode: str = "") -> str:
    if pin_tier in ("Prime Metro Core", "Metro Urban"):
        return "Urban"
    if pin_tier == "Tier-2 City Hub":
        if pincode in EXACT_PIN_LOCALITIES or (len(pincode) == 6 and int(pincode[3:]) <= 60):
            return "Urban"
        return "Semi-Urban"
    if pin_tier == "District Town":
        return "Semi-Urban"
    return "Rural"


def resolve_pincode(pincode: str | int) -> PincodeInfo:
    """Validate a 6-digit Indian PIN code and resolve it from the full India directory or prefix rules."""
    if isinstance(pincode, bool):
        raise ValueError("PIN code must be a 6-digit Indian postal code.")
    raw = str(pincode).strip().replace(" ", "")
    if not PINCODE_PATTERN.match(raw):
        raise ValueError(
            f"Invalid PIN code '{pincode}'. Enter a 6-digit Indian PIN code (e.g. 400001)."
        )
    if raw[0] not in POSTAL_ZONES:
        raise ValueError(
            f"Invalid PIN code '{raw}'. Civilian Indian PIN codes start with digits 1 through 8."
        )

    directory = load_pincode_directory()
    if raw in directory:
        return directory[raw]

    state = _resolve_state_from_pincode(raw)
    postal_zone = POSTAL_ZONES[raw[0]]
    p3 = raw[:3]
    pin_int = int(raw)
    suffix_num = int(raw[3:])

    if raw in EXACT_PIN_LOCALITIES:
        city_region, pin_tier = EXACT_PIN_LOCALITIES[raw]
        return PincodeInfo(
            pincode=raw,
            state=state,
            city_region=city_region,
            pin_tier=pin_tier,
            suggested_location=_suggest_location_for_tier(pin_tier, raw),
            postal_zone=postal_zone,
            is_exact_locality=True,
        )

    for start_pin, end_pin, region_name in PRIME_PREFIX_RANGES:
        if start_pin <= pin_int <= end_pin:
            return PincodeInfo(
                pincode=raw,
                state=state,
                city_region=region_name,
                pin_tier="Prime Metro Core",
                suggested_location="Urban",
                postal_zone=postal_zone,
                is_exact_locality=False,
            )

    if p3 in SORTING_DISTRICT_INFO:
        city_name, base_tier = SORTING_DISTRICT_INFO[p3]
        if base_tier == "Tier-2 City Hub" and suffix_num > 180:
            pin_tier = "District Town"
            region_label = f"{city_name} Outer District (PIN {p3}xxx)"
        elif base_tier == "Metro Urban" and suffix_num > 200:
            pin_tier = "Tier-2 City Hub"
            region_label = f"{city_name} Extended Belt (PIN {p3}xxx)"
        else:
            pin_tier = base_tier
            region_label = f"{city_name} (Sorting District {p3})"
        return PincodeInfo(
            pincode=raw,
            state=state,
            city_region=region_label,
            pin_tier=pin_tier,
            suggested_location=_suggest_location_for_tier(pin_tier, raw),
            postal_zone=postal_zone,
            is_exact_locality=False,
            district=city_name,
        )

    if suffix_num <= 20:
        pin_tier = "District Town"
        region_label = f"{state} • District Head Office Circle ({p3}xxx)"
    else:
        pin_tier = "Regional / Rural PIN"
        region_label = f"{state} • Regional / Rural Circle ({p3}xxx)"

    return PincodeInfo(
        pincode=raw,
        state=state,
        city_region=region_label,
        pin_tier=pin_tier,
        suggested_location=_suggest_location_for_tier(pin_tier, raw),
        postal_zone=postal_zone,
        is_exact_locality=False,
    )


def search_pincodes(query: str, limit: int = 12) -> list[dict[str, Any]]:
    """Search the all-India PIN code directory by PIN prefix, locality, district, or state."""
    cleaned = " ".join(query.strip().lower().split())
    if not cleaned:
        return []

    directory = load_pincode_directory()
    tier_rank = {tier: idx for idx, tier in enumerate(PIN_TIERS)}
    matches: list[tuple[int, int, str, PincodeInfo]] = []

    for info in directory.values():
        pin = info.pincode
        region_l = info.city_region.lower()
        district_l = info.district.lower()
        state_l = info.state.lower()

        if pin == cleaned:
            score = 0
        elif pin.startswith(cleaned):
            score = 1
        elif district_l.startswith(cleaned) or region_l.startswith(cleaned):
            score = 2
        elif cleaned in region_l or cleaned in district_l:
            score = 3
        elif cleaned in state_l:
            score = 4
        else:
            continue

        matches.append((score, tier_rank.get(info.pin_tier, 99), pin, info))

    matches.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        {
            "pincode": item[3].pincode,
            "state": item[3].state,
            "state_tier": STATE_PROFILE_BY_NAME[item[3].state].tier,
            "district": item[3].district,
            "city_region": item[3].city_region,
            "pin_tier": item[3].pin_tier,
            "suggested_location": item[3].suggested_location,
        }
        for item in matches[:limit]
    ]


def get_featured_pincodes() -> list[dict[str, str]]:
    """Return curated benchmark PIN codes for quick comparison in the dashboard."""
    featured_codes = (
        "400001",
        "110001",
        "560038",
        "500032",
        "122002",
        "600020",
        "700016",
        "411001",
        "380015",
        "302001",
        "226001",
        "800001",
    )
    items = []
    for code in featured_codes:
        info = resolve_pincode(code)
        items.append(
            {
                "pincode": info.pincode,
                "state": info.state,
                "city_region": info.city_region,
                "pin_tier": info.pin_tier,
            }
        )
    return items


STATE_SAMPLE_PINCODES: dict[str, tuple[str, ...]] = {
    "Andaman & Nicobar Islands": ("744101", "744102", "744201", "744301"),
    "Andhra Pradesh": ("530001", "520001", "517501", "533001", "515671"),
    "Arunachal Pradesh": ("791111", "791101", "790001", "792110"),
    "Assam": ("781001", "781005", "785001", "786001", "784145"),
    "Bihar": ("800001", "800014", "842001", "823001", "843302"),
    "Chandigarh": ("160017", "160001", "160022", "160036", "160101"),
    "Chhattisgarh": ("492001", "490001", "495001", "494001", "493551"),
    "Dadra & Nagar Haveli and Daman & Diu": ("396210", "396230", "362520", "396235"),
    "Delhi (NCR)": ("110001", "110016", "110048", "110075", "110085"),
    "Goa": ("403516", "403001", "403601", "403712"),
    "Gujarat": ("380015", "380054", "395001", "390001", "360001", "370425"),
    "Haryana": ("122002", "122009", "121001", "132103", "125055"),
    "Himachal Pradesh": ("171001", "176215", "175131", "173205", "174303"),
    "Jammu & Kashmir": ("190001", "180001", "182101", "192101", "184142"),
    "Jharkhand": ("834001", "831001", "826001", "827001", "825411"),
    "Karnataka": ("560038", "560034", "560078", "570001", "575001", "577126"),
    "Kerala": ("682011", "682001", "695001", "673001", "686575"),
    "Ladakh": ("194101", "194301", "194201", "194404"),
    "Lakshadweep": ("682555", "682551", "682552", "682559"),
    "Madhya Pradesh": ("452001", "462001", "474001", "482001", "456661"),
    "Maharashtra": ("400001", "400050", "400068", "411001", "440001", "442305"),
    "Manipur": ("795001", "795004", "795138", "795142"),
    "Meghalaya": ("793001", "793003", "794001", "793115"),
    "Mizoram": ("796001", "796007", "796190", "796701"),
    "Nagaland": ("797001", "797112", "798601", "798620"),
    "Odisha": ("751001", "753001", "769001", "760001", "759125"),
    "Puducherry": ("605001", "605004", "609602", "533464", "673310"),
    "Punjab": ("141001", "143001", "144001", "147001", "151203"),
    "Rajasthan": ("302001", "342001", "313001", "324001", "335512"),
    "Sikkim": ("737101", "737102", "737111", "737135"),
    "Tamil Nadu": ("600020", "600017", "600119", "641001", "625001", "629804"),
    "Telangana": ("500032", "500034", "500001", "506001", "504293"),
    "Tripura": ("799001", "799005", "799130", "799250"),
    "Uttar Pradesh": ("201301", "226001", "208001", "282001", "221001", "274405"),
    "Uttarakhand": ("248001", "249401", "263001", "246001", "262520"),
    "West Bengal": ("700016", "700091", "700001", "734001", "721442"),
}
