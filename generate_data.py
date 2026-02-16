"""Generate realistic synthetic Kiva loan data for the prediction assignment."""
import csv
import random
import math

random.seed(42)

# --- Column schema ---
# id, name, gender, pictured, description, loan_amount, activity, sector,
# country, town, posted_date, repayment_term, languages, days_until_funded

COUNTRIES = [
    "Philippines", "Kenya", "El Salvador", "Cambodia", "Peru", "Pakistan",
    "Paraguay", "Tajikistan", "Bolivia", "Uganda", "Guatemala", "Nicaragua",
    "Togo", "Senegal", "Ghana", "India", "Vietnam", "Jordan", "Lebanon",
    "Colombia", "Ecuador", "Indonesia", "Myanmar", "Mali", "Rwanda",
    "Sierra Leone"
]
COUNTRY_WEIGHTS = [
    0.15, 0.08, 0.06, 0.05, 0.05, 0.04, 0.04, 0.04, 0.03, 0.03,
    0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02,
    0.02, 0.02, 0.02, 0.02, 0.02, 0.02
]

# Speed factor: lower = faster funding. Philippines/Kenya fund fast.
COUNTRY_SPEED = {
    "Philippines": -2, "Kenya": -1.5, "El Salvador": 0, "Cambodia": 0.5,
    "Peru": 0, "Pakistan": 1, "Paraguay": 0.5, "Tajikistan": 1.5,
    "Bolivia": 0, "Uganda": 0.5, "Guatemala": 0, "Nicaragua": 0.5,
    "Togo": 2, "Senegal": 1.5, "Ghana": 1, "India": 0, "Vietnam": 0,
    "Jordan": 1, "Lebanon": 1.5, "Colombia": 0, "Ecuador": 0,
    "Indonesia": 0, "Myanmar": 1, "Mali": 2, "Rwanda": 1,
    "Sierra Leone": 2
}

SECTORS = ["Agriculture", "Food", "Retail", "Services", "Clothing",
           "Education", "Housing", "Arts", "Health", "Transportation",
           "Manufacturing", "Wholesale", "Construction", "Personal Use"]
SECTOR_WEIGHTS = [0.18, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.04,
                  0.05, 0.04, 0.03, 0.02, 0.02, 0.05]
SECTOR_SPEED = {
    "Agriculture": -1.5, "Food": -1, "Retail": 0, "Services": 0,
    "Clothing": 0.5, "Education": -0.5, "Housing": 1, "Arts": 1.5,
    "Health": -0.5, "Transportation": 0.5, "Manufacturing": 0.5,
    "Wholesale": 0.5, "Construction": 1, "Personal Use": 1
}

ACTIVITIES_BY_SECTOR = {
    "Agriculture": ["Farming", "Livestock", "Pigs", "Poultry", "Milk Sales", "Crop farming"],
    "Food": ["Food Production", "Fruits & Vegetables", "Food Stall", "Grocery Store"],
    "Retail": ["General Store", "Retail Sales", "Market Stall", "Clothing Sales"],
    "Services": ["Services", "Personal Services", "Barber Shop", "Transportation"],
    "Clothing": ["Clothing Sales", "Tailoring", "Textiles", "Sewing"],
    "Education": ["Education", "School Fees", "Higher Education"],
    "Housing": ["Personal Housing Expenses", "Home Improvement", "Construction"],
    "Arts": ["Arts", "Crafts", "Jewelry Making"],
    "Health": ["Health", "Medical Expenses", "Pharmacy"],
    "Transportation": ["Transportation", "Bicycle Sales", "Taxi"],
    "Manufacturing": ["Manufacturing", "Brick Making", "Carpentry"],
    "Wholesale": ["Wholesale", "Wholesale Goods"],
    "Construction": ["Construction", "Building Materials"],
    "Personal Use": ["Personal Use", "Personal Expenses"]
}

TOWNS_BY_COUNTRY = {
    "Philippines": ["Manila", "Cebu", "Davao", "Quezon City", "Makati", "Zamboanga"],
    "Kenya": ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret"],
    "El Salvador": ["San Salvador", "Santa Ana", "San Miguel"],
    "Cambodia": ["Phnom Penh", "Siem Reap", "Battambang"],
    "Peru": ["Lima", "Arequipa", "Cusco", "Trujillo"],
    "Pakistan": ["Lahore", "Karachi", "Islamabad", "Faisalabad"],
    "Paraguay": ["Asuncion", "Ciudad del Este"],
    "Tajikistan": ["Dushanbe", "Khujand"],
    "Bolivia": ["La Paz", "Santa Cruz", "Cochabamba"],
    "Uganda": ["Kampala", "Jinja", "Gulu"],
    "Guatemala": ["Guatemala City", "Quetzaltenango", "Escuintla"],
    "Nicaragua": ["Managua", "Leon", "Granada"],
    "Togo": ["Lome", "Sokode", "Kara"],
    "Senegal": ["Dakar", "Thies", "Saint-Louis"],
    "Ghana": ["Accra", "Kumasi", "Tamale"],
    "India": ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai"],
    "Vietnam": ["Hanoi", "Ho Chi Minh City", "Da Nang"],
    "Jordan": ["Amman", "Zarqa", "Irbid"],
    "Lebanon": ["Beirut", "Tripoli", "Sidon"],
    "Colombia": ["Bogota", "Medellin", "Cali"],
    "Ecuador": ["Quito", "Guayaquil", "Cuenca"],
    "Indonesia": ["Jakarta", "Surabaya", "Bandung"],
    "Myanmar": ["Yangon", "Mandalay", "Naypyidaw"],
    "Mali": ["Bamako", "Sikasso", "Mopti"],
    "Rwanda": ["Kigali", "Butare", "Gisenyi"],
    "Sierra Leone": ["Freetown", "Bo", "Kenema"]
}

FEMALE_NAMES = [
    "Maria", "Ana", "Fatima", "Rosa", "Ngan", "Sokhom", "Grace", "Amina",
    "Luz", "Carmen", "Hawa", "Binta", "Esther", "Josephine", "Agnes",
    "Aida", "Beatriz", "Claudia", "Diana", "Elena", "Fatoumata", "Gloria",
    "Helen", "Irene", "Janet", "Khadija", "Lina", "Margaret", "Nadia",
    "Olivia", "Patricia", "Rahma", "Salome", "Teresa", "Victoria",
    "Zainab", "Priya", "Lakshmi", "Sunita", "Mei", "Sopheap", "Chanthy"
]
MALE_NAMES = [
    "Juan", "Carlos", "Mohamed", "Ahmed", "John", "David", "Pedro",
    "Jose", "Ali", "Ibrahim", "Samuel", "Daniel", "Emmanuel", "Joseph",
    "Patrick", "Oscar", "Luis", "Victor", "Robert", "Abdul", "Francis",
    "George", "Henry", "James", "Kevin", "Manuel", "Nelson", "Omar",
    "Pablo", "Ricardo", "Simon", "Thomas", "William", "Yusuf"
]

DESC_TEMPLATES_FEMALE = [
    "{name} is a {age}-year-old woman from {town}, {country}. She runs a small {business_type} business to support her family. She is requesting a loan of ${amount} to purchase {items} and expand her business operations.",
    "{name} lives in {town}, {country} with her {family_size} children. She has been working in {business_type} for {years} years and needs a loan to buy {items} for her growing business.",
    "{name} is a hardworking mother from {country}. She sells {items} at the local market in {town}. This loan will help her purchase more stock and improve her livelihood for her family.",
    "{name} is a {age}-year-old entrepreneur from {town}. She wants to expand her {business_type} business by purchasing {items}. She has been saving for this investment and needs additional support.",
    "{name} from {town}, {country} is requesting this loan to invest in her {business_type} activities. She plans to use the funds to buy {items} and increase her income to support her children's education.",
    "{name} is a farmer in {town}, {country}. She grows crops on her small farm and raises livestock to feed her family. She needs this loan to purchase seeds and farming equipment.",
    "{name} operates a food stall in {town}. She prepares and sells meals to workers in the community. She needs funds to buy food supplies and improve her cooking area.",
    "{name} from {country} runs a small tailoring shop in {town}. She makes clothing for her community and wants to buy a new sewing machine and fabric to expand her business.",
    "{name} is a {age}-year-old woman who lives in a rural area near {town}, {country}. She farms vegetables and sells them at the market. She needs a loan for seeds, tools, and water supplies.",
    "{name} lives in {town} and sells household goods at the local market. She wants to increase her stock and attract more customers. The loan will help her purchase inventory."
]

DESC_TEMPLATES_MALE = [
    "{name} is a {age}-year-old man from {town}, {country}. He operates a {business_type} business and needs a loan of ${amount} to purchase {items} for his growing enterprise.",
    "{name} lives in {town}, {country} and supports his family of {family_size} through his {business_type} work. He has been in this trade for {years} years and seeks a loan to buy {items}.",
    "{name} is a dedicated farmer from {town}, {country}. He cultivates crops and raises livestock to feed his family and community. This loan will help him buy farming supplies and equipment.",
    "{name} from {country} works in the {business_type} sector. He needs this loan to purchase {items} and improve his business in {town}.",
    "{name} is an entrepreneur from {town}. He runs a small shop where he sells {items}. He wants to expand his business and serve more customers in the community.",
    "{name} from {town}, {country} is a {age}-year-old businessman. He trades in {items} at the local market and needs funds to increase his working capital.",
    "{name} operates a small farm near {town}. He grows crops such as maize and beans and also keeps livestock. The loan will be used for farm inputs and animal feed.",
    "{name} is a carpenter from {town}, {country}. He builds furniture and does construction work for his community. He needs a loan to buy wood and tools for his workshop.",
    "{name} drives a taxi in {town} and uses his income to support his family. He needs a loan to repair his vehicle and cover transportation costs.",
    "{name} runs a general store in {town}, {country}. He sells groceries, household items, and school supplies. This loan will help him restock his inventory."
]

ITEMS_BY_SECTOR = {
    "Agriculture": ["seeds", "fertilizer", "farming tools", "livestock feed", "a plow", "irrigation equipment"],
    "Food": ["food supplies", "cooking equipment", "ingredients", "a refrigerator", "fresh produce"],
    "Retail": ["inventory", "stock", "merchandise", "display shelves", "goods for resale"],
    "Services": ["equipment", "supplies", "tools", "business materials"],
    "Clothing": ["fabric", "a sewing machine", "thread and needles", "clothing materials", "textiles"],
    "Education": ["school supplies", "textbooks", "tuition fees", "educational materials"],
    "Housing": ["building materials", "cement", "roofing", "house repairs"],
    "Arts": ["craft supplies", "materials", "tools", "raw materials"],
    "Health": ["medical supplies", "medicine", "health products"],
    "Transportation": ["vehicle parts", "fuel", "transportation equipment"],
    "Manufacturing": ["raw materials", "machinery", "production supplies"],
    "Wholesale": ["bulk goods", "wholesale inventory", "trade goods"],
    "Construction": ["building materials", "cement and bricks", "construction tools"],
    "Personal Use": ["household items", "personal supplies", "home improvement materials"]
}

BUSINESS_TYPES = {
    "Agriculture": "farming", "Food": "food production", "Retail": "retail",
    "Services": "services", "Clothing": "tailoring", "Education": "education",
    "Housing": "construction", "Arts": "crafts", "Health": "health care",
    "Transportation": "transportation", "Manufacturing": "manufacturing",
    "Wholesale": "wholesale trade", "Construction": "construction",
    "Personal Use": "personal trade"
}

LANGUAGES = ["en|", "en|es|", "en|fr|", "en|", "en|pt|", "en|", "en|",
             "en|ru|", "en|", "en|vi|", "en|id|", "en|ar|"]


def generate_loan(loan_id, include_label=True):
    # Pick country
    country = random.choices(COUNTRIES, weights=COUNTRY_WEIGHTS, k=1)[0]
    town = random.choice(TOWNS_BY_COUNTRY[country])

    # Pick sector and activity
    sector = random.choices(SECTORS, weights=SECTOR_WEIGHTS, k=1)[0]
    activity = random.choice(ACTIVITIES_BY_SECTOR[sector])

    # Gender
    gender = random.choices(["F", "M"], weights=[0.65, 0.35], k=1)[0]

    # Name
    if gender == "F":
        name = random.choice(FEMALE_NAMES)
    else:
        name = random.choice(MALE_NAMES)

    # Pictured
    pictured = random.choices([1, 0], weights=[0.7, 0.3], k=1)[0]

    # Loan amount - lognormal distribution, mostly 100-2000
    loan_amount = int(max(25, min(10000, random.lognormvariate(math.log(500), 0.7))))
    # Round to nearest 25
    loan_amount = round(loan_amount / 25) * 25

    # Repayment term
    term = random.choice([6, 8, 10, 12, 14, 16, 18, 20, 24, 30, 36])

    # Languages
    lang = random.choice(LANGUAGES)

    # Posted date (2013-2014 range)
    year = random.choice([2013, 2014])
    month = random.randint(1, 12)
    day = random.randint(1, 28)
    posted_date = f"{year}-{month:02d}-{day:02d}"

    # Description
    age = random.randint(22, 60)
    family_size = random.randint(1, 7)
    years = random.randint(1, 20)
    items = random.choice(ITEMS_BY_SECTOR[sector])
    business_type = BUSINESS_TYPES[sector]

    fmt_kwargs = {
        "name": name, "age": age, "town": town, "country": country,
        "business_type": business_type, "amount": loan_amount,
        "items": items, "family_size": family_size, "years": years
    }

    if gender == "F":
        desc = random.choice(DESC_TEMPLATES_FEMALE).format(**fmt_kwargs)
    else:
        desc = random.choice(DESC_TEMPLATES_MALE).format(**fmt_kwargs)

    # Compute days_until_funded with realistic correlations
    base = 5.0

    # Country effect
    base += COUNTRY_SPEED.get(country, 0)

    # Sector effect
    base += SECTOR_SPEED.get(sector, 0)

    # Loan amount effect (higher amounts take longer)
    if loan_amount > 2000:
        base += 3
    elif loan_amount > 1000:
        base += 2
    elif loan_amount > 500:
        base += 1
    elif loan_amount <= 200:
        base -= 1

    # Gender effect (female slightly faster)
    if gender == "F":
        base -= 0.8

    # Pictured effect (pictured loans fund slightly faster)
    if pictured == 1:
        base -= 0.5

    # Term effect (longer terms slightly slower)
    if term > 24:
        base += 1
    elif term <= 8:
        base -= 0.5

    # Description length effect (moderate descriptions best)
    if len(desc) > 400:
        base += 0.5
    elif len(desc) < 200:
        base += 0.3

    # Add noise
    noise = random.gauss(0, 2.5)
    days = max(0, int(round(base + noise)))
    days = min(30, days)

    row = {
        "id": loan_id,
        "name": name,
        "gender": gender,
        "pictured": pictured,
        "description": desc,
        "loan_amount": loan_amount,
        "activity": activity,
        "sector": sector,
        "country": country,
        "town": town,
        "posted_date": posted_date,
        "repayment_term": term,
        "languages": lang
    }

    if include_label:
        row["days_until_funded"] = days

    return row


def write_csv(filename, rows, include_label=True):
    if include_label:
        fieldnames = ["id", "name", "gender", "pictured", "description",
                       "loan_amount", "activity", "sector", "country", "town",
                       "posted_date", "repayment_term", "languages", "days_until_funded"]
    else:
        fieldnames = ["id", "name", "gender", "pictured", "description",
                       "loan_amount", "activity", "sector", "country", "town",
                       "posted_date", "repayment_term", "languages"]

    with open(filename, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    # Generate loans_A_labeled.csv (500 rows)
    used_ids = set()
    labeled_rows = []
    for _ in range(500):
        lid = random.randint(100000, 999999)
        while lid in used_ids:
            lid = random.randint(100000, 999999)
        used_ids.add(lid)
        labeled_rows.append(generate_loan(lid, include_label=True))

    write_csv("tables/loans_A_labeled.csv", labeled_rows, include_label=True)
    print(f"Written {len(labeled_rows)} rows to tables/loans_A_labeled.csv")

    # Generate loans_B_unlabeled.csv (200 rows)
    unlabeled_B = []
    for _ in range(200):
        lid = random.randint(100000, 999999)
        while lid in used_ids:
            lid = random.randint(100000, 999999)
        used_ids.add(lid)
        unlabeled_B.append(generate_loan(lid, include_label=False))

    write_csv("tables/loans_B_unlabeled.csv", unlabeled_B, include_label=False)
    print(f"Written {len(unlabeled_B)} rows to tables/loans_B_unlabeled.csv")

    # Generate loans_AB_unlabeled.csv (200 rows)
    unlabeled_AB = []
    for _ in range(200):
        lid = random.randint(100000, 999999)
        while lid in used_ids:
            lid = random.randint(100000, 999999)
        used_ids.add(lid)
        unlabeled_AB.append(generate_loan(lid, include_label=False))

    write_csv("tables/loans_AB_unlabeled.csv", unlabeled_AB, include_label=False)
    print(f"Written {len(unlabeled_AB)} rows to tables/loans_AB_unlabeled.csv")

    # Print some stats
    days = [r["days_until_funded"] for r in labeled_rows]
    print(f"\nLabeled data stats:")
    print(f"  Mean days_until_funded: {sum(days)/len(days):.2f}")
    print(f"  Min: {min(days)}, Max: {max(days)}")
    print(f"  Columns: {list(labeled_rows[0].keys())}")
