"""Sensitivity categories and the mapping from AI4Privacy PII classes."""

CATEGORIES = ["personal", "financial", "medical", "identity",
              "location", "employment", "authentication"]
CAT2ID = {c: i for i, c in enumerate(CATEGORIES)}

# AI4Privacy pii-masking-200k classes -> project categories.
# Classes mapped to None are treated as non-sensitive ("O"): generic dates
# and times, URLs, browser user agents and compass directions do not identify
# or describe a person on their own.
AI4P_MAP = {
    # personal: names, demographics, direct contact details
    "FIRSTNAME": "personal", "MIDDLENAME": "personal", "LASTNAME": "personal",
    "PREFIX": "personal", "SEX": "personal", "GENDER": "personal",
    "AGE": "personal", "DOB": "personal", "EYECOLOR": "personal",
    "HEIGHT": "personal", "EMAIL": "personal", "PHONENUMBER": "personal",
    # financial
    "ACCOUNTNAME": "financial", "ACCOUNTNUMBER": "financial", "IBAN": "financial",
    "BIC": "financial", "CREDITCARDNUMBER": "financial",
    "CREDITCARDCVV": "financial", "CREDITCARDISSUER": "financial",
    "BITCOINADDRESS": "financial", "ETHEREUMADDRESS": "financial",
    "LITECOINADDRESS": "financial", "AMOUNT": "financial",
    "CURRENCY": "financial", "CURRENCYCODE": "financial",
    "CURRENCYNAME": "financial", "CURRENCYSYMBOL": "financial",
    "MASKEDNUMBER": "financial",
    # identity: government / device / online identifiers
    "SSN": "identity", "VEHICLEVIN": "identity", "VEHICLEVRM": "identity",
    "PHONEIMEI": "identity", "IP": "identity", "IPV4": "identity",
    "IPV6": "identity", "MAC": "identity",
    # location
    "STREET": "location", "BUILDINGNUMBER": "location", "CITY": "location",
    "STATE": "location", "COUNTY": "location", "ZIPCODE": "location",
    "SECONDARYADDRESS": "location", "NEARBYGPSCOORDINATE": "location",
    # employment
    "JOBTITLE": "employment", "JOBAREA": "employment", "JOBTYPE": "employment",
    "COMPANYNAME": "employment",
    # authentication
    "PASSWORD": "authentication", "PIN": "authentication",
    "USERNAME": "authentication",
    # treated as non-sensitive
    "DATE": None, "TIME": None, "URL": None, "USERAGENT": None,
    "ORDINALDIRECTION": None,
}

BIO_LABELS = ["O"] + [f"{p}-{c}" for c in CATEGORIES for p in ("B", "I")]
BIO2ID = {l: i for i, l in enumerate(BIO_LABELS)}
