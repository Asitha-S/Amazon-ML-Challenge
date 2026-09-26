"""Plain-assert tests for normalize.py / translit.py. Run: python tests/test_normalize.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import translit
import normalize
from normalize import norm_name, norm_name_ex, norm_addr, phon_key, phon_key2

PASSED = 0
# Real-data examples that currently fail. They print their status but do not fail the run.
# Never replace a failing real-data example with an invented one: fix the code or track it here.
KNOWN_FAILURES = []


def check(cond, msg):
    global PASSED
    assert cond, msg
    PASSED += 1


def known_failure(msg, pair_fn):
    KNOWN_FAILURES.append((msg, pair_fn))


def core(s):
    return norm_name(s)[1]


# ---------------------------------------------------------------- step 2a: "." -> space in addresses
d = norm_addr("No.5, Room No.3, Ground Floor, Elvin Complex, Chinnasamy Naidu Road, New Siddhapudur, Coimbatore, Tamil Nadu", "India")
check("no5" not in d["full"] and "no3" not in d["full"], f"2a period: {d['full']}")
check(d["hnum"] == "5" and "5" in d["nums"], f"2a hnum: {d}")
d = norm_addr("H.No.1-7-169/1/1, Kamala Nagar Opp.Telephone Exchange, Kushaiguda, Hyderabad, Telangana", "India")
check("opposite telephone" in d["full"], f"2a opp.telephone: {d['full']}")
check(d["hnum"] == "1-7-169/1/1", f"2a chained hnum after H.No.: {d['hnum']}")
check(core("Spann, Palmer and Lynn L.L.C.") == "spann palmer and lynn", "2a names keep period deletion (L.L.C.)")
check(norm_name("Spann, Palmer and Lynn L.L.C.")[3] == "llc", "2a L.L.C. -> llc suffix")

# ---------------------------------------------------------------- step 2b: chained house numbers
d = norm_addr("22-3-894, Darulshifa, Charminar, Hyderabad, Telangana", "India")
check(d["hnum"] == "22-3-894", f"2b hnum: {d['hnum']}")
check(d["hnum_digits"] == "223894", f"2b hnum_digits: {d['hnum_digits']}")
check(d["nums"] == ["22-3-894"], f"2b nums: {d['nums']}")
d = norm_addr("#3532/A, 2ND FLOOR, VARASIDDHI, 1ST CROSS, 13TH H MAIN ROAD, HAL 2ND STAGE, ಕರ್ನಾಟಕ", "India")
check(d["hnum"] == "3532/a", f"2b hnum: {d['hnum']}")
check(d["hnum_digits"] == "3532", f"2b hnum_digits: {d['hnum_digits']}")
check(norm_addr("La Teste-de-Buch, Lille", "France")["full"] == "teste buch lille", f"2b letter tokens still split on '-': {norm_addr('La Teste-de-Buch, Lille', 'France')['full']}")

# ---------------------------------------------------------------- step 2c: aux numbers
check(d["nums"] == ["3532/a"], f"2c nums must exclude floor/cross/main/stage numbers: {d['nums']}")
check(sorted(d["aux_nums"]) == ["1", "13", "2", "2"], f"2c aux_nums: {d['aux_nums']}")
d = norm_addr("Village Himanyunpur, Mohali, 14 Km, Lalru Handesra Road, Post Office Lalru, Distt. Sas Nagar, Punjab, Mohali", "India")
check("14" in d["aux_nums"] and "14" not in d["nums"] and d["hnum"] == "", f"2c km: {d}")
d = norm_addr("House No. 134, 2Nd Floor, Pkt 2 Sector-11, Rohini, Delhi, North West Delhi, Delhi", "India")
check(d["hnum"] == "134" and "11" in d["aux_nums"] and "2" in d["aux_nums"], f"2c sector/floor: {d}")
check("11" not in d["nums"], f"2c sector number not in nums: {d['nums']}")
d = norm_addr("A-4, Naraina Industrial Area, Phase-Ii, New Delhi, West Delhi, Delhi", "India")
check(d["hnum"] == "a-4" and d["hnum_digits"] == "4", f"2c letter-hyphen house number: {d}")
d = norm_addr("Sector 17, Block B, Floor 3, Gurgaon, Haryana", "India")
check(d["aux_nums"] == ["17"] and d["nums"] == [], f"2c number after the word (floor 3 is unit noise): {d}")

# ---------------------------------------------------------------- step 2d: letter-led house number
d = norm_addr("N38579 53/121, Fl 2872, Whitehall, WI", "US")
check(d["hnum"] == "n38579", f"2d hnum: {d['hnum']}")
check(d["hnum_digits"] == "38579", f"2d hnum_digits: {d['hnum_digits']}")
check(d["nums"] == ["n38579", "53/121"], f"2d nums: {d['nums']}")
check(d["state"] == "wi", "2d state")

# ---------------------------------------------------------------- step 2e: French stopwords / et
d = norm_addr("63 R. DE DIEPPE, LILLE, Hauts-de-France", "France")
check(d["full"] == "63 rue dieppe lille", f"2e: {d['full']}")
check(d["street"] == "rue dieppe", f"2e street: {d['street']}")
d = norm_addr("69 R D'odan, Roubaix, Nord", "France")
check("d" not in d["toks"] and "odan" in d["toks"], f"2e d': {d['toks']}")
d = norm_addr("5 Allée des Hêtres, L'Isle, La Teste-de-Buch", "France")
check(d["full"] == "5 allee hetres isle teste buch", f"2e stopwords: {d['full']}")
d = norm_addr("12 Rue Jean et Pierre, Nantes, Pays de la Loire", "France")
check("et" not in d["toks"] and d["toks"] == norm_addr("12 Rue Jean and Pierre, Nantes, Pays de la Loire", "France")["toks"], f"2e et->and (and is filler, like English): {d['toks']}")

# ---------------------------------------------------------------- bugfix: single-letter directionals
d = norm_addr("S. No. 41, Haveli, Pune", "India")
check("south" not in d["toks"] and "41" in d["nums"], f"dir S. No.: {d}")
# real data (v1 India miss: both sides must agree on "41" and neither may gain "south")
d1 = norm_addr("S. No. 41, Dattanagar Ambegaon Bk, Nr Dattanagar Chouk, Haveli, Pune, Maharashtra", "India")
d2 = norm_addr("#70 S. No. 41, Haveli, Pune, MH", "India")
check("south" not in d1["toks"] and "south" not in d2["toks"], f"dir real S. No.: {d1['toks']} / {d2['toks']}")
check("41" in d1["nums"] and "41" in d2["nums"], f"dir real nums: {d1['nums']} / {d2['nums']}")
d = norm_addr("1795 N Main St", "US")
check("north" in d["toks"] and d["street"] == "north main street" and d["hnum"] == "1795", f"dir N Main St: {d}")
check("north" in norm_addr("2621 Cotten Road N, Tyler, TX", "US")["toks"], "dir after street type")
check("south" in norm_addr("5 S Elm Street, Morganton, NC", "US")["toks"], "dir before street name")
d = norm_addr("C-115, Block E, Lajpat Nagar, Delhi", "India")
check("east" not in d["toks"], f"dir block letter not expanded: {d['toks']}")
d = norm_addr("E Wing, 12 Park Road, Mumbai", "India")
check("east" not in d["toks"], f"dir wing letter not expanded: {d['toks']}")

# ---------------------------------------------------------------- step 3a: M/s honorific
check(core("M/s Pi0neer Logistics Private") == "pioneer logistics", f"3a: {core('M/s Pi0neer Logistics Private')}")
check(core("M/S. Shakti Impex Private Limited") == "shakti impex", f"3a M/S.: {core('M/S. Shakti Impex Private Limited')}")
check(core("Messrs Kritesh Finance LLP") == "kritesh finance", "3a Messrs")
check(core("M/s balajiit.com") == "balajiit", f"3a domain: {core('M/s balajiit.com')}")

# ---------------------------------------------------------------- step 3b: 0->o, 1->l inside letter tokens
check(core("Jy0ti Software Private Limited") == "jyoti software", f"3b: {core('Jy0ti Software Private Limited')}")
check(core("Pi0neer L0gistics") == "pioneer logistics", "3b two tokens")
check(core("Store 10") == "store 10", "3b pure number untouched")
check(core("Store 101 Inc") == "store 101", "3b pure number untouched (101)")
check(core("B2B Traders") == "b2b traders", "3b digit other than 0/1 untouched")
check(core("1st Choice Realty") == "1st choice realty", "3b ordinal untouched")
check(core("A1 Motors") == "a1 motors", "3b short token untouched")

# ---------------------------------------------------------------- step 3c: et -> and
check(core("Thermal et Fils SASU") == "thermal and fils", f"3c: {core('Thermal et Fils SASU')}")
check(norm_name("Thermal et Fils SASU")[3] == "sasu", "3c suffix")

# ---------------------------------------------------------------- step 4: French regions
check(norm_addr("18 RUE JEN ZAY, Dunkerque, Nord", "France")["region"] == "hauts de france", "4 Nord -> region")
check(norm_addr("20 Rue Parmentier, Dunkerque, Hauts-de-France", "France")["region"] == "hauts de france", "4 region name")
d = norm_addr("20 Rue Parmentier, Dunkerque, Hauts-de-France", "France")
check("hauts" not in d["toks"] and "france" not in d["toks"], f"4 region removed from tokens: {d['toks']}")
check(norm_addr("Bordeaux, Gironde, 5 Alle De Tourny", "France")["region"] == "nouvelle aquitaine", "4 Gironde")
check(norm_addr("NO. 5 ALLÉE DES HÊTRES, Pornic, Loire-Atlantique", "France")["region"] == "pays de la loire", "4 Loire-Atlantique")
check(norm_addr("30 Rue Louis Thénard, Saint-Nazaire, Pays de la Loire", "France")["region"] == "pays de la loire", "4 PDL")
check(norm_addr("1 Place Bellecour, Lyon, Rhône", "France")["region"] == "auvergne rhone alpes", "4 Rhône")
check(norm_addr("2 Rue X, Marseille, Bouches-du-Rhône", "France")["region"] == "provence alpes cote d azur", "4 Bouches-du-Rhône")
check(norm_addr("3 Rue Y, Cergy, Val-d'Oise", "France")["region"] == "ile de france", "4 Val-d'Oise")
check(norm_addr("4 Rue Z, Belfort, Territoire de Belfort", "France")["region"] == "bourgogne franche comte", "4 Territoire de Belfort")
d = norm_addr("100 Main Street, Paris, TX", "US")
check(d["region"] == "" and "paris" in d["toks"] and d["state"] == "tx", f"4 US Paris untouched: {d}")
d = norm_addr("Nord, 12 Rue Nationale, Lille", "France")
check(d["region"] == "hauts de france" and d["hnum"] == "12", f"4 region first component: {d}")
check(norm_addr("18 Rue de Lille, Tourcoing", "France")["region"] == "", "4 no region when absent")

# ---------------------------------------------------------------- step 5: learned dictionary hook
saved = translit.LEARNED
translit.LEARNED = {"sistams": "systems"}
try:
    check("systems" in translit.translit_tokens("शिवा सिस्टम्स"), "5 learned dict applied")
    check(translit.translit_tokens("प्राइवेट लिमिटेड") == "private limited", "5 FIXUPS still apply outside the dict")
    translit.LEARNED = {"praivet": "custom"}
    check(translit.translit_tokens("प्राइवेट") == "custom", "5 learned dict wins over FIXUPS")
    translit.LEARNED = {}
    check(translit.translit_tokens("प्राइवेट") == "private", "5 empty dict falls back to FIXUPS")
finally:
    translit.LEARNED = saved
check(isinstance(translit._load_learned(), dict), "5 loading never fails")

# ---------------------------------------------------------------- step 6: phon_key2
check(phon_key("green jain products") == "grn jn prdkts", f"6 phon_key unchanged: {phon_key('green jain products')}")
check(phon_key2("yunaited bijanes") == phon_key2("united business"), f"6: {phon_key2('yunaited bijanes')} vs {phon_key2('united business')}")
# real data (v1 India blocking misses)
check(phon_key2("anand business") == phon_key2("anant pichinas"), f"6 real t/d + ch/s: {phon_key2('anand business')} vs {phon_key2('anant pichinas')}")
known_failure("6 real v/bh: best ventures ~ besht bhenychars",
              lambda: (phon_key2("best ventures"), phon_key2("besht bhenychars")))
known_failure("6 real ch/k: tech consulting ~ tek kansalting (covered by phon_key (key1) in blocking)",
              lambda: (phon_key2("tech consulting"), phon_key2("tek kansalting")))
# synthetic checks of the individual folding rules
check(phon_key2("chennai silks") == phon_key2("jennai silks") == phon_key2("sennai silks"), "6 synthetic ch/j/s")
check(phon_key2("pooja bakers") == phon_key2("buja pakers"), "6 synthetic p/b")
check(phon_key("tech consulting") == phon_key("tek kansalting"), "6 key1 unchanged: ch/k")
check(phon_key2("perfect engineering") == phon_key2("paraphekt enjiniyaring"), "6 g/j")
check(phon_key2("store 12") == "str 12", f"6 digits untouched: {phon_key2('store 12')}")
check(phon_key2(core("यूनाइटेड बिजनेस")) == phon_key2(core("United Business")), "8 devanagari phon_key2")

# ---------------------------------------------------------------- step 7: anyascii replaces unidecode
check(core("LLC Moncada Léarning Center") == "moncada learning center", "7 accents")
check(core("Établissements Dëleves EURL") == "etablissements deleves", f"7: {core('Établissements Dëleves EURL')}")
check(core("OZT ÀMICALE SAS") == "ozt amicale", "7 À")
check(core("Kritesh Fínance LLP") == "kritesh finance", "7 í")
check(core("Sanders Coastal Fl�x L.L.C.") == "sanders coastal flx", "7 replacement char dropped")
check(norm_addr("9 B CITÉ MOUNEYRA, BORDEAUX", "France")["full"] == "9 b cite mouneyra bordeaux", "7 addr accents")
check(core("Agra Éxports Pvt Ltd") == "agra exports", "7 É")

# ---------------------------------------------------------------- step 8: state codes across scripts
tg = {norm_addr(f"22-3-894, Charminar, Hyderabad, {x}", "India")["state"] for x in ("Telangana", "TG", "తెలంగాణ", "TS")}
check(tg == {"tg"}, f"8 telangana: {tg}")
mh = {norm_addr(f"A-121, Mumbai, {x}", "India")["state"] for x in ("Maharashtra", "MH", "महाराष्ट्र")}
check(mh == {"mh"}, f"8 maharashtra: {mh}")
wb = {norm_addr(f"216 M B Road, Kolkata, {x}", "India")["state"] for x in ("West Bengal", "WB", "পশ্চিমবঙ্গ")}
check(wb == {"wb"}, f"8 west bengal: {wb}")
ka = {norm_addr(f"3532, Bangalore, {x}", "India")["state"] for x in ("Karnataka", "KA", "ಕರ್ನಾಟಕ")}
check(ka == {"ka"}, f"8 karnataka: {ka}")

# ---------------------------------------------------------------- round 3.1: zero-width joiners
check(translit.translit_tokens("ఎల్‌ఎల్‌పీ") == "llp", f"r3.1: {translit.translit_tokens('ఎల్‌ఎల్‌పీ')!r}")
check(translit.transliterate("ఎల్‌ఎల్‌పీ") == "elelpi", "r3.1 no zero-width chars left")
# real data (v2 India miss)
check(norm_name("ఫస్ట్ కన్సల్టింగ్ ఎల్‌ఎల్‌పీ")[1:4:2] == ("first consulting", "llp"), f"r3.1 real: {norm_name('ఫస్ట్ కన్సల్టింగ్ ఎల్‌ఎల్‌పీ')}")

# ---------------------------------------------------------------- round 3.2: pra. li.
# real data (v2 India misses)
check(core("डिजिटल मीडिया प्रा. लि.") == "digital media", f"r3.2: {norm_name('डिजिटल मीडिया प्रा. लि.')}")
check(core("इंडो वेंचर्स प्रा. लि.") == "indo ventures", f"r3.2: {norm_name('इंडो वेंचर्स प्रा. लि.')}")
check(core("फॉर्च्यून लॉजिस्टिक्स प्रा. लि.") == "fortune logistics", f"r3.2: {norm_name('फॉर्च्यून लॉजिस्टिक्स प्रा. लि.')}")
saved = translit.LEARNED
translit.LEARNED = {}
try:
    check(norm_name("डिजिटल मीडिया प्रा. लि.")[0].endswith("private limited"), "r3.2 FIXUPS fallback -> private limited")
finally:
    translit.LEARNED = saved

# ---------------------------------------------------------------- round 3.3: country-aware abbreviations
# real data (v2 India miss)
d = norm_addr("Coimbatore South, Coimbatore, T.V. Samy Road East, R S Puram, Tamil Nadu, 146", "India")
check("rue" not in d["toks"] and d["state"] == "tn", f"r3.3 India R S Puram: {d['toks']}")
check("rue" in norm_addr("63 R. DE DIEPPE, LILLE", "France")["toks"], "r3.3 France r -> rue")
d = norm_addr("12 St Paul Street, Boston, MA", "US")
check("street" in d["toks"] and "saint" not in d["toks"], f"r3.3 US st: {d['toks']}")
d = norm_addr("3 Bd St Michel, Bordeaux", "France")
check(d["toks"][:4] == ["3", "boulevard", "saint", "michel"], f"r3.3 France bd/st: {d['toks']}")
d = norm_addr("5 ter Rue Pierre Dignac, La Teste-de-Buch", "France")
check("terrace" not in d["toks"] and "ter" not in d["toks"], f"r3.3 France 'ter' is a house-number suffix: {d['toks']}")
d = norm_addr("Minneapolis MN, 55 Lake St", "US")
check("main" not in d["toks"], f"r3.3 US mn is not main: {d['toks']}")
check("near" in norm_addr("Nr Fortis Hospital, Mumbai", "India")["toks"], "r3.3 India nr")
check("near" not in norm_addr("Nr Fortis Hospital, Mumbai", "US")["toks"], "r3.3 IN table not applied to US")
d = norm_addr("12 R Main St, Berlin", "Germany")
check("rue" not in d["toks"] and "street" in d["toks"], f"r3.3 other country gets GENERIC only: {d['toks']}")
check(norm_addr("12 R Main St, Berlin")["toks"] == d["toks"], "r3.3 empty country == GENERIC")

# ---------------------------------------------------------------- round 3.4: "(W)" / "(E)" after a locality
check("west" in norm_addr("Flat 12, Andheri (W), Mumbai, Maharashtra", "India")["toks"], "r3.4 Andheri (W)")
check("east" in norm_addr("Shop 4, Kandivali (E), Mumbai, Maharashtra", "India")["toks"], "r3.4 Kandivali (E)")
# real data (v1 India log)
d = norm_addr("Laxmi Towers, C 25, G Block, Behind Icici Bank Ltd, Bandra Kurla Complex, Bandra (E), Mumbai, Mumbai City, Maharashtra", "India")
check("east" in d["toks"], f"r3.4 real Bandra (E): {d['toks']}")
# synthetic: the "never before no" guard, which only matters once "no" is removed and the letter lands between a number and a street type
check("south" not in norm_addr("12 S No 5 Road, Pune", "India")["toks"], "r3.4 guard: letter before 'no' is never a directional")

# ---------------------------------------------------------------- round 3.5: misspelt legal suffixes
# real data (v2 India misses)
check(core("Tech Finance Primvmate Limited") == "tech finance", f"r3.5: {norm_name('Tech Finance Primvmate Limited')}")
check(core("Perfect Services Privalte Limited") == "perfect services", f"r3.5: {norm_name('Perfect Services Privalte Limited')}")
check(norm_name("Perfect Services Privalte Limited")[3] == "limited private", "r3.5 canonical suffix recorded")
check(core("Primrose Traders") == "primrose traders", "r3.5 guard: Primrose")
check(core("Privalte Limited Traders") == "privalte traders", "r3.5 first token never stripped")
check(core("Tejaksh Devemoperspitae Private Limited") == "tejaksh devemoperspitae", "r3.5 real: badly corrupted token next to a suffix is kept (JW below threshold)")
# synthetic, documenting the 0.90 threshold (at 0.85 these real words were stripped from ~5.5k S1 names)
check(core("Pediatric Dental Practice") == "pediatric dental practice", "r3.5 threshold: practice kept")
check(core("Blue Prime Limited") == "blue prime", "r3.5 threshold: prime kept")

# ---------------------------------------------------------------- round 4.1: aliases (all real train S2/S3 names)
check(core("Dovadovadrex formerly known as Satterwhite and Massengill PLLC") == "satterwhite and massengill",
      f"r4.1 formerly known as: {norm_name('Dovadovadrex formerly known as Satterwhite and Massengill PLLC')}")
# alias -> must equal the core of its ground-truth S1 record
for alias_name, s1_name in [
        ("Avitavoyuma doing business as Straight Edge Diner", "Straight Edge Diner"),
        ("Wexvio trading as Piedmont Charities Inc", "Piedmont Charities Inc"),
        ("Lumjax d/b/a Geon Arch", "Geon Arch"),
        ("Orbimirax DBA KGX Smart Taiwan L.L.C.", "KGX Smart Taiwan L.L.C."),
        ("Umbrajax aka Avc Conditioning Pvt Ltd", "Avc Conditioning Pvt Ltd"),
        ("Quozephkelo aka Genevieve Boros, D.C.", "Genevieve Boros, D.C."),
        ("Dovakelodova t/a Maid Cafe", "Maid Cafe"),
        ("Brixlum t/a Getavue Income, Inc", "Getavue Income, Inc"),
        ("Xylolyraarc t/a Faridabad Holidays Private Limited", "Faridabad Holidays Private Limited")]:
    check(core(alias_name) == core(s1_name) and norm_name_ex(alias_name)["alias"] == 1,
          f"r4.1 {alias_name!r}: {norm_name_ex(alias_name)} vs {core(s1_name)!r}")
for alias_name, want in [("Rizavantage One D.B.A. Golden Tavern", "golden tavern"),
                         ("Fayesyn F/K/A All Dynamic Telecom LLC", "all dynamic telecom"),
                         ("Korjaxio a/k/a Crochet, Palmer and Flett LP", "crochet palmer and flett"),
                         ("Orbivantage fka Shyam Trading Private Limited", "shyam trading"),
                         ("Wexjax formerly Horizon Mountain Securities LP", "horizon mountain securities"),
                         ("Kelodova née Vanguard Packaging Solutions LLC", "vanguard packaging solutions"),
                         ("Halovera One née Services Grace Management Private Limited", "services grace management")]:
    check(core(alias_name) == want, f"r4.1 {alias_name!r}: {norm_name(alias_name)}")
# leading keyword: dropped on both sides (S1 contains it too)
check(core("Trading As Packaging Industries Private") == "packaging industries", f"r4.1 leading: {norm_name('Trading As Packaging Industries Private')}")
check(core("Trading As Packaging Private Limited") == "packaging", "r4.1 leading keyword in the S1 name")
check(norm_name_ex("Trading As Packaging Industries Private")["alias"] == 0, "r4.1 leading keyword is not an alias")
check(core("T/A Systems Ínc.") == core("T/A Systems Inc."), "r4.1 real t/a pair")
check(core("LLP Dba Polytechnic") == core("Dba Polytechnic Private Limited"), f"r4.1 moved suffix before keyword: {norm_name('LLP Dba Polytechnic')}")
# plain "nee" is a surname / typo in the data, only accented "née" is an alias keyword
check(core("Martin, Nee & Fisher Center") == "martin nee and fisher center", f"r4.1 surname Nee: {norm_name('Martin, Nee & Fisher Center')}")
check(core("Ear Nee & Throat Clinic") == "ear nee and throat clinic", "r4.1 'Nee' typo for Nose is kept")
# synthetic: "also known as" never occurs in the data
check(core("Qux Labs also known as Delta Plumbing LLC") == "delta plumbing", "r4.1 synthetic also known as")

# ---------------------------------------------------------------- round 4.2: ID tags, domain tails, edge junk (real)
for raw, want, dom in [("zlfinancial.com (ID: 87113)", "zlfinancial", 1), ("srijitrading.com - 1157416119", "srijitrading", 1),
                       ("*** mohaliwelfarepublic.com", "mohaliwelfarepublic", 1), ("#INDUSTRIESENRICH", "industriesenrich", 0),
                       ("Laxmi  Foundation (ID: 10654)", "laxmi foundation", 0), ("PRIMARYLEBANONCARE.COM #6463", "primarylebanoncare", 1),
                       (">> dentistryhealth.com", "dentistryhealth", 1), ("RIYA &", "riya", 0), ("Nexiq Science,", "nexiq science", 0),
                       ("*** Sai Tech Private Limited", "sai tech", 0), ("-- Holloway Peak Inc Seafood", "holloway peak seafood", 0),
                       ("Peak  Nexpoint Incorporated (ID: 30420)", "peak nexpoint", 0)]:
    d = norm_name_ex(raw)
    check(d["core"] == want and d["domain"] == dom, f"r4.2 {raw!r}: {d}")
check(core("B+ Retail Inc") == "b plus retail", "r4.2 inner '+' kept")

# ---------------------------------------------------------------- round 4.3: lookalike characters (real)
check(core("Madhav 5ervices LLP") == "madhav services", f"r4.3 5ervices: {norm_name('Madhav 5ervices LLP')}")
check(core("R5G SUCCESS PVT (LTD)") == core("Rsg Success Pvt Ltd") == "rsg success", f"r4.3 R5G: {norm_name('R5G SUCCESS PVT (LTD)')}")
check(core("5G Telecom Services") == "5g telecom services", "r4.3 synthetic guard: 1-letter token untouched")
check(core("5th Avenue Deli") == "5th avenue deli", "r4.3 synthetic guard: ordinal untouched")
# real S1 tokens: digit runs are numbers, not lookalike letters
check("no50vysya" in core("No50Vysya Bank Colony 100 Ft Road Hospital").split(), f"r4.3 digit run kept: {norm_name('No50Vysya Bank Colony')}")
check("complex15" in core("Cotton Complex15 Residency Road Bangalore Singh").split(), "r4.3 digit run kept (complex15)")
saved_vocab = normalize.NAME_VOCAB
normalize.set_name_vocab({"infra": 9999, "inc": 238309, "lnc": 14, "india": 61241, "harnam": 25, "swastik": 300,
                          "best": 20000, "gulf": 400, "real": 3000, "lime": 80, "limited": 500000})
try:
    check(core("Harnam lnfra (India) Private Limited") == "harnam infra india", f"r4.3 lnfra: {norm_name('Harnam lnfra (India) Private Limited')}")
    check(core("Swastik lnfra Pridate Limited") == "swastik infra", f"r4.3 real v3 miss: {norm_name('Swastik lnfra Pridate Limited')}")
    check(core("lnc Best Gulf Real,") == "best gulf real", f"r4.3 lnc (seen 14x in S1, below the vocabulary floor): {norm_name('lnc Best Gulf Real,')}")
    check(core("Lime Solutions") == "lime solutions", "r4.3 vocabulary word with an l is never rewritten")
    # real tokens that the unrestricted rule rewrote (S1 diff): rare real names must stay
    normalize.set_name_vocab({"maria": 900, "marla": 12, "bianca": 300, "blanca": 10, "nettie": 50, "nettle": 9,
                              "limited": 500000, "corporation": 90000, "private": 400000, "industries": 70000})
    check(core("Marla Blanca Nettle Studio") == "marla blanca nettle studio", f"r4.3 real names kept: {norm_name('Marla Blanca Nettle Studio')}")
    check(core("Acme Llmited") == "acme", f"r4.3 mid-word l in a legal suffix (llmited seen 13x): {norm_name('Acme Llmited')}")
    check(core("Acme Corporatlon") == "acme" and core("Acme Prlvate Limited") == "acme", "r4.3 corporatlon / prlvate")
    check(core("Acme lndustries") == "acme industries", "r4.3 first-letter repair")
finally:
    normalize.set_name_vocab(saved_vocab)
check(core("Harnam lnfra (India) Private Limited") == "harnam lnfra india", "r4.3 no vocabulary -> no l/i repair")

# ---------------------------------------------------------------- round 4.4: honorific keep-rule (real)
check(core("Shree Consultants Limited") == "shri consultants", f"r4.4: {norm_name('Shree Consultants Limited')}")
check(core("श्री कंसल्टेंट्स लिमिटेड") == core("Shree Consultants Limited"),
      f"r4.4 real v3 miss: {norm_name(chr(0x936) + chr(0x94d) + chr(0x930) + chr(0x940) + ' x')}")
check(core("Mr SHAKTI IMPEX PRIVATE LIMITED") == "shakti impex", "r4.4 two core words: honorific still removed")

# ---------------------------------------------------------------- round 4.5: Om (real)
check(core("ఓం గ్లోబల్ ప్రైవేట్ లిమిటెడ్") == core("Om Global Private Limited"),
      "r4.5 Telugu Om")
check(translit.translit_tokens("ಓಂ") == "om", "r4.5 Kannada Om")
check(core("ੴ ਅਲਫ਼ਾ ਸਰਵਿਸਿਜ਼ ਐਲਐਲਪੀ") == core("Om Alpha Services LLP"),
      f"r4.5 Ik Onkar: {norm_name(chr(0xa74) + ' x')}")

# ---------------------------------------------------------------- round 4.6: new columns
d = norm_name_ex("Mohali Welfare Public Limited")
check(d["sq_full"] == "mohaliwelfarepubliclimited" and d["sq"] == "mohaliwelfare", f"r4.6 sq_full: {d}")

# ---------------------------------------------------------------- regression: earlier behaviour kept
check(core("Orbiarc Formerly Sanders Coastal Flex L.L.C.") == "sanders coastal flex", "reg formerly")
check(core("Gildkelo D.B.A. Mumbai Ventures Private Limited") == "mumbai ventures", "reg dba")
check(core("valleysports.com") == "valleysports", "reg domain")
check(core("SHIVSHAKTI VIDYALAYA OVERSEAS CORPORATION | www.shivshakti.com") == "shivshakti vidyalaya overseas", "reg pipe")
check(core("राम मार्केटिंग प्राइवेट लिमिटेड") == "ram marketing", "reg devanagari")
d = norm_addr("02455 Lass Ave, <NULL>, Kingman, Arizona", "US")
check(d["hnum"] == "2455" and d["state"] == "az" and d["full"] == "2455 lass avenue kingman", f"reg US: {d}")
d = norm_addr("3613 FOUR LAF WAY, PMB 3637, ANTIOCH, TN", "US")
check(d["nums"] == ["3613"] and d["street"] == "four laf way", f"reg pmb: {d}")
d = norm_addr("1 Ivanhoe Ave, PO Box 6009, Cincinnati, Ohio", "US")
check(d["nums"] == ["1"], f"reg po box: {d['nums']}")
d = norm_addr("5174-B SHALLOWFORD RD, LEWISVILLE, NC", "US")
check(d["hnum"] == "5174-b" and d["hnum_digits"] == "5174", f"reg 5174-B: {d}")
check(norm_addr("")["full"] == "" and norm_addr("")["region"] == "", "reg empty")

print(f"ALL {PASSED} CHECKS PASSED")
for msg, fn in KNOWN_FAILURES:
    a, b = fn()
    status = "NOW PASSES (promote to check)" if a == b else "still failing"
    print(f"KNOWN FAILURE [{status}] {msg}: {a!r} vs {b!r}")
