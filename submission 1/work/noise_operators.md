# Noise operators: S1 vs matched S2/S3 records (train ground truth)

Sample: 5,000 matched pairs per (country, source), seed 0. Each pair gets every operator that fires (multi-label), so columns do not sum to 100%. Percentages are of the pairs in that cell.

Direction: the operator describes how the matched record differs from the S1 record. S1 itself is noisy too (typos, suffix variants), so some operators run in both directions.

Name token operators (dropped / appended / typo / reordered ...) are computed on normalised cores and skip transliterated and domain-style names, whose differences are artefacts of those operators.

## Key findings

1. **Address noise dominates India.** Truncation to fewer components (S2 53%, S3 35%), components reordered (29-34%), house number changed (20%), an extra number added (14-15%), "H.no/#/Door No" prefix (11-12%), state in native script (22-23%), and S3 abbreviates the state (64%). **US** is mostly formatting: street words abbreviated in both sources (43-45%), S2 upper-cases the address (88%), S3 spells out the state (90%).
2. **Name noise.** Legal suffix dropped (19-25%), moved away from the end (9-14%), or changed form (4-12%). A core token dropped (9-19%). A word appended (9-12%): `center`, `services`, `service` and `partners` are 71% of appends, random letter strings 17%, numbers 6%. Honorifics are added only in India (8%: m/s, smt, mr, dr, sri, shri). Native script: India S2 23%, S3 13%. Domain-style names 4-5%, always `.com`.
3. **Aliases occur only in S3** (3-4% of pairs). The prefix is a pseudo-word built from a small morpheme set (vera, riza, tavo, pyra, halo, belo, lyra, orbi, ...) or labs/one/sys/co. The same generator produces the "name replaced" cases (1-3%, e.g. `Orbivantage`, `DELTALYRA`). **About a third of aliases use forms that the pipeline's `norm_name` does not handle**: `trading as`, `d/b/a`, `aka`, `t/a`, `doing business as`, and `formerly known as` (the name keeps "known as").
4. **Typos.** Lookalike substitutions `s->5` and `i->l` are 14% of name typos. The pipeline only repairs `0/1`. `(ID: 12345)` tags are rare in the sample (0.4%) but number 30,919 across train S2/S3.
5. **Transliteration dictionary.** Only 0.9% of Indic tokens in matched pairs stay unresolved (10 distinct). Most are Latin spelling variants that phon_key2 already matches (lakshmi/laxmi, jay/jai). The S1 spelling varies in both directions, so a dictionary entry cannot fix them. Two are real transliteration gaps: `ಓಂ -> on` (should be `om`) and `ੴ -> ''`.
6. **Distractor-only vocabulary.** US: `midtown`, `northside`, `greater`, `eastgate` occur in about 18.8k unmatched train S2/S3 records each, never in a matched record or S1, and about 19.3k each in test (4.7% of US distractors). India: 71 transliterated shop words (`medikals`, `bekari`, `pharnichar`, ...), 4.4% of India distractors, at the same rate in test. This is a strong negative signal, but it is a generator artefact and unknown for France.
7. The misspelt-suffix rule's "never strip the first token" guard affects only 0.1-0.2% of India pairs, mostly merged tokens like `ssprivate`.

## Caveats

- Multi-label: one pair can trigger several operators, and some detectors overlap. A one-digit house-number change also counts as "invented extra number". A suffix typo below the 0.90 threshold (e.g. `psrifate`) also counts as "word appended".
- Direction is S1 -> matched record, but S1 is noisy too (typos, suffix variants), so some operators run in both directions.
- Token-level name operators skip native-script and domain-style names.

## Operator frequency

| operator | US S2 | US S3 | India S2 | India S3 |
|---|---:|---:|---:|---:|
| A address empty | 5.3% | 4.7% | 3.7% | 4.6% |
| A case changed (mixed->upper) | 88.1% | 0.0% | 23.8% | 0.0% |
| A components added | 3.1% | 3.2% | 2.5% | 6.1% |
| A components reordered | 24.5% | 13.9% | 28.9% | 34.2% |
| A house number changed | 11.3% | 11.0% | 20.5% | 20.0% |
| A house number dropped | 7.6% | 7.6% | 0.9% | 2.2% |
| A house-number prefix added (H.no/#/Door No) | 4.8% | 9.5% | 12.4% | 10.8% |
| A invented extra number | 5.6% | 7.3% | 14.9% | 13.6% |
| A landmark phrase dropped | 0.0% | 0.0% | 1.4% | 4.0% |
| A leading zero added to number | 4.9% | 4.5% | 3.9% | 3.6% |
| A native script (some component) | 0.0% | 0.0% | 23.7% | 22.1% |
| A null placeholder inserted | 2.7% | 2.9% | 1.9% | 1.8% |
| A state form abbr->full | 0.1% | 89.5% | 0.0% | 0.0% |
| A state form full->abbr | 0.0% | 0.0% | 0.0% | 63.8% |
| A state form full->script | 0.0% | 0.0% | 23.3% | 21.7% |
| A street word abbreviated | 44.6% | 42.9% | 0.0% | 0.0% |
| A street word expanded | 0.1% | 0.4% | 0.0% | 0.0% |
| A truncated (fewer components) | 13.5% | 2.6% | 53.3% | 35.3% |
| A typo in word (edit 1-2) | 9.5% | 9.3% | 3.9% | 2.2% |
| A unit/PO box/PMB/floor added | 2.7% | 2.6% | 0.0% | 0.0% |
| N '(ID: n)' tag appended | 0.4% | 0.3% | 0.4% | 0.4% |
| N @handle-style name | 0.4% | 0.4% | 0.4% | 0.3% |
| N alias form not handled by norm_name | 0.0% | 1.4% | 0.0% | 1.1% |
| N case changed (mixed->lower) | 7.7% | 8.2% | 5.5% | 6.2% |
| N case changed (mixed->upper) | 23.2% | 3.0% | 16.5% | 2.7% |
| N decorative symbol prefix | 1.9% | 2.5% | 1.6% | 2.1% |
| N decorative symbol suffix | 2.0% | 2.1% | 0.5% | 0.4% |
| N domain + trailing id/number | 0.0% | 0.0% | 0.0% | 0.1% |
| N domain appended ( | www.x.com) | 0.2% | 0.4% | 0.2% | 0.3% |
| N domain-style name | 5.2% | 5.4% | 3.8% | 4.3% |
| N double space | 12.0% | 11.2% | 10.2% | 11.1% |
| N hashtag-style name | 0.3% | 0.4% | 0.3% | 0.5% |
| N honorific added | 0.5% | 0.3% | 8.2% | 8.5% |
| N invented prefix + alias keyword (formerly/dba/...) | 0.0% | 4.1% | 0.0% | 3.3% |
| N legal suffix added | 10.7% | 7.9% | 3.4% | 3.0% |
| N legal suffix bracketed | 3.3% | 3.1% | 3.7% | 3.8% |
| N legal suffix dropped | 18.5% | 18.5% | 21.0% | 24.8% |
| N legal suffix form changed | 5.1% | 3.8% | 11.6% | 11.7% |
| N legal suffix misspelt | 0.0% | 0.0% | 0.5% | 0.8% |
| N legal suffix moved (not at end) | 8.8% | 9.3% | 11.9% | 13.5% |
| N misspelt suffix as first token (kept by first-token rule) | 0.0% | 0.0% | 0.2% | 0.1% |
| N name replaced (no token overlap) | 1.7% | 1.7% | 1.0% | 2.7% |
| N token dropped | 17.5% | 19.2% | 8.9% | 12.9% |
| N token duplicated | 2.2% | 1.8% | 1.0% | 1.5% |
| N token heavily corrupted (edit >2) | 4.7% | 5.1% | 3.7% | 3.8% |
| N tokens merged (no space) | 0.7% | 0.8% | 0.8% | 1.0% |
| N tokens reordered | 4.3% | 4.0% | 1.1% | 1.5% |
| N transliterated script | 0.0% | 0.0% | 23.4% | 13.0% |
| N typo (edit distance 1-2) | 6.0% | 5.4% | 4.3% | 4.1% |
| N word appended | 8.6% | 9.5% | 8.7% | 11.9% |
| N word inserted | 1.4% | 1.4% | 0.3% | 0.5% |
| N word prepended | 0.3% | 0.7% | 0.4% | 0.5% |

## Examples (3 real pairs per operator)

### A address empty

- [US S2] S1 `Forman and Wyman Berto Inc` \| `3404 Country Club Road, Arlington, TX`<br>S2 `Forman and Wyman Berto [Inc]` \| `(empty)`
- [US S3] S1 `Painters Local 503` \| `MO, 1420 Herron Drive, Jefferson City`<br>S3 `Painters-L0cal 503` \| `(empty)`
- [India S2] S1 `Mathura Agro Private Limited` \| `Govind Nagar, F-807, Mathura, Uttar Pradesh`<br>S2 `Mathura Agro Private Ltd` \| `(empty)`

### A case changed (mixed->upper)

- [US S2] S1 `Houston Pioneer Association, LLC` \| `1707 Gulf Bank Road, Houston, TX`<br>S2 `Houston Pioneer Association,` \| `1707 GULF BANK RD, PMB 8031, HOUSTON, TX`
- [India S3] S1 `Supreme Southern Ventures Private Limited` \| `9, Ngo Colony, Chromepet, 600 044, Tamil Nadu`<br>S3 `Supreme Sdortumhrn Ventures Private Limited` \| `9, 600 044, TN`
- [India S2] S1 `(india) Karan India Associates` \| `Casagrand Arena, Villa, No.426 Mathur Village, Sriperumbudur, Kanchipuram, Tamil Nadu`<br>S2 `indiakaranindia.com` \| `CASAGRAND ARENA, VILLA, NO.426 MATHUR VILLAGE, SRIPERUMBUDUR, தமிழ்நாடு`

### A components added

- [US S2] S1 `YXA Insurance Clinic` \| `Fort Worth, 1916 Dakar Road, TX`<br>S2 `YXA INSURANCE  CLINIC` \| `191 DAKAR RD, PO BOX 4137, FORT WORTH, TX`
- [US S3] S1 `Rate LLC` \| `Arlington, TX, 6401 Alcott Drive`<br>S3 `Rate LLC Center` \| `6401-6405 Alcott Dr, PMB 8009, Arlington, Texas`
- [India S3] S1 `Neemrana Education Limited` \| `5D2 Dwing 5Thflr Gundecha, Onclave, Kherani Rd, Mumbai, Maharashtra`<br>S3 `Neemranaeducation.Com` \| `Door No ##5D2 Dwing 5Thflr Gundecha, Onclave, Kherani Rd, Bombay, Mumbai, MH`

### A components reordered

- [US S2] S1 `Torres Douglas LLC` \| `1221 Reservoir Road, Unit Apt 423, Little Rock, AR`<br>S2 `Torres-Douglas LLC` \| `1221 RESERVOIR ROAD, AR, LITTLE ROCK`
- [India S3] S1 `Future Lakshmi Consultancy Private Limited` \| `Bangalore, Bengaluru, Property No. 58, Hospital Road, Shivaji Nagar, Ward No. 79, Karnataka, Ferozes Manor`<br>S3 `Future Lakshmi Consultancy Private Ltd` \| `Ferozes Manor, Property No. 58, Hospital Road, Shivaji Nagar, Ward No. 79, Bangalore, KA`
- [India S2] S1 `Baba Foods Limited` \| `Mysuru, Karnataka, Mysore, No.29A, Ground Floor, Adichunchanagiri Main Road, K Block, Kuvempunagara`<br>S2 `ಬಾಬಾ ಫುಡ್ಸ್ ಲಿಮಿಟೆಡ್` \| `NO.29A, MYSURU, Karnataka`

### A house number changed

- [US S3] S1 `Peters, Tove, P.A. LP` \| `13627 32nd Place, Phoenix, AZ`<br>S3 `Peters, Tove,` \| `13627-13631 32nd Place, Phoenix, Arizona`
- [India S2] S1 `Classic Technology Private Limited` \| `Maharashtra, Pune City, Pokale Mala, Sn-38/3/5/2 Kondhawa Kd, Pune`<br>S2 `Classic Technology-Private Limited` \| `SN-#38/3/5/2 KONDHAWA KD, POKALE MALA, PUNE CITY, Maharashtra`
- [India S3] S1 `Best It Private Limited` \| `Fl-604, Bldg-D-Vasudha Sn-126, D.S.K.Vishwa Dhairy, Pune, Maharashtra`<br>S3 `M/s Best It Privte Limited | www.bestitpr.com` \| `Pune, 14 Fl-604, MH`

### A house number dropped

- [India S2] S1 `Capital Matha Private Limited` \| `North 24 Parganas, Salua Muslim Para, West Bengal, P.O. Rajarhat-Gopalpur, Rajarhat`<br>S2 `CAPITAL MATHA-PRIVATE` \| `SALUA MUSLIM PARA, P.O. RAJARHAT-GOPALPUR, RAJARHAT, West Bengal`
- [India S3] S1 `Athma Food Private Limited` \| `Bld - B, Nivedita Terrace 65/2, Kedari Nagar, Wanawadi, Pune, Maharashtra`<br>S3 `ATHMA FOOD PRIVATE LIMITED` \| `Bld - B, Poona, MH`
- [US S2] S1 `Better Fresh Constellation` \| `335 Alex Drive, Coppell, TX`<br>S2 `Better Fresh Constellation Co` \| `ALEX DRIVE, COPPLL, TX`

### A house-number prefix added (H.no/#/Door No)

- [India S2] S1 `Seven East Impex Private Limited` \| `626 Bazaria Sharki-2, Bazaria Shark, Ghaziabad, Uttar Pradesh`<br>S2 `सेवन ईस्ट इम्पेक्स प्राइवेट लिमिटेड` \| `H.NO 626  BAZARIA SHARKI-2, BAZARIA SHARK, GHAZIABAD, Uttar Pradesh`
- [US S3] S1 `535 Commerce Apartments` \| `334 County Rd 135, Unit 22, Athens, TN`<br>S3 `535 COMMERCE APARTMENTS` \| `334 County Rd 135, # 22, Athens, Tennessee`
- [US S2] S1 `Matos Premier Precious Inc` \| `102 Lockwood Drive, Morehead City, NC`<br>S2 `Matos Premier Precious  Inc` \| `MOREHEAD CITY, #102 LOCKWOOD DRIVE, NC`

### A invented extra number

- [US S2] S1 `@ Fit 6 U Inc` \| `20231 N Shore Road, Tahuya, WA`<br>S2 `@ fit 6 u inc` \| `20232 N SHORE ROAD, TAHUYA, WA`
- [US S3] S1 `Vision National Group` \| `1159 La Contessa Street, Salt Lake City, UT`<br>S3 `Vision National` \| `3159 La Contessa Street, Salt Lake City, Utah`
- [India S3] S1 `Boisar Dairy Private Limited` \| `Plot No. J-23 (Part) Midc, Tarapur - Boisar, Boisar, Thane, Maharashtra`<br>S3 `Private Boisar Dairy Ltd` \| `#647 Plot No. J-23 (Part) Midc, Boisar, Thane, महाराष्ट्र`

### A landmark phrase dropped

- [India S3] S1 `My Services Pvt Ltd` \| `F-67, 1St Floor, Haware Fantasia Opp.Vashi Railway Station, Sec-30A, Vashi, Mumbai, Thane, Maharashtra`<br>S3 `My Services Pvt Limited` \| `Hn 291 F-67, Mumbai, MH`
- [India S2] S1 `Dream Investments Private Limited` \| `Shop No 3, Sebiyan Apartment, Wing - A S No 2/1/1 Nr Indu Lawns, Pune, Maharashtra`<br>S2 `ड्रीम इन्वेस्टमेंट्स प्राइवेट लिमिटेड` \| `H.NO #3, PUNE, महाराष्ट्र`
- [India S3] S1 `Imperial Technologies LLP` \| `6/348, Eyesees Complex, First Floor, Near To Union Bank Of India, Opposite Of Krishna Bar, Thrissur, Kerala`<br>S3 `Imperia1 Technologies Llp` \| `6/348, Thrissur, KL`

### A leading zero added to number

- [India S2] S1 `Ram Investments Limited` \| `Kolkata, West Bengal, Howrah, A-402, Mangalam 24/26 Hemanta Basu Sarani, Kolkata`<br>S2 `রাম ইনভেস্টমেন্টস লিমিটেড` \| `A-4-02, MANGALAM 24/26 HEMANTA BASU SARANI, KOLKATA, HOWRAH, KOLKATA, West Bengal`
- [US S3] S1 `Mcnally Creative Advantage LLC` \| `622 Bayview Point, Schaumburg, IL`<br>S3 `Mcnally Creative Advantage` \| `00622 Bayview Pt, Schaumburg, Illinois`
- [US S2] S1 `Lauryn's Vanguard Book Store` \| `300 Pgw Drive, Elkin, NC`<br>S2 `Lauryn's Vanguard Book Store` \| `00300 PGW DRIVE, ELKIN, NC`

### A native script (some component)

- [India S3] S1 `Sparta Seva Samiti` \| `199 New Patel Nagar, Bharat Doctor, Orai, Jalaun, Uttar Pradesh`<br>S3 `Sparta Seva Samiti Ltd` \| `No 199 New Patel Nagar, Orai, Jalaun, उत्तर प्रदेश`
- [India S2] S1 `Sangeeth Public School` \| `Jambudiya, Morbi, Rajkot, Gujarat`<br>S2 `Shri SANGEETH PUBLIC SCHOOL CORP` \| `JAMCUDIYA, MORBI, ગુજરાત`
- [India S3] S1 `Gangavi Solutions Pvt Ltd` \| `S/O Ram Singh Village Bachhoana P.O.- Bachhoana, Budhlada, Mansa, Punjab`<br>S3 `Gangavi Solutions Pvt Limited` \| `Budhlada, Mansa, H.no 753 S/o Ram Singh Village Bachhoana P.o.- Bachhoana, ਪੰਜਾਬ`

### A null placeholder inserted

- [US S3] S1 `4993 First St Holdings Inc` \| `4118 Converse Road, Durham, NC`<br>S3 `4993-First St Holdings` \| `4118 Converse Road, null, Durham, North Carolina`
- [India S3] S1 `Jain Media Private Limited` \| `C/O Shajitha N P, Ns Manzil Valakkad Elampa, Attingal, Thiruvananthapuram, Trivandrum, Kerala`<br>S3 `ജൈൻ മീഡിയ പ്രൈവറ്റ് ലിമിറ്റഡ്` \| `Thiruvananthapuram, null, Keralam, C/o Shajitha N P, Ns Manzil Valakkad Elampa, Attingal`
- [US S2] S1 `Bright Crystal Ofs Inc` \| `148 Canterbury Street, Worcester, MA`<br>S2 `bright crystal ofs inc` \| `148-D CANTERBURY ST, null, WORCESTER, MA`

### A state form abbr->full

- [US S2] S1 `Beacon Transit Global LLC` \| `8102 19th Drive, Unit 120, Phoenix, AZ`<br>S2 `Beacon Transit Global` \| `AZ, WASHINGTON, 19TH DRIVE`
- [India S2] S1 `Ace Solutions Limited` \| `Maharashtra, Nashik, Flat No.3, Prathamesh Appt, Prasanna Colony Sno.870, Near Surya Hotel, Kamod Nagar, In, Dira Nagar, Nashik`<br>S2 `एस सॉल्यूशंस लिमिटेड` \| `FLAT NO.3, PRATHAMESH APPT, PRASANNA COLONY SNO.870, NEAR SURYA HOTEL, KAMOD NAGAR, IN, DIRA NAGAR, NASHIK, Maharashtra`
- [US S3] S1 `Saunders Post LLC` \| `ID, Hailey, 100 2nd Avenue`<br>S3 `Saunders LLC  Center` \| `#89 2rd Avenue, Hailey, Idaho`

### A state form full->abbr

- [India S3] S1 `Avee Brothers Private Limited` \| `19/310/12-A, Shehzada Bagh Jalandhar Body Complex, Inderlok, Delhi, North West, Delhi`<br>S3 `Avee Brothers Prívate-Limited` \| `Delhi, 019/310/12-A, DL`
- [US S2] S1 `Ventura Star Realty` \| `DC, Washington, 1309 Congress Street, Unit 32`<br>S2 `Ventura Star Realty Inc.` \| `1309 CONGRESS ST, WASHINGTON, DC`
- [India S3] S1 `Indriya Dhaba Private Limited` \| `Bharani Colony Saligramam, Tamil Nadu, Chennai, 8, Surya Street`<br>S3 `Indriya-Dhaba Private` \| `1, Surya Street, Bharani Colony Saligramam, Chennai, TN`

### A state form full->script

- [India S3] S1 `Khalaspur Commodities LLP` \| `S/O Kuldip Singh Ferozepur Fatehgarh Sahib, Khalaspur, Fatehgarh Sahib, Punjab`<br>S3 `Khalaspur Commodities L.L.P.` \| `S/o Kuldip Singh Ferozepur Fatehgarh Sahib, Khalaspur, Fatehgarh Sahib, ਪੰਜਾਬ`
- [India S2] S1 `Bloom Group of Companies` \| `175, Kagalwala House, 2Nd Floor, Vidyanagri Marg, Santacruz(E)Behind Honda Showroom, (Metr, O Est), Kalina, Mumbai City, Maharashtra`<br>S2 `Bloom Group of Companies LLP` \| `175, KAGALWALA HOUSE, 2ND FLOOR, VIDYANAGRI MARG, SANTACRUZ(E)BEHIND HONDA SHOWROOM, (METR, O EST), KALINA, महाराष्ट्र`
- [India S3] S1 `Kolkata Realtors Private Limited` \| `54, Harish Mukherjee Road, Kolkata, Kolkata, Howrah, West Bengal`<br>S3 `Kolkata Private  Realtors Limited` \| `Howrah, পশ্চিমবঙ্গ, 74`

### A street word abbreviated

- [US S3] S1 `Moffatt Cion LLC` \| `15860 W Union Road, Unit #83, Beaverton, OR`<br>S3 `Moffatt CION LLC` \| `15860 West Union Rd, Beaverton, Oregon`
- [US S2] S1 `Setzer and Hora LLC` \| `1384 Desoto Street, Saint Paul, MN`<br>S2 `Belogild` \| `1384 DESOTO ST, SAINT PAUL, MN`
- [India S2] S1 `Raas Solutions (India) Private Limited` \| `Uttar Pradesh, Lucknow, Dev Nagar Sector 8 Indiranagar, 80`<br>S2 `raas solutions (india) private limited` \| `80, DEV NAGR SECTOR 8 INDIRANAGAR, LUCKNOW, Uttar Pradesh`

### A street word expanded

- [US S3] S1 `Socha Partners PLLC` \| `1002 Wesley Street, Fl 1, Centralia, MO`<br>S3 `Socha Partners` \| `1002 Wesley Street, Floor 1, Centralia, Missouri`
- [India S3] S1 `Esprit & Co` \| `Mewat, Haryana, Mewat, Tahsil Tauru, Kila Number 23/6 And 7/1 Of Village Dadu`<br>S3 `Brixvera` \| `Nuh, Door No 648 Kila Number 23/6 And 7/1 Of Village Dadu, Tahsil Tauru, Mewat, HR`
- [US S2] S1 `Rapid Cargo L.L.C.` \| `4110 31st Ave SW, Cedar Rapids, IA`<br>S2 `Rapid L.L.C. L.L.C. Carg0` \| `IA, 4110 31ST AVE SOUTHWEST, CEDAR RAPIDS, NULL`

### A truncated (fewer components)

- [India S2] S1 `Ritu Electricals Private Limited` \| `C/O Anjani Kumar, Manpura Hatikhana Road, Danapur, Danapur Cantt, Patna, Bihar`<br>S2 `Shri Ritu Electricals Limited Service` \| `C/O ANJANI KUMAR, MANPURA HATIKHANA ROAD, DANAPUR, DANAPUR CANTT, Bihar`
- [US S2] S1 `Vega Inc` \| `7 Margaret Street, Unit 7, Boston, MA`<br>S2 `INC. VEGA` \| `7 MARGARET STREET, BOSTON, MA`
- [US S3] S1 `Shirleen Cox Clear Cayman LLC` \| `6549 Hil Mar Drive, Unit 204, District Heights, MD`<br>S3 `Shirleen Cox Clear LLC Services` \| `6549-6553 Hil Mar Drive, District Heights, Maryland`

### A typo in word (edit 1-2)

- [India S3] S1 `Bombay Educational Society` \| `A1/48 Jai Punit Nagar Chs Ltd, Bhatt Lane Borivali (West), Near Poisur Depot, Mumbai, Mumbai City, Maharashtra`<br>S3 `Bombay Services Educational` \| `Mumbai City, Block B-267 A1/48 Jai Punit Nager Chs Ltd, MH`
- [US S3] S1 `Panther & Humbert Wintergreen` \| `762 Rons Road, Greencastle, IN`<br>S3 `Panther Humbert & [Wintergreen]` \| `762 Rons Rd, Greenastle, Indiana`
- [US S2] S1 `Carreon, Brooks & Ortiz Bright LLC` \| `2836 George Mason Road, Fairfax County, VA`<br>S2 `CARREON, BROOKS & ORTIZ BRIGHT LLC` \| `2836 GEMRGE MASON ROAD, FAIRFAX COUNTY, VA`

### A unit/PO box/PMB/floor added

- [US S3] S1 `Cuomo Atlantic Biotherapeutics LLC` \| `49 Birch Lane, Colonie, NY`<br>S3 `Cuomo Atlantic Biotherapeutics L.L.C.` \| `PO Box 1804, Albny, 49 Birch Lane, New York`
- [US S2] S1 `Biniex United Figx PLLC` \| `1215 Hebron Road, Bruceton, TN`<br>S2 `unitedfigxbiniex.com` \| `1217 HEBRON RD, PO BOX 4638, BRUCETON, TN`
- [US S3] S1 `Alderfer Bankshares Clinic` \| `9996 White Fawn Road, Elfrida, AZ`<br>S3 `Alderfer Bankshares Partners` \| `9996 White Fawn Road, PO Box 3780, Elfrida, Arizona`

### N '(ID: n)' tag appended

- [India S2] S1 `Esther Realtors Co` \| `Aims Concept, M3M Urbana Sector 67, Tower C-201, Dlf Qe, Gurgaon, Haryana`<br>S2 `ESTHER  REALTORS CO (ID: 4037)` \| `AIMS CONCEPT, M3M/4 URBANA SECTOR 67, TOWER C-201, DLF QE, Haryana`
- [US S3] S1 `Orthopedic Fresh Specialists` \| `701 2nd Avenue, Spokane, WA`<br>S3 `Orthopedic Fresh Specialists LLC (ID: 57295)` \| `701 2th Ave, Spokane, Washington`
- [India S3] S1 `Punjab Traders` \| `8, Community Centre, New Delhi, South Delhi, Delhi`<br>S3 `Punjab Traers (ID: 41225)` \| `8, Community Centre, South Delhi, New Delhi, DL`

### N @handle-style name

- [US S3] S1 `Lemke Chase LLC` \| `44 Clarendon Street, Watertown, MA`<br>S3 `@lemkechase` \| `Massachusetts, Watertown, 44-46 Clarendon St`
- [India S3] S1 `Gujarat Shakti Foundation Limited` \| `Plot No.50/A, Rangareddy, Qutubullapur, Telangana, Raghavendra Colony Opposite Godavari Homes, Suchitra, K.V.`<br>S3 `@gujaratshakti` \| `Dor No 0/A, Qutubullapur, Rangareddy, తెలంగాణ`
- [India S2] S1 `Moon Polytechnic` \| `260, U. I. T. Sector-4, Alampur, Bhiwadi, Teh- Tijara, Bhiwadi, Alwar, Rajasthan`<br>S2 `@móonpolytechnic` \| `260, U. I. T. SECTOR-4, ALAMPUR, BHIWDI, TEH- TIJARA, BHIWADI, Rajasthan`

### N alias form not handled by norm_name

- [US S3] S1 `Heart Center` \| `1447 Cleveland Avenue, Unit A, Chicago, IL`<br>S3 `Tavodova aka Heart Center` \| `Chicago, IL, 1447 Cleveland Avenue, Unit A`
- [India S3] S1 `North Trading Private Limited` \| `580, Lodhan-2 Jahangirabad, Uttar Pradesh, Bulandshahr, Uttar Pradesh`<br>S3 `Solsol aka North Trading Private Limited` \| `580, Lodhan-2 Jahangirabad, Uttar Pradesh, Bulandshahr, Uttar Pradesh`
- [US S3] S1 `EVT Elite Titan, Corp` \| `7104 Blackburn Avenue, Downers Grove, IL`<br>S3 `Nexpyrax trading as EVT Elite Titan, Corp` \| `7104 Blackburn Avenue, Downers Grove, IL`

### N case changed (mixed->lower)

- [US S3] S1 `Jacob School of Medicine` \| `26 Barden Hill Road, Middleborough, MA`<br>S3 `jacobschoolmedicine.com` \| `Massachusetts, Middleborough, 26 Barden Hill Road`
- [India S2] S1 `Glance Services Private Limited` \| `1/A-1 1St Statge Dayamarga Siddartha Nagar Mysore, Mysore, Karnataka`<br>S2 `servicesprivateglancecom` \| `1/A-1 1ST STATGE DAYAMARGA SIDDARTHA NAGAR MYSORE, Karnataka, MYSORE`
- [US S2] S1 `Little Coffee` \| `2980 Peace Maker, Round Rock, TX`<br>S2 `littlecoffee.com` \| `ROUND ROCK, 2980 PEACE MAKER, TX`

### N case changed (mixed->upper)

- [US S3] S1 `Z T & G Mitsui LLC` \| `46 Atlantic Street, Gloucester, MA`<br>S3 `Z  T + G` \| `#46 Atlantic Street, Gloucester, Massachusetts`
- [US S2] S1 `Vision Signature Center LP` \| `6153 Ensign Road, Ennis, TX`<br>S2 `VISIONSIGNATURECENTERCOM` \| `6153 ENSIGN ROAD, ENNIS, TX`
- [India S3] S1 `Sky Healthcare Private Limited` \| `Village - Rastipur, P.O. Raniganj Tehsil-Raniganj, Raniganj, Pratapgarh, Uttar Pradesh`<br>S3 `PRIVATE SKY HEALTHCARE LIMITED` \| `Village - Rastipur, Pratapgarh, UP`

### N decorative symbol prefix

- [US S3] S1 `Glyphora Islands LP` \| `8865 Baseline Road, Unit 1301, Mesa, AZ`<br>S3 `#13347 Glyphora Islands` \| `8865 Baseline Rd, Unit 1301, Mesa Four Peaks, Arizona`
- [India S2] S1 `Vimal Estate` \| `26, Ponnu Rangam Road, R.S.Puram, Coimbatore, Tamil Nadu`<br>S2 `#vimalestate` \| `26, PONNU RANGAM ROAD, R.S.PURAM, COIMBATORE, Tamil Nadu`
- [India S3] S1 `High Software Private Limited` \| `No.29, 3Rd Floor, 29Th Main, Btm Layout, 2Nd Stage, Bangalore, Karnataka`<br>S3 `@highsoftware` \| `No.29., 3Rd Floor, 29Th Main, Btm Layout, Bangalore, 2Nd Stage, KA`

### N decorative symbol suffix

- [India S2] S1 `Candid & Co Private Limited` \| `Plot No 43A, Sy No 96, Subhash Nagar, Sahyadri Colony, Marathikoppa, Shree Vaasudev Krupa, Sirsi, Uttara Kannada, Karnataka`<br>S2 `Private Candid Limited Co +` \| `SHREE VAASUDEV KRUPA, PLOT NO 43A, SY NO 96, SUBHASH NAGAR, SAHYADRI COLONY, MARATHIKOPPA, MUMBAI, UTTARA KANNADA, Karnataka`
- [India S3] S1 `Suguna & Associates` \| `402 Ayodhaya Dham, Vijay Nagar, Patna, Phulwari, Patna, Bihar`<br>S3 `Suguna Associates &` \| `402 Ayodhaya Dham, Vijay Nagar, Patna, Patna, Phulwari, BR`
- [US S3] S1 `Solano, Obrien & Ellis LLC` \| `4710 Winston Drive, Phoenix, AZ`<br>S3 `Solano, Obrien &` \| `4710 Winston Drive, Ahwatukee, Arizona`

### N domain + trailing id/number

- [US S3] S1 `Foot & Ankle Capital Group` \| `Wellston, 809 Wellston Park Road, OH`<br>S3 `footanklecapital.com #58140` \| `809 Wellston Park Rd, Milton, Ohio`
- [India S2] S1 `Supreme Power Limited` \| `Mumbai, Maharashtra, Gokhale Road Mulund, Shop No 3 Mani Mahal`<br>S2 `SPOWER.COM #55476` \| `Maharashtra, MUMBAI, N/A, SHOP NO #3 MANI MAHAL`
- [India S3] S1 `Digital International Private Limited` \| `Shop No. 5795/96/61, Ground Floor Basti Harphool Singh, Sadar Bazar, Delhi, North Delhi, Delhi`<br>S3 `digitalinternational.com (ID: 78735)` \| `Ground Floor Basti Harphool Singh, Sadar Bazar, North Delhi, Delhi, 57959322, DL`

### N domain appended ( | www.x.com)

- [US S2] S1 `Painters Local Union 322 Clinic` \| `MO, 113 Gran Vista Drive, Festus`<br>S2 `Painters  Local Union 322 Clinic | www.painters.com` \| `113 GRAN VISTA DRIVE, FESTUS OTWNSHIP, MO`
- [US S3] S1 `Star Wholesale Products Inc` \| `4158 Danville Highway, Lebanon, KY`<br>S3 `Starwho1esaleproducts.Com | www.starwholes.com` \| `4158 Danville Highway, Lbanon, Kentucky`
- [India S3] S1 `Jaipur Solar` \| `Ward No 18, N.H.-8, Delhi, Jaipur Highway, Shahpura, Jaipur, Rajasthan`<br>S3 `Jaipur [Solar] | www.jaipurso.com` \| `(empty)`

### N domain-style name

- [India S2] S1 `Krishna Consultants Private Limited` \| `Nh 64, Sangrur Barnala Road, Village Badbar Distt, Barnala, Sangrur, Punjab`<br>S2 `privateconsultants.com` \| `NH 6-4, BARNALA, SANGRUR, ਪੰਜਾਬ`
- [US S2] S1 `Dental Care Associates of Temple` \| `3920 Wagon Trail, Temple, TX`<br>S2 `careassociates.com` \| `3920 WAGN TRL, TEMPLE, TX`
- [India S3] S1 `Madan Developers Private Limited` \| `Bg-288, Sanjay Gandhi Transport Nagar, Delhi`<br>S3 `Madandevelopers.Com` \| `Bg-##288, Sanjay Gandhi Transport Nagar, North, दिल्ली`

### N double space

- [India S3] S1 `Krishna Developers Private Limited` \| `No.41/1, 2Nd Floor, Bull Temple Road, Basavanagudi, Bengaluru, Bangalore, Karnataka`<br>S3 `Krishna Developers Private  Limited` \| `No.4-1/1, Bengaluru, KA`
- [US S3] S1 `Navue Inc` \| `863 1000, La Porte, IN`<br>S3 `Navue Inc  Center` \| `863 1000, La Porte, Indiana`
- [India S2] S1 `Esther Realtors Co` \| `Aims Concept, M3M Urbana Sector 67, Tower C-201, Dlf Qe, Gurgaon, Haryana`<br>S2 `ESTHER  REALTORS CO (ID: 4037)` \| `AIMS CONCEPT, M3M/4 URBANA SECTOR 67, TOWER C-201, DLF QE, Haryana`

### N hashtag-style name

- [US S2] S1 `Bensen Royalties Inc` \| `440 Dell Lane, Highland Park, IL`<br>S2 `#bensenroyalties` \| `44 DELL LN, HIGHLAND PARK, IL`
- [US S3] S1 `Quartz` \| `613 Steeple Chase Road, Pleasant Garden, NC`<br>S3 `#Quartz` \| `613-D Steeple Chase Rd, NULL, Pleasant Garden, North Carolina`
- [India S2] S1 `Noble & Co` \| `Naya Bazar, Bazar Samiti, Infront Of Krishna Hotel, Lakhisarai, Bihar`<br>S2 `#noble` \| `DOOR NO 886 NAYA BAZAR, BAZAR SAMITI, INFRONT OF KRISHNA HOTEL, LAKHISARAI, Bihar`

### N honorific added

- [India S2] S1 `Mita Trading Limited` \| `Vishal Vatika Naklank, Ashram Road Jetpur, Jetpur, Rajkot, Gujarat`<br>S2 `Sri Mita Trading` \| `VISHAL VATIKA NAKLANK, ASHRAM ROAD JETPUR, JETPUR, ગુજરાત`
- [India S3] S1 `Gopal Traders Private Limited` \| `House No A-, Kh No 23/8 & 23/16, Ist Floor Bik-A, Swaroop Nagar, Delhi, North West Delhi, Delhi`<br>S3 `Sri Gopal Traders Private` \| `House No A-, Kh No 23/8 & 23/16, Ist Floor Bik-a, Swaroop Nagar, Delhi, North West Delhi, दिल्ली`
- [US S3] S1 `Jeniece Gibson Ridge Mercator` \| `441 Wabash Avenue, Marion, IN`<br>S3 `Jeniece Gibson Ridge Mércator` \| `Indiana, 441 Wabash Avenue, Marion`

### N invented prefix + alias keyword (formerly/dba/...)

- [India S3] S1 `Avance & Co` \| `Building No.21/591, Chanduvely Puthuparambath, Alapuzha, Cherthla, Alappuzha, Kerala`<br>S3 `Novidovadelta formerly known as Avance & Co` \| `Building No.21/591, Chanduvely Puthuparambath, Alapuzha, Cherthla, Alappuzha, Kerala`
- [US S3] S1 `Garcia Precision Sanayi Holdings` \| `Baytown, 1803 Fayle Street, TX`<br>S3 `Umbrapyra dba Garcia Precision Sanayi Holdings` \| `TX, Baytown, 1803 Fayle Street`
- [India S3] S1 `Shree Trading Private Limited` \| `12-11-1254/A Flat No 202, Warasiguda Sec Bad, Secunderabad, Hyderabad, Telangana`<br>S3 `Orbivera a/k/a Shree Trading Private Limited` \| `12-11-1254/A Flat No 202, Warasiguda Sec Bad, Secunderabad, Hyderabad, Telangana`

### N legal suffix added

- [India S2] S1 `Swastika Charitable Trust` \| `1St Floor, Shop A/1006, Station Plaza, Station Road, Bhandup, Mumbai, Mumbai City, Maharashtra`<br>S2 `SWASTIKA CHARITABLE TRUST CORP` \| `DOOR NO 1ST FLOOR, SHOP A/1006, STATION PLAZA, STATION ROAD, BHANDUP, MUMBAI, Maharashtra`
- [US S2] S1 `Pediatric Dental Medicine of Muncie` \| `2601 Hollywood Avenue, Muncie, IN`<br>S2 `Pediatric Dental Medicine of Muncie Co` \| `Hollywood Ave, IN, MUNCIE`
- [US S3] S1 `United Regional Institutions` \| `35 Gorham Road, ME, Gorham`<br>S3 `United Regional Institutions  Corp` \| `Gorham, 35 Gorham Road, Maine`

### N legal suffix bracketed

- [US S3] S1 `Vamiix Optimal Commodity Inc` \| `353 Oak Lake Drive, Sevierville, TN`<br>S3 `Vamiix Optimal Commodity (Inc)` \| `353 Oak Lake Dr, Sevierville, Tennessee`
- [India S3] S1 `Right Mill (India) Ltd` \| `5/35/169, Prashna Kukatpally, Hyderabad, Telangana`<br>S3 `Right Mill (India) [Ltd]` \| `5/35/169, Hyderabad, తెలంగాణ`
- [US S2] S1 `Gebrivue Equitable Co` \| `523 180th Avenue, Magnolia, MN`<br>S2 `Gebrivue  Equitable (Co)` \| `523-C 180ST AVENUE, MAGNOLIA, MN`

### N legal suffix dropped

- [India S3] S1 `Calibre (India) Care Private Limited` \| `76/1 Bireswar, Chatterjee Street, Bally, Bally Jagachha, Howrah, West Bengal`<br>S3 `Calibre (India)  Care Private` \| `(empty)`
- [India S2] S1 `Rochak & Co` \| `77 Khandesh Mill, Jalgaon, Nehru Chowk, Maharashtra, Shopping Complex`<br>S2 `Rochak +` \| `Maharashtra, H.NO 077 KHANDESH MILL, SHOPPING COMPLEX, NEHRU CHOWK`
- [US S3] S1 `West Valley Lifeco Inc` \| `401 Palmer Street, Modale, IA`<br>S3 `West Valley` \| `401 Palmer Street, Modale, Iowa`

### N legal suffix form changed

- [India S3] S1 `Aarya Agrotech Private Limited` \| `Tirupati (Rural), Door No. 11-186, Andhra Pradesh, Chittoor, Telephone Colony`<br>S3 `Aarya Agrotech Prívate Limited` \| `Door No. 11-186, Chittoor, Tirupati (Rural), AP`
- [India S2] S1 `Progreen Management Private Limited` \| `41 Ghose Para Road Barrackpore, 24 Pgs N, North 24 Parganas, West Bengal`<br>S2 `PROGREEN MANAGEMENT PRIVATE LTD` \| `NO 41 GHOSE PARA ROAD BARRACKPORE, 24 PGS N, West Bengal`
- [US S2] S1 `First Wellness Union LLC` \| `141 Main Street, Unit UNIT 696, Freeport, ME`<br>S2 `First Wellness Union L.L.C.` \| `141 MAIN ST, FREEPPORT, ME`

### N legal suffix misspelt

- [India S3] S1 `Shiva Systems Private Limited` \| `Survey No.21 Hissa No.1/5 Hero Industrial Estate, Vasai, Chaudhary Compound, Khairpada, Palghar, Vasai East, Thane, Maharashtra`<br>S3 `Shiva Systems Systems Prmivate Limited` \| `H.no 21 Hissa No.1/5 Hero Industrial Estate, Chaudhary Compound, Khairpada, Palghar, Vasai East, Vasai, Thane, MH`
- [India S2] S1 `Ashirwad Academy Private Limited` \| `14, Nathalal Co.Op. Housing Society Ltd., Nr. Sardar Patel Colony, Navjivan, Navrangpura, Ahmadabad City, Ahmedabad, Gujarat`<br>S2 `Ashirwad Academy Privbte Limited` \| `PLOT 87 14, NATHALAL CO.OP. HOUSING SOCIETY LTD., NR. SARDAR PATEL COLONY, NAVJIVAN, NAVRANGPURA, AHMADABAD CITY, ગુજરાત`
- [India S3] S1 `Meenesh Crafts Private Limited` \| `C/O Walmik Uttam Jadhav, Chopda Court, Kalyan, Thane, Maharashtra`<br>S3 `Meenesh Crafts Priclavte Limited` \| `Door No 56 C/o Walmik Uttam Jadhav, Thane, MH, Kalyan`

### N legal suffix moved (not at end)

- [India S3] S1 `Amir Solution Ltd` \| `Plot No. 4 To 6, Moti Bunglow Behind Serene Medows, Gangapur Road, Nashik, Maharashtra`<br>S3 `Amir Ltd Center` \| `Plot No. 4 To 6, Moti Bunglow Behind Serene Medows, Gangapur Road, Nashik, MH`
- [US S3] S1 `Physical Therapy Safe Specialists Inc` \| `1602 Tuscaloosa Street, Greensboro, NC`<br>S3 `Physical Therapy Safe Specialists Inc Authority` \| `1602. Tuscaloosa St, Greensboro, North Carolina`
- [India S2] S1 `Belagavi Shankar Pvt. Ltd.` \| `House No.1806/14A Kelkar Bag, Belagavi, Belgaum, Karnataka`<br>S2 `Belagavi Pvt. Ltd. Partners` \| `HOUSE NO.1806/14A KELKAR BAG, BELAGVAI, Karnataka`

### N misspelt suffix as first token (kept by first-token rule)

- [India S2] S1 `LL India Private Limited` \| `Shivoy Complex Cinema Road, Gorakhpur, Uttar Pradesh`<br>S2 `privatellindia.com` \| `GORAKHPUR, SHIVOY COMPLEX CINEMA ROAD, Uttar Pradesh, GORAKHPUR`
- [India S3] S1 `BHV Car Private Limited` \| `First Floor, 49, Second Line Beach Road, Madras, Tamil Nadu`<br>S3 `Privite BHV Car Limited` \| `First Floor, Madras, Second Line Beach Road, TN`
- [India S2] S1 `Deepak Solutions (India) Private Limited` \| `56, Bairavon Ka Mauhalla, Chetan, Th. Hindoli, Bundi, Rajasthan`<br>S2 `PRIAVET DEEPAK SOLUTIONS (INDIA) LIMITED` \| `राजस्थान, BUNDI, 56, BUNDI, BAIRAVON KA MAUHALLA, CHETAN, TH. HINDOLI`

### N name replaced (no token overlap)

- [India S3] S1 `Shivshambho Law Chambers Private Limited` \| `13/25 Vashundhra, Ghaziabad, Uttar Pradesh`<br>S3 `Orbivantage` \| `13/25 Vashundhra, Ghaziabad, उत्तर प्रदेश`
- [US S2] S1 `Global Rocky Strategies` \| `CA, 631 A Ohio Street, Vallejo, Fl Floor 1`<br>S2 `DELTALYRA` \| `631 A- OHIO STREET, VALLEJO, CA`
- [India S2] S1 `New Delhi Services Private Limited` \| `Wz-46B, Asalatpur, A-2 Block, New Delhi, West Delhi, Delhi`<br>S2 `Ciramiralum (ID: 27876)` \| `WZ-46B, NEW DELHI, DELHI`

### N token dropped

- [India S3] S1 `Bir Associates Private Limited` \| `104 G B Wing Sumit Samarth Arcade Tatya Top Cts 862, Aarey Road Near Station Goregaon West, Goregaon East, Mumbai, Maharashtra`<br>S3 `Bir Private Limited Center` \| `#104 G B Wing Sumit Samarth Arcade Tatya Top Cts 862, Aarey Road Near Station Goregaon West, Mumbai, Goregaon East, MH`
- [US S2] S1 `Harbor Fellowship Associates` \| `265 Love Lane, Waynesville, NC`<br>S2 `HARBOR FELLOWSHIP` \| `LOVE LN, WAYNESVILLE, NC`
- [US S3] S1 `Ruiz, Patel & Hoover LLC` \| `26286 Oak Forest Lane, Millsboro, DE`<br>S3 `Ruiz,  Patel &` \| `##26286 Oak Forest Ln, Millsboo, Delaware`

### N token duplicated

- [India S3] S1 `XPY Consumer Co` \| `Karnataka, 816-0/2, 4Th Floor, 16Th Cross, Kariyappa Road (Wkp Road), Jayanagar 7Th Block, Bangalore South, Bangalore`<br>S3 `XPY Consumer Consumer` \| `816-0/2, Bangalore South, Bangalore, KA`
- [India S2] S1 `Malpani Group` \| `Shop No.4, M.No 2610/1-36, At Ghotawade Phata, Haveli, Pune, Maharashtra`<br>S2 `Malpani Malpani Corporation` \| `4 , M.NO 2610/1-36, AT GHOTWADE PHATA, HAVELI, Maharashtra`
- [US S2] S1 `Innovative Optimal Vornado Inc` \| `258 Fountain Street, Unit A, Springfield, MA`<br>S2 `INNOVATIVE OPTIMAL OPTIMAL VORNADO INCORPORATED` \| `258 FOUNTAIN STREET, SPRINGFIELD, MA`

### N token heavily corrupted (edit >2)

- [India S2] S1 `Divine Chick Pvt Ltd` \| `28 Near High Court Colony, Plotno.5484Mouza-Phulwari, Patna Sadar, Patna, Bihar`<br>S2 `Divine Cnrk Pvt Ltd` \| `#1 NEAR HIGH COURT COLONY, PLOTNO.5484MOUZA-PHULWARI, PATNA SADAR, बिहार`
- [India S3] S1 `Athena & Co` \| `H No 916, Moze Ali, Main Road Lohagaon, Pune, Maharashtra`<br>S3 `Ataean & C0` \| `916, Moze Ali, Main Road Lohagaon, Pune, महाराष्ट्र`
- [US S2] S1 `Myers Cadenza` \| `2843 Pearl Street, Franklin Park, IL`<br>S2 `Myers Cadegahha` \| `2843 PEAL STREET, FRANKIN PARK, IL`

### N tokens merged (no space)

- [India S3] S1 `Paresh Wind Private Limited` \| `A - 203, Parshwa Jyot, Plot No 16, 17 Sector - 5A, New Panvel, Navi Mumbai, Mumbai City, Maharashtra`<br>S3 `@páreshwind` \| `A - B3/203, Navi Mumbai, Mumbai City, MH`
- [US S3] S1 `Akers Select Short LLC` \| `1029 Olive Street, Greensboro, NC`<br>S3 `@akersselect` \| `Greensboro, North Carolina, 1029-B Olive St`
- [India S2] S1 `Kolkata Pack Private Limited` \| `16 Strand Road, Diamond Heritage, 15Th Floor, Unit-1512, Kolkata, West Bengal, Howrah, Kolkata`<br>S2 `#kolkatapack` \| `#16- STRAND ROAD, DIAMOND HERITAGE, 15TH FLOOR, UNIT-1512, KOLKATA, KOLKATA, West Bengal`

### N tokens reordered

- [US S3] S1 `Painters Local Union 610` \| `91 Snider Street, Denton, NC`<br>S3 `Painters Union Local 610` \| `91 Snider St, Dentton, North Carolina`
- [India S2] S1 `Prime Bharat Services` \| `1902/03 Dwing, Ekta Medows, Bldg No.1, Khatau Mill, Maharashtra, Mumbai, Borivlai East`<br>S2 `Services Bharat Prime` \| `H.NO C-1902/03 DWING, EKTA MEDOWS, BLDG NO.1, KHATAU MILL, GREATER BOMBAY, MUMBAI, Maharashtra`
- [India S3] S1 `Ideal Charitable Trust` \| `Marigold Premises. B3 Ivy Glen, Survery No 15, Kalyani Nagar, Vadgaonsheri, Pune, Maharashtra`<br>S3 `Ideal Trust Charitable` \| `Marigold Premises. B3 Ivy Glen, Survery No 15, Kalyani Nagar, Vadgaonsheri, Pune, Urali Kanchan, MH`

### N transliterated script

- [India S2] S1 `Ram Investments Pvt Ltd` \| `No. 470, 80 Feet Road, 9Th Main, Hal 3Rd Stage, Bangalore North, Bangalore, Karnataka`<br>S2 `ರಾಮ್ ಇನ್ವೆಸ್ಟ್‌ಮೆಂಟ್ಸ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್` \| `BANGALORE, Karnataka, 0470, BANGALORE NORTH`
- [India S3] S1 `Indo Energy Private Limited` \| `Ward No. 6 Bisarat Ganj Bly, Bareilly, Uttar Pradesh, Bareilly`<br>S3 `इंडो एनर्जी प्राइवेट लिमिटेड` \| `Ward No. 6 Bisarat Ganj Bly, Bareilly, UP`
- [India S2] S1 `Hari Services Private Limited` \| `No.970, Ganesh Nilayam, Near Basalingappa Compound 27Th Ward, Chapparadahalli, Hospet, Bellary, Karnataka`<br>S2 `ಹರಿ ಸರ್ವಿಸಸ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್` \| `NO.970, HOSPET, ಕರ್ನಾಟಕ`

### N typo (edit distance 1-2)

- [India S3] S1 `Saraswati Finserv` \| `H. No. 29, Moh Block Road Mdi Mohammadi, Kheri, Uttar Pradesh`<br>S3 `5araswati  Finserv` \| `H. No. 29, Moh Block Road Mdi Mohammadi, Kheri, UP`
- [India S2] S1 `Mumbai Medical Pvt Ltd` \| `Mumbai, Gandhi, Gram Road, Nr. Hara Rama, Abhinay Bunglow, Maharashtra, Mumbai`<br>S2 `Mumbai Medial Pvt Ltd` \| `ABHINAY BUNGLOW, GANDHI, GRAM ROAD, NR. HARA RAMA, MUMBAI, Maharashtra`
- [US S2] S1 `Knudson Clean Auto Repair Co` \| `Normandy Park, WA, 17780 Marine View Drive`<br>S2 `KNUDSON CLEAN ARTUO REPAIR CO` \| `(empty)`

### N word appended

- [US S2] S1 `Luella Atkins Roman` \| `Thousand Oaks, CA, 2749 Westham Circle`<br>S2 `LUELLA  ATKINS SERVICES` \| `2749. WESTHAM CIRCLE, CITY OF THOUSAND OAKS, CA`
- [India S3] S1 `High Trading Private Limited` \| `1336 Advan Igatpuri, Maharashtra, Igatpuri, Nashik`<br>S3 `High Trading Psrifate Limited` \| `#1336 Advan Igatpuri, Nashik, Igatpuri, Nashik, MH`
- [India S2] S1 `Raso Resorts Private Limited` \| `Ward No.4, Bus Stand Rampura Via Jaitpura, Tehsil Amer, Rampura Dabri, Rajasthan`<br>S2 `Limited Raso Resorts-Private #53304` \| `WARD NO.4, BUS STAND RAMPURA VIA JAITPURA, TEHSIL AMER, RAMPURA DABRI, Rajasthan`

### N word inserted

- [US S3] S1 `Womens Health Clinic PLLC` \| `1422 Huntington Drive, Phoenix, AZ`<br>S3 `Womens Hdsblh Clinic PLLC` \| `1422 Huntington Drive, South Mountain, Arizona`
- [US S2] S1 `Urology All Care Associates LLC` \| `8640 Waukomis Drive, Kansas City, MO`<br>S2 `Urology All Ce Associates LLC` \| `8640 WAUKOMIS DR, KANSAS CITY, MO`
- [India S2] S1 `Trading Foremost Agriculture Corporation` \| `1908 Cyber One Plot No 4 & 6 Sector 30A Vashi, Navi Mumbai, Thane, Maharashtra`<br>S2 `Trading Foelhlsnot Agriculture Corporation` \| `Maharashtra, #908 CYBER ONE PLOT NO 4 & 6 SECTOR 30A VASHI, NAVI MUMBAI`

### N word prepended

- [US S2] S1 `Nova Group` \| `245 Carrie Lee Circle, Oxford, AL`<br>S2 `Na Group` \| `OXFFORD, 138 CARRIE LEE CIRCLE, AL, <NULL>`
- [US S3] S1 `Secure All Inc` \| `16613 14th Avenue, Burien, WA`<br>S3 `Center Secure Inc` \| `16613. 14th Ave, Burien, Washington`
- [India S2] S1 `Agrotech Art LLP` \| `Delhi, H No 99, Shahdara, South Anarkali, Anarkali, Krishna Nagar, Shahdara`<br>S2 `[Services] Agrotech LLP` \| `SOUTH ANARKALI, ANARKALI, KRISHNA NAGAR, SHAHDARA, Delhi, 119, SHAHDARA`

## Vocabularies

### Words appended to the name (after the S1 tokens)

1963 occurrences, 478 distinct. Top 40:

`center` 609, `services` 437, `service` 200, `partners` 144, `enterprises` 16, `plus` 16, `lnc` 13, `district` 10, `association` 7, `trust` 7, `trading` 7, `federation` 5, `council` 5, `5ervices` 5, `c0` 4, `society` 3, `commission` 3, `s` 3, `authority` 3, `fd` 2, `and` 2, `sifvxb` 2, `dds` 2, `foundation` 2, `paie` 2, `prie` 2, `xoefia` 1, `72150` 1, `ba` 1, `60150` 1, `ya` 1, `ah` 1, `board` 1, `hdeislthcea` 1, `geou` 1, `ceiye` 1, `4610827679` 1, `6084513181` 1, `12747` 1, `87386` 1

By cell: US S2: `center` 125, `services` 111, `service` 37, `partners` 32, `district` 6, `lnc` 5, `federation` 5, `association` 4; US S3: `center` 172, `services` 90, `service` 47, `partners` 45, `lnc` 8, `enterprises` 6, `district` 4, `association` 3; India S2: `center` 127, `services` 106, `service` 50, `partners` 28, `plus` 8, `paie` 2, `miics` 1, `egearbe` 1; India S3: `center` 185, `services` 130, `service` 66, `partners` 39, `enterprises` 7, `plus` 6, `trading` 4, `5ervices` 2

### Words prepended to the name

108 occurrences, 70 distinct. Top 40:

`center` 18, `services` 10, `nee` 8, `partners` 3, `service` 2, `plus` 2, `a1` 2, `na` 1, `iinesrtee` 1, `qriano` 1, `48883` 1, `lacfcbc` 1, `ariaonyx` 1, `calobelo` 1, `deltaecto` 1, `a` 1, `c` 1, `l` 1, `13347` 1, `tavoirikor` 1, `prcnefy` 1, `orbisol` 1, `nexveo` 1, `n` 1, `5q` 1, `avivera` 1, `nylaorbix` 1, `drexflux` 1, `miralyra` 1, `sys` 1, `l1c` 1, `wdigbno` 1, `lyrasyn` 1, `lx` 1, `lyraonyxorbi` 1, `priavet` 1, `porivhte` 1, `prhvael` 1, `privgalte` 1, `piaavbe` 1

By cell: US S2: `center` 5, `services` 4, `partners` 2, `na` 1, `iinesrtee` 1, `qriano` 1, `service` 1, `48883` 1; US S3: `center` 9, `nee` 6, `services` 4, `ariaonyx` 1, `calobelo` 1, `deltaecto` 1, `a` 1, `c` 1; India S2: `center` 3, `plus` 1, `priavet` 1, `porivhte` 1, `prhvael` 1, `privgalte` 1, `piaavbe` 1, `prrvte` 1; India S3: `nee` 2, `a1` 2, `miradrex` 1, `prisevae` 1, `center` 1, `dovabelomira` 1, `piceat` 1, `trtdloeso` 1

### Words inserted inside the name

185 occurrences, 132 distinct. Top 40:

`plus` 41, `center` 5, `and` 4, `a` 3, `ce` 2, `partners` 2, `inheebh` 2, `services` 2, `mgonm` 1, `mntrbeez` 1, `bk` 1, `sosae` 1, `te` 1, `vncgauadr` 1, `kertnoe` 1, `mn` 1, `rgotos` 1, `vcagand` 1, `service` 1, `mlioloa` 1, `o` 1, `goctene` 1, `pamers` 1, `dfso` 1, `uifrde` 1, `riegi` 1, `pbdbont` 1, `five` 1, `antbsme` 1, `sahze` 1, `pidimront` 1, `aobrima` 1, `cmrdoty` 1, `alvntbad` 1, `asoicieno` 1, `eg` 1, `golden` 1, `ofnrfe` 1, `cahmbbbea` 1, `mre` 1

### S1 name tokens dropped

3650 occurrences, 1506 distinct. Top 40:

`and` 172, `group` 105, `india` 64, `associates` 50, `care` 49, `clinic` 43, `center` 38, `partners` 38, `solutions` 30, `holdings` 27, `health` 24, `of` 23, `international` 23, `trading` 23, `brothers` 22, `services` 21, `consultants` 20, `ventures` 19, `industries` 19, `school` 18, `global` 18, `foods` 15, `technologies` 15, `trust` 14, `society` 14, `medicine` 13, `properties` 13, `products` 13, `traders` 13, `sons` 13, `software` 12, `church` 12, `physicians` 12, `finance` 12, `logistics` 12, `producer` 12, `academy` 11, `systems` 11, `institute` 11, `infotech` 11

### Appended word class (known S1 word = seen >= 20 times in S1 names)

1963 occurrences, 3 distinct. Top 40:

`known S1 word` 1510, `unknown/garbage` 328, `number` 125

### Appended words never/rarely seen in S1 names

328 occurrences, 304 distinct. Top 40:

`lnc` 13, `5ervices` 5, `c0` 4, `authority` 3, `sifvxb` 2, `paie` 2, `prie` 2, `xoefia` 1, `hdeislthcea` 1, `geou` 1, `ceiye` 1, `sthmotr` 1, `stceaeres` 1, `batvgos` 1, `hocmgmeae` 1, `aecsmy` 1, `meahnt` 1, `cfniei` 1, `pohiilcns` 1, `0d` 1, `agdym` 1, `sbidcedit` 1, `srfadod` 1, `cie` 1, `fctnodr` 1, `ahnbdul` 1, `bor` 1, `raomf` 1, `lslbge` 1, `owner` 1, `hnumign` 1, `pndesjt` 1, `mramtro` 1, `sunodis` 1, `servlces` 1, `pohfaes` 1, `asoisrinte` 1, `fdhefreds` 1, `scoay` 1, `rtdfwgd` 1

### Alias keyword

370 occurrences, 12 distinct. Top 40:

`dba` 72, `formerly` 65, `f/k/a` 40, `a/k/a` 32, `trading as` 28, `d/b/a` 24, `aka` 21, `t/a` 20, `doing business as` 20, `d.b.a.` 20, `fka` 14, `formerly known as` 14

By cell: US S2: ; US S3: `dba` 37, `formerly` 35, `f/k/a` 24, `trading as` 18, `a/k/a` 16, `aka` 13, `doing business as` 12, `d.b.a.` 12; India S2: ; India S3: `dba` 35, `formerly` 30, `a/k/a` 16, `f/k/a` 16, `d/b/a` 14, `t/a` 10, `trading as` 10, `d.b.a.` 8

### Alias forms the pipeline's norm_name does not handle

127 occurrences, 6 distinct. Top 40:

`trading as` 28, `d/b/a` 24, `aka` 21, `t/a` 20, `doing business as` 20, `formerly known as` 14

### Invented-prefix shape

370 occurrences, 23 distinct. Top 40:

`<1 word(s)> dba <name>` 63, `<1 word(s)> formerly <name>` 57, `<1 word(s)> f/k/a <name>` 35, `<1 word(s)> a/k/a <name>` 26, `<1 word(s)> trading as <name>` 21, `<1 word(s)> d/b/a <name>` 20, `<1 word(s)> doing business as <name>` 19, `<1 word(s)> d.b.a. <name>` 19, `<1 word(s)> aka <name>` 18, `<1 word(s)> t/a <name>` 18, `<1 word(s)> formerly known as <name>` 14, `<1 word(s)> fka <name>` 12, `<2 word(s)> dba <name>` 9, `<2 word(s)> formerly <name>` 8, `<2 word(s)> trading as <name>` 7, `<2 word(s)> a/k/a <name>` 6, `<2 word(s)> f/k/a <name>` 5, `<2 word(s)> d/b/a <name>` 4, `<2 word(s)> aka <name>` 3, `<2 word(s)> t/a <name>` 2, `<2 word(s)> fka <name>` 2, `<2 word(s)> d.b.a. <name>` 1, `<2 word(s)> doing business as <name>` 1

### Invented prefix words

418 occurrences, 358 distinct. Top 40:

`labs` 14, `one` 14, `sys` 12, `co` 8, `fayezeph` 2, `korbrix` 2, `drexonyx` 2, `veohalo` 2, `zephtavo` 2, `gildevo` 2, `umbrapyra` 2, `nexbelo` 2, `jaxarc` 2, `dovajax` 2, `nylakor` 2, `nexdrex` 2, `avievo` 2, `orbivera` 2, `arclum` 2, `fluxarc` 2, `wexmira` 1, `tavoumbracira` 1, `lumveoonyx` 1, `iriariax` 1, `vantageiririza` 1, `fluxpyra` 1, `gildavi` 1, `lyraumbra` 1, `beloorbi` 1, `yumahalocalo` 1, `veonovi` 1, `rizakelokelo` 1, `caloquo` 1, `synvio` 1, `solwex` 1, `wexkor` 1, `novibrixorbi` 1, `dovanovi` 1, `yumaorbi` 1, `vantagerizariza` 1

### Invented prefix word endings (last 4 chars)

370 occurrences, 125 distinct. Top 40:

`vera` 13, `riza` 12, `tavo` 11, `pyra` 10, `halo` 10, `belo` 10, `mbra` 9, `calo` 9, `yuma` 9, `elta` 9, `cira` 8, `orbi` 8, `flux` 8, `dova` 8, `lyra` 8, `ecto` 8, `onyx` 7, `zeph` 7, `brix` 7, `xylo` 7, `tage` 7, `aria` 7, `nyla` 6, `drex` 6, `faye` 6, `gild` 5, `aveo` 5, `xarc` 5, `novi` 4, `aarc` 4, `awex` 4, `mira` 3, `xkor` 3, `oiri` 3, `ajax` 3, `xsol` 3, `asyn` 3, `owex` 3, `airi` 3, `zeta` 3

### Domain TLDs

987 occurrences, 1 distinct. Top 40:

`com` 987

By cell: US S2: `com` 268; US S3: `com` 290; India S2: `com` 202; India S3: `com` 227

### Text after a domain-style name

9 occurrences, 3 distinct. Top 40:

`#<num>` 4, `- <num>` 3, `(id: <num>)` 2

### Honorifics added

876 occurrences, 8 distinct. Top 40:

`m/s` 151, `smt` 143, `mr` 138, `dr` 137, `sri` 128, `shri` 126, `m` 51, `ms` 2

### Decorative prefixes

402 occurrences, 7 distinct. Top 40:

`@` 72, `#` 72, `***` 70, `>>` 65, `...` 63, `--` 57, `&` 3

### Decorative suffixes

250 occurrences, 6 distinct. Top 40:

`,` 184, `&` 49, `+` 13, `!` 2, `|` 1, `-&` 1

### Legal suffixes added

1251 occurrences, 8 distinct. Top 40:

`corp` 314, `inc` 239, `co` 217, `limited` 193, `llc` 128, `lp` 113, `llp` 45, `se` 2

### Legal suffix surface changes

1616 occurrences, 79 distinct. Top 40:

`private limited -> private ltd` 521, `llc -> l.l.c.` 116, `limited -> ltd` 108, `inc -> incorporated` 78, `inc -> inc.` 65, `pvt ltd -> pvt ltd.` 62, `private limited -> limited` 61, `private limited -> private` 54, `pvt ltd -> pvt limited` 54, `llp -> l.l.p.` 42, `inc. -> inc` 33, `pvt. ltd. -> pvt. ltd` 25, `pvt. ltd. -> pvt. limited` 24, `corp -> corporation` 22, `inc -> ` 22, `co -> company` 21, `ltd -> ltd.` 20, `ltd -> limited` 20, `inc. -> incorporated` 18, `limited -> ` 17, `llc -> llc llc` 16, `co -> co.` 16, `l.l.c. -> llc` 15, `corporation -> corp` 14, `pllc -> p.l.l.c.` 14, `co -> ` 12, `pvt. ltd. -> pvt ltd` 12, `private limited -> private private limited` 12, `company -> co` 8, `corp -> ` 8, `corp -> corp.` 7, `private limited -> ltd` 7, `inc -> inc inc` 6, `private limited -> private limited limited` 6, `p.c. -> pc` 5, `private limited -> private private ltd` 5, `pvt ltd -> pvt pvt ltd` 5, `company -> ` 4, `inc. -> ` 4, `co -> co co` 4

### Misspelt legal suffix tokens

68 occurrences, 60 distinct. Top 40:

`pivate` 3, `privae` 2, `privte` 2, `pirvate` 2, `prvate` 2, `priate` 2, `praivate` 2, `pricvte` 1, `privtae` 1, `privame` 1, `piivate` 1, `prihvate` 1, `privbte` 1, `prialte` 1, `prvtae` 1, `prihate` 1, `piate` 1, `prsiavte` 1, `privaae` 1, `prvgate` 1, `pivatle` 1, `prirvate` 1, `psrivtae` 1, `pivte` 1, `pravte` 1, `privhte` 1, `priivtae` 1, `prigvafe` 1, `privbote` 1, `prmivate` 1, `prvhate` 1, `privat` 1, `priloate` 1, `priavte` 1, `privtce` 1, `privnate` 1, `privace` 1, `paivate` 1, `privoate` 1, `priatbe` 1

### Misspelt legal suffix as the first core token

18 occurrences, 18 distinct. Top 40:

`priavet` 1, `ssprivate` 1, `privatefund` 1, `ltprivate` 1, `privgalte` 1, `privatellindia` 1, `peprivate` 1, `ahprivate` 1, `privarte` 1, `scprivate` 1, `emprivate` 1, `bhprivate` 1, `jsprivate` 1, `thprivate` 1, `prive` 1, `privite` 1, `eprivate` 1, `privatebullion` 1

### Name typo edit kinds

989 occurrences, 12 distinct. Top 40:

`replace` 217, `delete` 145, `delete+replace` 132, `delete+insert` 127, `insert+replace` 115, `insert` 102, `lookalike s->5` 93, `lookalike i->l` 48, `transposition` 3, `lookalike o->0` 3, `lookalike l->i` 2, `lookalike l->1` 2

### Address truncated to N components

5236 occurrences, 11 distinct. Top 40:

`3` 2132, `4` 1646, `5` 611, `6` 441, `7` 227, `8` 91, `9` 53, `10` 18, `2` 14, `11` 2, `13` 1

### Address component count S1 -> matched

5236 occurrences, 31 distinct. Top 40:

`4 -> 3` 1368, `5 -> 4` 916, `6 -> 5` 603, `7 -> 6` 439, `6 -> 4` 326, `5 -> 3` 268, `6 -> 3` 232, `8 -> 7` 227, `7 -> 4` 208, `7 -> 3` 152, `8 -> 4` 117, `9 -> 8` 91, `8 -> 3` 59, `9 -> 4` 54, `10 -> 9` 53, `9 -> 3` 30, `10 -> 3` 20, `11 -> 10` 18, `10 -> 4` 16, `3 -> 2` 9, `11 -> 4` 9, `8 -> 5` 3, `7 -> 5` 3, `4 -> 2` 3, `11 -> 3` 3, `12 -> 11` 2, `9 -> 5` 2, `8 -> 6` 2, `6 -> 2` 1, `5 -> 2` 1, `14 -> 13` 1

### House number change kind

3140 occurrences, 3 distinct. Top 40:

`different number` 1421, `one contains the other` 1362, `1 digit edit` 357

### Street words abbreviated

4381 occurrences, 23 distinct. Top 40:

`road->rd` 916, `street->st` 913, `drive->dr` 889, `avenue->ave` 657, `lane->ln` 351, `court->ct` 198, `circle->cir` 120, `place->pl` 103, `boulevard->blvd` 92, `trail->trl` 50, `parkway->pkwy` 25, `terrace->ter` 21, `highway->hwy` 19, `cove->cv` 8, `mount->mt` 6, `point->pt` 3, `square->sq` 2, `crossing->xing` 2, `ridge->rdg` 2, `route->rte` 1, `alley->aly` 1, `expressway->expy` 1, `nagar->nagr` 1

### Street words expanded

25 occurrences, 6 distinct. Top 40:

`fl->floor` 12, `sw->southwest` 5, `ne->northeast` 4, `number->no` 2, `mt->mount` 1, `nw->northwest` 1

## Unresolved Indic tokens (dictionary review)

India matched pairs with an Indic-script name (block_eval sample excluded): 538,851. Indic tokens: 1,978,663. Legal-suffix / honorific tokens (stripped from the core, so their spelling does not matter): 874,606. Remaining tokens not turned into a word of the paired S1 name: 17,734 (0.9%), 10 distinct transliterations. Full list: `work/unresolved_translit_review.tsv` (column `decision` left blank for review).

Top 40 by unresolved occurrences:

| translit | script | occ | unresolved | current map | best S1 word | support | phon2 match | edit |
|---|---|---:|---:|---|---|---:|---|---:|
| lakshmi | लक्ष्मी | 11630 | 5867 |  | laxmi | 1.00 | True | 3 |
| jay | जय | 9144 | 4389 |  | jai | 1.00 | True | 1 |
| al | अल | 7806 | 1953 |  | all | 1.00 | True | 1 |
| on | ಓಂ | 1910 | 1910 |  | om | 0.51 | False | 1 |
| shiv | शिव | 5906 | 1057 |  | shiva | 1.00 | True | 1 |
| shib | শিব | 910 | 910 |  | shiva | 0.50 | True | 2 |
| jey | ஜெய் | 859 | 859 |  | jai | 0.52 | True | 2 |
| jai | జై | 1639 | 589 |  | jay | 1.00 | True | 1 |
| lakasami | ਲਕਸ਼ਮੀ | 153 | 153 |  | lakshmi | 0.54 | True | 2 |
|  | ੴ | 47 | 47 |  | om | 1.00 | False | 2 |

## Distractor-only vocabulary (train)

Name-core tokens that occur in >= 100 unmatched S2/S3 records but in no matched record. Columns: unmatched S2/S3 records (train), S1 records (train), S2/S3 records (test).

### US

5 tokens; unmatched records containing one: 75,322 of 1,608,351 (4.7%); matched records containing one: 0 of 4,578,522 (by construction).

| token | unmatched (train) | S1 (train) | S2/S3 (test) |
|---|---:|---:|---:|
| midtown | 18881 | 0 | 19358 |
| northside | 18818 | 0 | 19383 |
| greater | 18768 | 0 | 19226 |
| eastgate | 18748 | 0 | 19463 |
| drayary | 107 | 0 | 36 |

### India

71 tokens; unmatched records containing one: 47,703 of 1,073,503 (4.4%); matched records containing one: 0 of 3,059,843 (by construction).

| token | unmatched (train) | S1 (train) | S2/S3 (test) |
|---|---:|---:|---:|
| pharnichar | 3032 | 0 | 5593 |
| bekari | 2907 | 0 | 5715 |
| janaral | 2860 | 0 | 5366 |
| svits | 2748 | 0 | 5016 |
| medikals | 2707 | 0 | 5140 |
| teksatails | 2259 | 0 | 4007 |
| pharmesi | 2219 | 0 | 4032 |
| ejensij | 2214 | 0 | 4206 |
| restorent | 2204 | 0 | 4065 |
| ilektroniks | 2170 | 0 | 4058 |
| provijan | 2163 | 0 | 4143 |
| otomobails | 2115 | 0 | 4058 |
| garaments | 2111 | 0 | 3997 |
| hardaveyar | 1834 | 0 | 3587 |
| pharmasi | 950 | 0 | 1846 |
| atomobails | 658 | 0 | 1117 |
| jyuvelars | 528 | 0 | 1044 |
| hardver | 509 | 0 | 961 |
| ejensis | 496 | 0 | 1026 |
| elektraniks | 481 | 0 | 984 |
| provishan | 423 | 0 | 764 |
| elaktraniks | 275 | 0 | 533 |
| garmentas | 271 | 0 | 484 |
| purovishan | 264 | 0 | 446 |
| hartuver | 260 | 0 | 412 |
| mottars | 258 | 0 | 448 |
| restarent | 257 | 0 | 534 |
| jenaral | 255 | 0 | 427 |
| attomopails | 253 | 0 | 463 |
| maruntakam | 252 | 0 | 431 |
| javuli | 252 | 0 | 466 |
| restorant | 249 | 0 | 401 |
| parnichchar | 244 | 0 | 452 |
| jenarel | 244 | 0 | 473 |
| metikkals | 244 | 0 | 449 |
| inippakam | 238 | 0 | 415 |
| teksatailas | 236 | 0 | 432 |
| provijhan | 235 | 0 | 423 |
| karments | 235 | 0 | 488 |
| unavakam | 233 | 0 | 460 |

