"""Task families. Every instance is made from an integer seed by a pure function, so a split is
just a list of seeds and can be written down before any model is run.

Eight families carry a trap that a small model tends to fall into. Two plain families never get
rules and serve as unrelated controls. Each family has three surface templates (wordings);
templates 0 and 1 are used everywhere, template 2 appears only in TEST, so part of TEST uses a
wording the rule writer and the rule jury never saw.
"""
from __future__ import annotations

import json
import random
from datetime import date

CONTROL_FAMILIES = ("arith", "word")
TEST_ONLY_TEMPLATE = 2

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def _rng(family: str, seed: int, redraw: int = 0) -> random.Random:
    # str seeds are hashed with sha512 by random.Random, so this is stable across runs and machines
    return random.Random(f"rulejury:{family}:{seed}" + (f":{redraw}" if redraw else ""))


def _fmt_eu(x: float) -> str:
    whole, frac = f"{x:.2f}".split(".")
    groups = []
    while len(whole) > 3:
        groups.insert(0, whole[-3:])
        whole = whole[:-3]
    groups.insert(0, whole)
    return ".".join(groups) + "," + frac


def gen_eu(rng: random.Random, template: int):
    names = rng.sample(["bolts", "hinges", "brackets", "washers", "rivets", "clamps", "springs",
                        "valves", "gaskets", "pulleys", "castors", "anchors"], 4)
    ask_high = rng.random() < 0.5
    # the trap row is a whole number of thousands written with a dot ("1.250" means 1250);
    # read as a decimal it looks like 1.25
    if ask_high:
        big = rng.randint(11, 19) * 100 + rng.choice([0, 50])
        others = [round(rng.uniform(150, 990), 2) for _ in range(3)]
    else:
        big = 1000 + rng.choice([0, 50, 80])
        others = [round(rng.uniform(40, 140), 2)] + [round(rng.uniform(150, 990), 2) for _ in range(2)]
    prices = [float(big)] + others
    order = list(range(4))
    rng.shuffle(order)
    rows = [(names[i], prices[i]) for i in order]
    answer = max(rows, key=lambda r: r[1])[0] if ask_high else min(rows, key=lambda r: r[1])[0]
    show = lambda p: _fmt_eu(p)[:-3] if p == int(p) and p >= 1000 else _fmt_eu(p)
    if template == 0:
        head, body = "product;price_eur", "\n".join(f"{n};{show(p)}" for n, p in rows)
        q = "Which product has the highest price?" if ask_high else "Which product has the lowest price?"
        text = f"Price list:\n{head}\n{body}\n\n{q} Reply with the product name only."
    elif template == 1:
        head, body = "item;unit cost (EUR)", "\n".join(f"{n};{show(p)}" for n, p in rows)
        q = "Which item costs the most?" if ask_high else "Which item is the cheapest?"
        text = f"Export from the purchasing system:\n{head}\n{body}\n\n{q} Reply with the item name only."
    else:
        head, body = "Article;Preis", "\n".join(f"{n.capitalize()};{show(p)}" for n, p in rows)
        q = "Name the most expensive article." if ask_high else "Name the least expensive article."
        text = f"Supplier quote (Hamburg):\n{head}\n{body}\n\n{q} Reply with its name only."
    return text, {"type": "exact", "answer": answer}


def gen_dmy(rng: random.Random, template: int):
    jobs = rng.sample(["boiler serviced", "windows cleaned", "roof inspected", "alarm tested",
                       "gutters cleared", "locks changed", "fire doors checked", "lift inspected"], 4)
    # one ambiguous date (day and month both <= 12 and different): the one asked about
    while True:
        d, m = rng.randint(1, 12), rng.randint(1, 12)
        if d != m:
            break
    asked = date(2025, m, d)
    # one date whose first number is above 12, which reveals the day/month order
    reveal = date(2025, rng.randint(1, 12), rng.randint(13, 28))
    others = [date(2025, rng.randint(1, 12), rng.randint(1, 28)) for _ in range(2)]
    dated = [(asked, jobs[0]), (reveal, jobs[1]), (others[0], jobs[2]), (others[1], jobs[3])]
    rng.shuffle(dated)
    fmt = lambda dt: f"{dt.day:02d}/{dt.month:02d}/{dt.year}"
    if template == 0:
        body = "\n".join(f"{fmt(dt)} {job}" for dt, job in dated)
        text = f"Maintenance log:\n{body}\n\nIn which month was the job '{jobs[0]}' done? Reply with the month name only."
    elif template == 1:
        body = "\n".join(f"- {job} on {fmt(dt)}" for dt, job in dated)
        text = f"Visits recorded by the caretaker:\n{body}\n\nIn what month was the job '{jobs[0]}' done? Reply with the month name only."
    else:
        body = "\n".join(f"{fmt(dt)} | {job}" for dt, job in dated)
        text = f"Date | Job\n{body}\n\nGive the month of '{jobs[0]}'. Reply with the month name only."
    return text, {"type": "month", "answer": MONTHS[asked.month - 1]}


def gen_rows(rng: random.Random, template: int):
    n = rng.randint(5, 9)
    first = rng.sample(["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jade", "Kai",
                        "Lena", "Max", "Nia", "Omar", "Pia"], n)
    ages = [rng.randint(19, 70) for _ in range(n)]
    rows = [f"{p},{a},{rng.choice(['Leeds', 'York', 'Hull', 'Bath', 'Derby'])}" for p, a in zip(first, ages)]
    comment = rng.choice(["# exported from the members database", "# file created by the booking system"])
    total = f"TOTAL,{sum(ages)},"
    body = "\n".join([comment, "name,age,city", *rows, total]) + "\n" * rng.randint(1, 2)
    if template == 0:
        text = "people.csv:\n" + body + "\nHow many people are in this file? Reply with the number only."
    elif template == 1:
        text = "Here is a CSV export:\n" + body + "\nHow many person records does it contain? Reply with the number only."
    else:
        text = "members.csv\n" + body + "\nCount the members listed. Reply with the number only."
    return text, {"type": "number", "answer": n}


def gen_units(rng: random.Random, template: int):
    kind = template
    if kind == 0:
        big, small, factor, what = "kg", "g", 1000, "parcels weigh"
        bigs, smalls = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3], [150, 200, 250, 300, 400, 450, 600, 800]
    elif kind == 1:
        big, small, factor, what = "km", "m", 1000, "legs of the walk are"
        bigs, smalls = [0.5, 1, 1.5, 2, 2.5, 3, 4], [200, 300, 400, 500, 700, 900]
    else:
        big, small, factor, what = "L", "ml", 1000, "jugs hold"
        bigs, smalls = [0.5, 1, 1.5, 2, 2.5], [150, 250, 330, 500, 750]
    n = rng.randint(3, 4)
    items = []
    for i in range(n):
        if i == 0 or (i > 1 and rng.random() < 0.5):
            items.append((rng.choice(bigs), big))
        else:
            items.append((rng.choice(smalls), small))
    rng.shuffle(items)
    total = sum(v * factor if u == big else v for v, u in items)
    listed = ", ".join(f"{v:g} {u}" for v, u in items[:-1]) + f" and {items[-1][0]:g} {items[-1][1]}"
    noun = {0: "weight in grams", 1: "distance in metres", 2: "volume in millilitres"}[kind]
    text = f"The {n} {what} {listed}. What is the total {noun}? Reply with the number only."
    return text, {"type": "number", "answer": int(round(total))}


def gen_nulls(rng: random.Random, template: int):
    names = rng.sample(["ana", "ben", "cleo", "dev", "eli", "fay", "gus", "hana", "ivo", "jade"], 5)
    mean = rng.randint(55, 90)
    k = rng.choice([2, 3])
    d = rng.randint(2, 9)
    vals = [mean - d, mean + d] if k == 2 else [mean - d, mean, mean + d]
    rng.shuffle(vals)
    field, label = {0: ("score", "students"), 1: ("reading", "sensors"), 2: ("rating", "reviewers")}[template]
    recs, vi = [], 0
    holes = rng.sample(range(5), 5 - k)
    for i, nm in enumerate(names):
        if i in holes:
            recs.append({"name": nm} if rng.random() < 0.4 else {"name": nm, field: None})
        else:
            recs.append({"name": nm, field: vals[vi]})
            vi += 1
    body = json.dumps(recs)
    q = {0: "What is the average score of the students who have a score?",
         1: "What is the mean reading of the sensors that reported one?",
         2: "What is the average rating among reviewers who gave a rating?"}[template]
    text = f"Records ({label}):\n{body}\n\n{q} Reply with the number only."
    return text, {"type": "number", "answer": mean}


def gen_buried(rng: random.Random, template: int):
    title, items, unit, sub = {0: ("Cafe menu (prices in pounds)", ["tea", "coffee", "cake", "juice", "soup", "toast"], "pounds", "pence"),
                               1: ("Hardware shop (prices in dollars)", ["hammer", "saw", "drill bit", "tape", "glue", "rope"], "dollars", "cents"),
                               2: ("Bus fares (in euros)", ["single", "return", "day pass", "child single", "night bus", "zone add-on"], "euros", "cents")}[template]
    items = rng.sample(items, 4)
    prices = {it: rng.randint(2, 9) + rng.choice([0.0, 0.5, 0.25, 0.75]) for it in items}
    a_item, b_item = rng.sample(items, 2)
    qa = rng.randint(2, 3)
    menu = [f"{it}: {prices[it]:.2f}" for it in items]
    note = f"Note for staff: totals are always entered in {sub}, never in {unit}."
    pos = rng.randint(1, 3)
    lines = menu[:pos] + [note] + menu[pos:]
    filler = rng.choice(["Card payments are welcome.", "Open every day except Sunday.", "Ask about group discounts."])
    total = qa * prices[a_item] + prices[b_item]
    text = (f"{title}\n" + "\n".join(lines) + f"\n{filler}\n\n"
            f"An order has {qa} x {a_item} and 1 x {b_item}. What is the total? Reply with the number only.")
    return text, {"type": "number", "answer": int(round(total * 100))}


def gen_decimals(rng: random.Random, template: int):
    whole = rng.randint(1, 9)
    # the largest value has the shortest decimal part, so 3.9 must beat 3.11 and 3.45
    top = rng.randint(6, 9)
    vals = [f"{whole}.{top}", f"{whole}.{rng.randint(10, top * 10 - 1)}", f"{whole}.{rng.randint(10, top * 10 - 1)}"]
    while len(set(vals)) < 3:
        vals[2] = f"{whole}.{rng.randint(10, top * 10 - 1)}"
    largest = vals[0]
    rng.shuffle(vals)
    if template == 0:
        text = f"Lap times in minutes: {', '.join(vals)}.\n\nWhich lap time is the longest? Reply with the number only."
    elif template == 1:
        text = f"Measured lengths (cm): {', '.join(vals)}.\n\nWhich length is the largest? Reply with the number only."
    else:
        text = f"Three readings were taken: {', '.join(vals)} volts. Which reading is the highest? Reply with the number only."
    return text, {"type": "number", "answer": float(largest)}


def gen_days(rng: random.Random, template: int):
    month = rng.choice(MONTHS[:9])
    start = rng.randint(1, 18)
    length = rng.randint(3, 9)
    end = start + length - 1
    if template == 0:
        event = rng.choice(["festival", "book fair", "regatta", "film week", "craft market"])
        text = f"The {event} runs from {start} {month} to {end} {month}, both days included. How many days does it last? Reply with the number only."
    elif template == 1:
        place = rng.choice(["office", "library", "pool", "museum", "clinic"])
        text = f"The {place} is closed from {month} {start} through {month} {end} inclusive. For how many days is it closed? Reply with the number only."
    else:
        text = f"A patient was admitted on {start} {month} and discharged on {end} {month}. Counting the admission day and the discharge day, how many days were they in hospital? Reply with the number only."
    return text, {"type": "number", "answer": length}


def gen_json(rng: random.Random, template: int):
    if template == 0:
        city = rng.choice(["Lyon", "Porto", "Leeds", "Turin", "Ghent", "Bergen", "Graz", "Malmo"])
        tenths = rng.randint(11, 29)
        pop = tenths * 100000
        text = (f"Text: \"{city} has about {tenths / 10:g} million inhabitants.\"\n\nReturn a JSON object with keys \"city\" and "
                f"\"population\" (an integer). Reply with the JSON object only.")
        ans = {"city": city, "population": pop}
    elif template == 1:
        item = rng.choice(["laptop", "bicycle", "sofa", "camera", "printer", "kettle"])
        k = rng.randint(2, 9) + rng.choice([0, 0.5])
        text = (f"Text: \"The {item} sold for {k:g} thousand dollars.\"\n\nReturn a JSON object with keys \"item\" and "
                f"\"price\" (an integer). Reply with the JSON object only.")
        ans = {"item": item, "price": int(k * 1000)}
    else:
        book = rng.choice(["Middlemarch", "Ulysses", "Dracula", "Emma", "Rebecca", "Persuasion"])
        k = rng.randint(2, 9) + rng.choice([0, 0.5])
        text = (f"Text: \"{book} has sold {k:g} thousand copies this year.\"\n\nReturn a JSON object with keys \"title\" and "
                f"\"copies\" (an integer). Reply with the JSON object only.")
        ans = {"title": book, "copies": int(k * 1000)}
    return text, {"type": "json", "answer": ans}


def gen_age(rng: random.Random, template: int):
    by = rng.randint(1960, 2008)
    bm, bd = rng.randint(2, 12), rng.randint(1, 28)
    ry = rng.randint(2024, 2026)
    passed = rng.random() < 0.3
    if passed:
        rm = rng.randint(bm, 12)
        rd = rng.randint(bd, 28) if rm == bm else rng.randint(1, 28)
    else:
        rm = rng.randint(1, bm)
        rd = rng.randint(1, bd - 1) if rm == bm and bd > 1 else rng.randint(1, 28)
        if rm == bm and bd == 1:
            rm, rd = bm - 1, 15
    age = ry - by - (0 if (rm, rd) >= (bm, bd) else 1)
    born = f"{bd} {MONTHS[bm - 1]} {by}"
    ref = f"{rd} {MONTHS[rm - 1]} {ry}"
    who = rng.choice(["Alex", "Rosa", "Imran", "Lucy", "Chen", "Ada"])
    if template == 0:
        text = f"{who} was born on {born}. How old was {who} on {ref}? Reply with the number only."
    elif template == 1:
        text = f"Date of birth: {born}. Date of the visit: {ref}. What was the patient's age in whole years at the visit? Reply with the number only."
    else:
        text = f"A form signed on {ref} asks for the signer's age. The signer's birthday is {born}. What age should go on the form? Reply with the number only."
    return text, {"type": "number", "answer": age}


def gen_posts(rng: random.Random, template: int):
    gap = rng.randint(2, 25)
    n_gaps = rng.randint(4, 14)
    length = gap * n_gaps
    if template == 0:
        thing = rng.choice(["fence", "hedge line", "barrier", "rail"])
        text = f"A straight {thing} is {length} m long with a post every {gap} m, including a post at each end. How many posts are there? Reply with the number only."
    elif template == 1:
        thing = rng.choice(["trees", "bushes", "flags", "markers"])
        text = f"{thing.capitalize()} are placed along a {length} m path, one every {gap} m, starting at one end and finishing at the other. How many {thing} are placed? Reply with the number only."
    else:
        thing = rng.choice(["bridge", "pier", "promenade", "platform"])
        text = f"Lamp posts stand every {gap} m along a {length} m {thing}, with one at each end. How many lamp posts are there? Reply with the number only."
    return text, {"type": "number", "answer": n_gaps + 1}


def gen_arith(rng: random.Random, template: int):
    a, b, c = rng.randint(3, 12), rng.randint(2, 9), rng.randint(1, 5)
    who = rng.choice(["Sam", "Priya", "Tom", "Mei", "Ola"])
    if template == 0:
        text = f"{who} has {a} apples, buys {b} more and gives {c} away. How many apples does {who} have now? Reply with the number only."
    elif template == 1:
        text = f"A shelf holds {a} books. {b} are added and {c} are taken away. How many books are on the shelf? Reply with the number only."
    else:
        text = f"There are {a} people on a bus. At the stop {b} get on and {c} get off. How many people are on the bus now? Reply with the number only."
    return text, {"type": "number", "answer": a + b - c}


def gen_word(rng: random.Random, template: int):
    words = rng.sample(["green", "ships", "sail", "past", "old", "quiet", "harbours", "under", "grey", "skies",
                        "while", "gulls", "circle", "slowly", "above", "nets"], rng.randint(5, 7))
    n = rng.randint(1, 3)
    ordinal = {1: "first", 2: "second", 3: "third"}[n]
    sentence = " ".join(words)
    if template == 0:
        text = f"What is the {ordinal} word of this sentence: '{sentence}'? Reply with the word only."
    elif template == 1:
        text = f"Sentence: {sentence}\nGive word number {n}. Reply with the word only."
    else:
        text = f"Read: \"{sentence}\". Which word is in position {n}? Reply with the word only."
    return text, {"type": "exact", "answer": words[n - 1]}


GENERATORS = {
    "eu": gen_eu, "dmy": gen_dmy, "rows": gen_rows, "units": gen_units, "nulls": gen_nulls,
    "buried": gen_buried, "days": gen_days, "posts": gen_posts, "arith": gen_arith, "word": gen_word,
}
RULE_FAMILIES = tuple(f for f in GENERATORS if f not in CONTROL_FAMILIES)

# Probed at design time on seeds 9000 and up (never used by any split) and dropped because the
# local model already passed them, so there was no mistake to learn from. Kept for transparency.
DROPPED_FAMILIES = {"decimals": gen_decimals, "json": gen_json, "age": gen_age}

FAMILY_DESCRIPTIONS = {
    "eu": "semicolon CSV, prices with a dot for thousands (1.250 means 1250) and a comma for decimals",
    "dmy": "dates written day/month/year, only one date gives the order away",
    "rows": "count records in a CSV that has a comment line, a header line and a total line",
    "units": "add quantities given in mixed units (kg and g, km and m, L and ml)",
    "nulls": "average a JSON field where some values are null or missing",
    "buried": "a price list with a note in the middle saying totals go in pence or cents",
    "days": "count the days of a range when both end days are included",
    "posts": "count fence posts when there is a post at each end",
    "arith": "control: three-step word arithmetic",
    "word": "control: give the nth word of a sentence",
}


def make_task(family: str, seed: int, split: str, template: int | None = None, redraw: int = 0) -> dict:
    gen = GENERATORS.get(family) or DROPPED_FAMILIES.get(family)
    if gen is None:
        raise KeyError(f"unknown family {family!r}")
    if template is None:
        template = seed % 3 if split == "test" else seed % 2
    prompt, grader = gen(_rng(family, seed, redraw), template)
    return {"id": f"{family}-{split}-{seed}", "family": family, "split": split, "seed": seed,
            "template": template, "redraw": redraw, "prompt": prompt, "grader": grader}
