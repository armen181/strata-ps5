#!/usr/bin/env python3
"""make_corpus.py OUTDIR: fixed teacher-forcing texts (chat requests, max_tokens 1) for the quality proof - code, prose, a
multilingual / math / data mix and one long context; the same bytes on every run."""
import json, sys, os, random, sysconfig
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
py = sysconfig.get_paths()["stdlib"]   # the Python standard library's sources (/usr/lib/python3.14 here)
def src(name, n): return open(f"{py}/{name}", encoding="utf-8").read()[:n]
gpl = open("/usr/share/common-licenses/GPL-3", encoding="utf-8").read()
mixed = """Հայաստանը լեռնային երկիր է Հարավային Կովկասում։ Երևանը նրա մայրաքաղաքն է, որը հիմնադրվել է մ.թ.ա. 782 թվականին որպես Էրեբունի ամրոց։ Արարատ լեռը, թեև գտնվում է Թուրքիայի տարածքում, հայ ժողովրդի ազգային խորհրդանիշն է։ Հայերենն ունի իր յուրահատուկ այբուբենը, որը ստեղծել է Մեսրոպ Մաշտոցը 405 թվականին։
Москва — столица России и крупнейший по численности населения город страны. Город расположен на реке Москве в центре Восточно-Европейской равнины. Первое упоминание о Москве в летописях относится к 1147 году. Сегодня это важный политический, экономический и культурный центр.
Die Quantenmechanik beschreibt das Verhalten von Materie und Energie auf atomarer und subatomarer Ebene. Anders als die klassische Physik sagt sie nur Wahrscheinlichkeiten voraus. Werner Heisenberg formulierte 1927 die Unschärferelation, nach der Ort und Impuls eines Teilchens nicht gleichzeitig beliebig genau bestimmt werden können.
长城是中国古代的军事防御工程，修筑历史可上溯到西周时期。明长城东起鸭绿江，西至嘉峪关，全长约八千八百五十公里。长城是世界文化遗产，也是中华民族的象征之一。
"""
rng = random.Random(1234)
math_lines = []
for i in range(120):
    a, b, c = rng.randint(2, 999), rng.randint(2, 999), rng.randint(2, 50)
    math_lines.append(f"Problem {i + 1}: compute ({a} * {b}) mod {c} + {a} - {b}. Solution: {a} * {b} = {a * b}; {a * b} mod {c} = {(a * b) % c}; "
                      f"{(a * b) % c} + {a} - {b} = {(a * b) % c + a - b}.")
data = json.dumps([{"id": i, "name": f"sensor-{i:03d}", "value": round(rng.uniform(-50, 50), 3), "ok": rng.random() > 0.2,
                    "tags": rng.sample(["north", "south", "lab", "field", "spare", "calibrated"], 2)} for i in range(150)], indent=1)
texts = {
    "1-code": src("argparse.py", 30000),
    "2-prose": gpl[:32000],
    "3-mixed": mixed * 3 + "\n\n" + "\n".join(math_lines) + "\n\n" + data,
    "4-long": src("typing.py", 45000) + "\n\n" + gpl + "\n\n" + src("functools.py", 30000) + "\n\n" + mixed,
}
for k, t in texts.items():
    req = {"model": "x", "messages": [{"role": "user", "content": "Read this:\n\n" + t}], "max_tokens": 1, "temperature": 0,
           "reasoning_effort": "none"}
    json.dump(req, open(f"{out}/{k}.json", "w"))
    print(k, len(t), "chars")
