import json, re

def fix_style(query):
    # Fix double container matchers
    query = re.sub(
        r'container!="",\s*container!="POD"',
        'container!~"^$|POD"',
        query
    )
    query = re.sub(
        r'container!="POD",\s*container!=""',
        'container!~"^$|POD"',
        query
    )
    return query

with open("train_dataset.jsonl") as fin, open("train_dataset_fixed.jsonl","w") as fout:
    for line in fin:
        entry = json.loads(line)
        entry["output"] = fix_style(entry.get("output",""))
        fout.write(json.dumps(entry) + "\n")