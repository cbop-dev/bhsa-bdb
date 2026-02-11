import csv
import re
import os
import json
from tf.app import use

# Initialize TF
A = use('bhsa', hoist=globals())

def generate_final_optimized_features():
    limit = F.otype.maxSlot
    if limit is None: limit = list(F.otype.s('word'))[-1]

    base_dir = os.path.expanduser("~/tmp/tf-bhs-strong/")
    csv_path = os.path.join(base_dir, "BHS-with-Strong-no-extended.csv")
    json_path = os.path.join(base_dir, "DictBDB.json")
    out_dir = os.path.join(base_dir, "tf/1.3.1") 
    os.makedirs(out_dir, exist_ok=True)

    # 1. Normalize and Index BDB JSON
    bdb_lookup = {}
    with open(json_path, 'r', encoding='utf-8') as jf:
        for item in json.load(jf):
            s_key = item.get('top')
            definition = item.get('def')
            if s_key and definition:
                # Normalize Key: "H05668" -> "5668"
                norm_key = re.sub(r'^[HG]0*', '', s_key)
                bdb_lookup[norm_key] = definition.replace('\n', ' ').replace('\t', ' ')

    # 2. Apply Manual Redirects (TSV Number -> JSON Root Number)
    redirects = {
        "5668": "5666",  # Preposition under Verb root
        "8646": "8648",  # Variant under parent
        "6820": "6819",  # Noun under Verb root
        "121":  "120",   # Adam variant
    }
    for missing, parent in redirects.items():
        if parent in bdb_lookup:
            bdb_lookup[missing] = bdb_lookup[parent]

    f_strongs = {}
    f_bdb = {}
    word_to_lex = {w: L.u(w, 'lex')[0] for w in F.otype.s('word')}

    # Book Mapping
    prot_order = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth", "1_Samuel", "2_Samuel", "1_Kings", "2_Kings", "1_Chronicles", "2_Chronicles", "Ezra", "Nehemiah", "Esther", "Job", "Psalms", "Proverbs", "Ecclesiastes", "Song_of_songs", "Isaiah", "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel", "Amos", "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah", "Malachi"]
    tsv_to_bhs_name = {i + 1: name for i, name in enumerate(prot_order)}
    verse_word_counters = {}

    # 3. Process TSV and Map Features
    with open(csv_path, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            addr_match = re.findall(r'\d+', row.get('〔KJVverseID｜book｜chapter｜verse〕', ''))
            if not addr_match: continue
            
            b_name = tsv_to_bhs_name.get(int(addr_match[1]))
            if not b_name: continue
            
            verse_key = (b_name, int(addr_match[2]), int(addr_match[3]))
            word_idx = verse_word_counters.get(verse_key, 0)
            
            try:
                verse_node = T.nodeFromSection(verse_key)
                target_word = L.d(verse_node, 'word')[word_idx]
                
                if target_word <= limit:
                    raw_s_num = row['extendedStrongNumber']
                    f_strongs[target_word] = raw_s_num
                    
                    # Normalize for BDB lookup (Handle compounds + prefix)
                    primary_s_num = raw_s_num.split('＋')[0]
                    norm_s_num = re.sub(r'^[HG]0*', '', primary_s_num)
                    
                    lex_node = word_to_lex[target_word]
                    if norm_s_num in bdb_lookup and lex_node not in f_bdb:
                        f_bdb[lex_node] = bdb_lookup[norm_s_num]
                    
                    verse_word_counters[verse_key] = word_idx + 1
            except (IndexError, KeyError, TypeError): continue

    # 4. Write TF Files
    for filename, (data, desc) in {"strongs.tf": (f_strongs, "Strongs"), "bdb_entry.tf": (f_bdb, "BDB")}.items():
        with open(os.path.join(out_dir, filename), "w", encoding="utf-8") as f:
            f.write(f"@node\n@valueType=str\n@description={desc}\n\n")
            for node in sorted(data.keys()):
                f.write(f"{node}\t{data[node]}\n")
    
    print(f"Build 1.3.1 complete! Locations: {out_dir}")

if __name__ == "__main__":
    generate_final_optimized_features()
