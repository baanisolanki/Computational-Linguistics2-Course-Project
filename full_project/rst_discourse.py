# rule-based RST discourse segmentation and nucleus/satellite weighting module (model M4)
from preprocess import flatten
from connectives import CONNECTIVES

# additional multi-word and literary markers extending base CONNECTIVES
EXTRA_RST_CONNECTIVES = {
    "Concession": ["in spite of", "regardless of", "even if", "while", "albeit", "admittedly", "granted"],
    "Contrast": ["in contrast", "on the contrary", "yet", "nevertheless", "nonetheless", "conversely", "instead", "rather", "still", "alternatively"],
    "Result": ["as a result", "for this reason", "as a consequence", "so that", "accordingly"],
    "Cause": ["owing to", "because of"],
    "Condition": ["providing that", "as long as", "so long as", "on condition that", "in case", "assuming that", "suppose"]
}

# build unified connective dictionary with multi-word phrases ordered before single words
RST_CONNECTIVES = {}
for _rel in ["Concession", "Contrast", "Result", "Cause", "Condition"]:
    _merged = list(dict.fromkeys(EXTRA_RST_CONNECTIVES[_rel] + CONNECTIVES.get(_rel, [])))
    _merged.sort(key=lambda phrase: -len(phrase.split()))
    RST_CONNECTIVES[_rel] = _merged

# discourse weights for nucleus (core claim) vs satellite (conceded/background clause)
NUCLEUS_WEIGHT = 1.5
SATELLITE_WEIGHT = 0.5
CONTRAST_PRE_SATELLITE_WEIGHT = 0.6
CAUSE_SATELLITE_WEIGHT = 0.75

# disambiguate polysemous discourse markers ("while", "since", "as", "so") using POS tags
def is_valid_discourse_connective(tokens, idx, marker_word, relation):
    # "while" + VBG gerund (e.g. "while watching") is temporal, whereas finite verb clause is concession
    if marker_word == "while" and relation == "Concession":
        if idx + 1 < len(tokens) and tokens[idx + 1].pos == "VBG":
            return False
        for look_tok in tokens[idx + 1:idx + 7]:
            if look_tok.text in {",", ";", ".", "!"}:
                break
            if look_tok.pos in {"VBD", "VBP", "VBZ", "MD"}:
                return True
        return False

    # "since" or "as" is causal only when followed by a verb clause (not "since 1995" or "as a hero")
    if marker_word in {"since", "as"} and relation == "Cause":
        if idx + 1 < len(tokens) and tokens[idx + 1].pos == "CD":
            return False
        for look_tok in tokens[idx + 1:idx + 6]:
            if look_tok.text in {",", ";", ".", "!"}:
                break
            if look_tok.pos.startswith("VB") or look_tok.pos == "MD":
                return True
        return False

    # "so" is a result connective only after clause punctuation (not degree adverb "so good")
    if marker_word == "so" and relation == "Result":
        if idx == 0 or tokens[idx - 1].text not in {",", ";"}:
            return False
        if idx + 1 < len(tokens) and tokens[idx + 1].pos.startswith(("JJ", "RB")):
            return False

    return True

# check if an explicit discourse connective starts at token index idx
def match_connective_at(tokens, idx):
    n = len(tokens)
    for relation, phrases in RST_CONNECTIVES.items():
        for phrase in phrases:
            parts = phrase.split()
            k = len(parts)
            if idx + k > n:
                continue
            if all(tokens[idx + offset].text.lower() == parts[offset] for offset in range(k)):
                if is_valid_discourse_connective(tokens, idx, phrase, relation):
                    return relation, phrase, k
    return None, None, 0

# segment a sentence into elementary discourse units (EDUs) and record rhetorical relations
def segment_sentence_edus(sentence):
    tokens = sentence.tokens
    if not tokens:
        return []

    edu_id = 0
    edu_relations = {0: None}
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        rel, phrase, span_len = match_connective_at(tokens, i)

        # start or label an EDU when a discourse connective appears
        if rel is not None and i > 0 and sum(1 for t in tokens[:i] if any(c.isalnum() for c in t.text)) >= 2:
            if edu_relations.get(edu_id) is not None or any(t.edu_id == edu_id for t in tokens[:i]):
                edu_id += 1
            edu_relations[edu_id] = rel
        elif rel is not None and i == 0:
            edu_relations[edu_id] = rel

        if span_len > 1:
            for offset in range(span_len):
                tokens[i + offset].edu_id = edu_id
            i += span_len
            continue

        tok.edu_id = edu_id

        # split into a new EDU after clause punctuation
        if tok.text in {",", ";", ":", "--"} and i < n - 2:
            edu_id += 1
            if edu_id not in edu_relations:
                edu_relations[edu_id] = None
        i += 1

    edus = []
    for eid in sorted(edu_relations.keys()):
        edu_tokens = [t for t in tokens if t.edu_id == eid]
        if edu_tokens:
            edus.append({"edu_id": eid, "relation": edu_relations[eid], "tokens": edu_tokens, "role": "Neutral", "rst_weight": 1.0})
    return edus

# assign nucleus vs satellite weights to EDUs across all sentences in the review
def apply_rst(sentences, nucleus_w=NUCLEUS_WEIGHT, satellite_w=SATELLITE_WEIGHT):
    for sentence in sentences:
        edus = segment_sentence_edus(sentence)
        num_edus = len(edus)

        for idx, edu in enumerate(edus):
            rel = edu["relation"]

            # concession ("although", "despite", "while"): conceded EDU is satellite, main clause is nucleus
            if rel == "Concession":
                edu["role"] = "Satellite"
                edu["rst_weight"] = satellite_w
                if idx == 0 and num_edus > 1:
                    edus[idx + 1]["role"] = "Nucleus"
                    edus[idx + 1]["rst_weight"] = nucleus_w
                elif idx > 0 and edus[idx - 1]["role"] == "Neutral":
                    edus[idx - 1]["role"] = "Nucleus"
                    edus[idx - 1]["rst_weight"] = nucleus_w

            # contrast ("but", "however", "yet"): pivot EDU is nucleus, preceding setup clause is satellite
            elif rel == "Contrast":
                edu["role"] = "Nucleus"
                edu["rst_weight"] = nucleus_w
                if idx > 0 and edus[idx - 1]["role"] == "Neutral":
                    edus[idx - 1]["role"] = "Satellite"
                    edus[idx - 1]["rst_weight"] = CONTRAST_PRE_SATELLITE_WEIGHT

            # result ("therefore", "thus", "consequently"): conclusion EDU is nucleus
            elif rel == "Result":
                edu["role"] = "Nucleus"
                edu["rst_weight"] = nucleus_w

            # condition ("if", "unless"): condition EDU is satellite
            elif rel == "Condition":
                edu["role"] = "Satellite"
                edu["rst_weight"] = satellite_w
                if idx == 0 and num_edus > 1 and edus[idx + 1]["role"] == "Neutral":
                    edus[idx + 1]["role"] = "Nucleus"
                    edus[idx + 1]["rst_weight"] = 1.25

            # cause ("because", "since", "due to"): reason EDU is satellite, claim EDU is nucleus
            elif rel == "Cause":
                edu["role"] = "Satellite"
                edu["rst_weight"] = CAUSE_SATELLITE_WEIGHT
                if idx > 0 and edus[idx - 1]["role"] == "Neutral":
                    edus[idx - 1]["role"] = "Nucleus"
                    edus[idx - 1]["rst_weight"] = 1.3
                elif idx == 0 and num_edus > 1 and edus[idx + 1]["role"] == "Neutral":
                    edus[idx + 1]["role"] = "Nucleus"
                    edus[idx + 1]["rst_weight"] = 1.3

        for edu in edus:
            for tok in edu["tokens"]:
                tok.weight *= edu["rst_weight"]
                tok.rst_role = edu["role"]

    return sentences

# compute length-normalized RST discourse features for model M4
def rst_features(sentences):
    tokens = flatten(sentences)
    total_words = max(1, sum(1 for t in tokens if any(c.isalnum() for c in t.text)))

    nuc_pos = 0.0
    nuc_neg = 0.0
    sat_pos = 0.0
    sat_neg = 0.0
    weighted_pos = 0.0
    weighted_neg = 0.0

    for t in tokens:
        if t.prior_polarity == 0:
            continue
        role = getattr(t, "rst_role", "Neutral")
        val = t.shifted_polarity
        w_val = t.shifted_polarity * t.weight

        if w_val > 0:
            weighted_pos += w_val
        elif w_val < 0:
            weighted_neg += abs(w_val)

        if role == "Nucleus":
            if val > 0:
                nuc_pos += val
            elif val < 0:
                nuc_neg += abs(val)
        elif role == "Satellite":
            if val > 0:
                sat_pos += val
            elif val < 0:
                sat_neg += abs(val)

    net_weighted = weighted_pos - weighted_neg
    net_nucleus = nuc_pos - nuc_neg
    # scale densities by 25.0 to match the numeric range of BoW word counts
    scale = 25.0

    return {
        "rst_nucleus_pos_density": (nuc_pos / total_words) * scale,
        "rst_nucleus_neg_density": (nuc_neg / total_words) * scale,
        "rst_satellite_pos_density": (sat_pos / total_words) * scale,
        "rst_satellite_neg_density": (sat_neg / total_words) * scale,
        "rst_weighted_pos_density": (weighted_pos / total_words) * scale,
        "rst_weighted_neg_density": (weighted_neg / total_words) * scale,
        "rst_weighted_polarity_density": (net_weighted / total_words) * scale,
        "rst_weighted_pos_excess_density": (max(0.0, net_weighted) / total_words) * scale,
        "rst_weighted_neg_excess_density": (max(0.0, -net_weighted) / total_words) * scale,
        "rst_nucleus_pos_excess_density": (max(0.0, net_nucleus) / total_words) * scale,
        "rst_nucleus_neg_excess_density": (max(0.0, -net_nucleus) / total_words) * scale
    }
