# pronominal anaphora resolution and topical entity salience module (model M3)
import nltk
from collections import Counter
from preprocess import flatten

# third-person personal and reflexive pronouns to resolve
PERSONAL_PRONOUNS = {"he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs"}
REFLEXIVE_PRONOUNS = {"himself", "herself", "itself", "themselves"}
ALL_TARGET_PRONOUNS = PERSONAL_PRONOUNS | REFLEXIVE_PRONOUNS

# explicitly gendered masculine and feminine nouns and titles
MASCULINE_WORDS = {
    "mr", "sir", "king", "prince", "father", "dad", "son", "brother", "uncle",
    "husband", "boy", "man", "gentleman", "actor", "guy", "fellow", "policeman", "businessman", "waiter", "priest"
}
FEMININE_WORDS = {
    "mrs", "ms", "miss", "madam", "queen", "princess", "mother", "mom", "daughter",
    "sister", "aunt", "wife", "girl", "woman", "lady", "actress", "heroine", "waitress", "bride", "widow"
}

# gender-neutral human role nouns in movie reviews (can match either he or she)
HUMAN_ROLE_WORDS = {
    "director", "writer", "author", "character", "protagonist", "antagonist",
    "villain", "hero", "star", "lead", "filmmaker", "producer", "critic", "viewer", "person", "friend", "child", "kid", "parent"
}

# core movie-domain nouns that frequently act as discourse centers
CORE_MOVIE_NOUNS = {
    "movie", "film", "plot", "story", "script", "screenplay", "acting", "performance", "character",
    "director", "cast", "ending", "scene", "dialogue", "comedy", "drama", "thriller", "sequel",
    "cinema", "work", "picture", "production", "pacing", "direction", "humor", "action"
}

# generic filler nouns excluded from main topical entities
STOP_ENTITIES = {
    "way", "time", "thing", "fact", "lot", "bit", "kind", "sort", "part", "point", "case", "hand",
    "place", "year", "day", "minute", "hour", "one", "someone", "anyone", "nothing", "everything", "something"
}

# adjectives after "it is/was ..." indicating non-referential pleonastic "it"
PLEONASTIC_ADJ = {
    "clear", "obvious", "true", "false", "hard", "easy", "difficult", "impossible", "possible",
    "likely", "unlikely", "sad", "shame", "pity", "necessary", "important", "evident", "apparent", "worth"
}

# CFG grammar to chunk noun phrases (NP) from POS tags
NP_GRAMMAR = r"NP: {<DT|PRP\$>?<JJ.*>*<NN.*>+}"
NP_PARSER = nltk.RegexpParser(NP_GRAMMAR)

# weight multiplier when a sentiment word modifies a top salient entity
SALIENT_ENTITY_BOOST = 1.35

_male_names = None
_female_names = None

# load male and female proper name sets from nltk names corpus
def _get_nltk_name_sets():
    global _male_names, _female_names
    if _male_names is None or _female_names is None:
        try:
            nltk.data.find("corpora/names")
        except LookupError:
            nltk.download("names", quiet=True)
        from nltk.corpus import names
        _male_names = {w.lower() for w in names.words("male.txt")}
        _female_names = {w.lower() for w in names.words("female.txt")}
    return _male_names, _female_names

# map pronoun to gender/number category: M (male), F (female), N (neuter), P (plural)
def get_pronoun_category(word_lower):
    if word_lower in {"he", "him", "his", "himself"}:
        return "M"
    if word_lower in {"she", "her", "hers", "herself"}:
        return "F"
    if word_lower in {"it", "its", "itself"}:
        return "N"
    if word_lower in {"they", "them", "their", "theirs", "themselves"}:
        return "P"
    return "U"

# infer gender/number category of a candidate noun phrase
def get_np_category(np_tokens, head_token):
    if head_token.pos in {"NNS", "NNPS"}:
        return "P"

    male_names, female_names = _get_nltk_name_sets()
    for tok in np_tokens:
        w = tok.text.lower().strip(".")
        lem = tok.lemma.lower()
        if w in FEMININE_WORDS or lem in FEMININE_WORDS:
            return "F"
        if w in MASCULINE_WORDS or lem in MASCULINE_WORDS:
            return "M"

    if head_token.lemma.lower() in HUMAN_ROLE_WORDS:
        return "PERSON"

    # check proper nouns against nltk names corpus, otherwise treat as unisex person
    if head_token.pos == "NNP":
        for tok in np_tokens:
            if tok.pos == "NNP":
                name_low = tok.text.lower().strip(".")
                in_m = name_low in male_names
                in_f = name_low in female_names
                if in_m and not in_f:
                    return "M"
                if in_f and not in_m:
                    return "F"
        return "PERSON"

    return "N"

# check gender and number agreement between pronoun and candidate NP
def check_agreement(pron_cat, np_cat):
    if pron_cat == np_cat:
        return True
    if np_cat == "PERSON" and pron_cat in {"M", "F"}:
        return True
    return False

# check if "it" is pleonastic/dummy (e.g. "it is obvious that...")
def is_pleonastic_it(tokens, idx):
    if tokens[idx].text.lower() != "it":
        return False
    if idx + 2 < len(tokens):
        next1 = tokens[idx + 1].lemma.lower()
        next2 = tokens[idx + 2].lemma.lower()
        if next1 in {"be", "seem", "appear"} and next2 in PLEONASTIC_ADJ:
            if idx + 3 < len(tokens) and tokens[idx + 3].text.lower() in {"that", "to"}:
                return True
    return False

# extract candidate noun phrases from a sentence using nltk RegexpParser
def extract_sentence_nps(sentence):
    if not sentence.tokens:
        return []

    pos_pairs = [(t.text, t.pos) for t in sentence.tokens]
    tree = NP_PARSER.parse(pos_pairs)
    nps = []
    tok_cursor = 0

    for child in tree:
        if isinstance(child, nltk.Tree) and child.label() == "NP":
            length = len(child.leaves())
            np_tokens = sentence.tokens[tok_cursor:tok_cursor + length]
            head_tok = np_tokens[-1]
            head_lemma = head_tok.lemma.lower()

            if head_lemma not in STOP_ENTITIES and any(c.isalpha() for c in head_lemma):
                head_tok.entity = head_lemma
                is_subj = (tok_cursor < 5) or (np_tokens[0].clause_id == head_tok.clause_id and tok_cursor == 0)
                nps.append({
                    "head_lemma": head_lemma,
                    "head_token": head_tok,
                    "tokens": np_tokens,
                    "sent_id": sentence.sent_id,
                    "clause_id": head_tok.clause_id,
                    "start_idx": tok_cursor,
                    "end_idx": tok_cursor + length - 1,
                    "category": get_np_category(np_tokens, head_tok),
                    "is_subject": is_subj
                })
            tok_cursor += length
        else:
            tok_cursor += 1
    return nps

# resolve pronouns within a 2-sentence window and boost top salient entities
def apply_anaphora(sentences, top_k=5, boost=SALIENT_ENTITY_BOOST):
    all_nps_by_sent = []
    entity_counts = Counter()

    # step 1: extract NPs in every sentence and count entity mentions
    for sentence in sentences:
        sent_nps = extract_sentence_nps(sentence)
        all_nps_by_sent.append(sent_nps)
        for np_item in sent_nps:
            entity_counts[np_item["head_lemma"]] += 1

    # step 2: resolve third-person pronouns across a 2-sentence window
    for s_idx, sentence in enumerate(sentences):
        tokens = sentence.tokens
        for t_idx, token in enumerate(tokens):
            word_low = token.text.lower()
            if word_low not in ALL_TARGET_PRONOUNS:
                continue

            token.is_pronoun = True
            if is_pleonastic_it(tokens, t_idx):
                continue

            pron_cat = get_pronoun_category(word_low)
            is_reflexive = (word_low in REFLEXIVE_PRONOUNS)
            candidates = []
            start_sent = s_idx if is_reflexive else max(0, s_idx - 2)

            for cand_s_idx in range(start_sent, s_idx + 1):
                for np_item in all_nps_by_sent[cand_s_idx]:
                    if cand_s_idx == s_idx and np_item["end_idx"] >= t_idx:
                        continue
                    # binding principle A: reflexive must bind in the same sentence
                    if is_reflexive and cand_s_idx != s_idx:
                        continue
                    # binding principle B: non-reflexive pronoun cannot bind to adjacent non-subject in same clause
                    if not is_reflexive and cand_s_idx == s_idx:
                        if np_item["clause_id"] == token.clause_id and not np_item["is_subject"] and (t_idx - np_item["end_idx"]) <= 2:
                            continue
                    if not check_agreement(pron_cat, np_item["category"]):
                        continue
                    candidates.append(np_item)

            # score candidates by recency, grammatical subject preference, and entity frequency
            best_entity = ""
            best_score = -999.0
            for cand in candidates:
                score = -(s_idx - cand["sent_id"]) * 2.0
                if cand["is_subject"]:
                    score += 2.5
                score += min(3.0, entity_counts[cand["head_lemma"]] * 0.5)
                if cand["head_lemma"] in CORE_MOVIE_NOUNS:
                    score += 1.0
                if score > best_score:
                    best_score = score
                    best_entity = cand["head_lemma"]

            if best_entity:
                token.entity = best_entity
                entity_counts[best_entity] += 1

    # step 3: collect top salient entities (discourse centers) in the review
    top_entities = {ent for ent, _ in entity_counts.most_common(top_k)}
    for ent, count in entity_counts.items():
        if ent in CORE_MOVIE_NOUNS and count >= 2:
            top_entities.add(ent)

    # step 4: upweight sentiment tokens appearing in clauses with a salient entity
    for sentence in sentences:
        salient_clauses = {token.clause_id for token in sentence.tokens if token.entity and token.entity in top_entities}
        for token in sentence.tokens:
            if token.prior_polarity != 0 and token.clause_id in salient_clauses:
                token.weight *= boost

    return sentences

# compute length-normalized anaphora and entity salience features for model M3
def anaphora_features(sentences):
    tokens = flatten(sentences)
    total_words = max(1, sum(1 for t in tokens if any(c.isalnum() for c in t.text)))

    salient_pos = 0.0
    salient_neg = 0.0
    resolved_count = 0

    for t in tokens:
        if t.is_pronoun and t.entity != "":
            resolved_count += 1
        if t.prior_polarity != 0 and t.weight > 1.0:
            weighted_val = t.shifted_polarity * t.weight
            if weighted_val > 0:
                salient_pos += weighted_val
            elif weighted_val < 0:
                salient_neg += abs(weighted_val)

    net_salient = salient_pos - salient_neg
    # scale densities by 25.0 to match the numeric range of BoW word counts
    scale = 25.0

    return {
        "ana_salient_pos_density": (salient_pos / total_words) * scale,
        "ana_salient_neg_density": (salient_neg / total_words) * scale,
        "ana_salient_net_density": (net_salient / total_words) * scale,
        "ana_salient_pos_excess_density": (max(0.0, net_salient) / total_words) * scale,
        "ana_salient_neg_excess_density": (max(0.0, -net_salient) / total_words) * scale,
        "ana_resolved_pronoun_density": (resolved_count / total_words) * scale
    }
