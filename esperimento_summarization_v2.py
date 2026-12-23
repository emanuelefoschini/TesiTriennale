import json
import os
import re
import csv
import glob
import random
import time
from openai import OpenAI

# ─────────────────────────────────────────────
# CONFIGURAZIONE
# ─────────────────────────────────────────────
CARTELLA_PAPERS    = "PeerRead/data/iclr_2017/train/parsed_pdfs/"
FILE_OUTPUT_CSV    = "risultati_200_papers.csv"
FILE_OUTPUT_JSON   = "risultati_200_papers.json"
FILE_OUTPUT_TXT    = "risultati_200_papers.txt"
FILE_OUTPUT_ACCEPT = "acceptance_table.csv"   # tabella riassuntiva accept/reject
FILE_OUTPUT_TABLES = "tabelle_riepilogo.xlsx"


OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

N_PER_CLASSE    = 100
RANDOM_SEED     = 42

# Modelli da testare su OpenRouter
MODELS = [
    "qwen/qwen3.5-9b",
    "qwen/qwen3.5-27b",
]

# ─────────────────────────────────────────────
# SCALA VOTI  ("very good" rimosso → "good")
# ─────────────────────────────────────────────
TEXT_TO_NUM = {
    "poor":          1,
    "below average": 2,
    "average":       3,
    "good":          4,   
    "excellent":     5,
}

VALID_LABELS = '"poor" | "below average" | "average" | "good" | "excellent"'

GUIDELINES_V1 = """ICLR Reviewer Guidelines: originality, novelty, rigor, clarity."""
GUIDELINES_V2 = """ICLR Reviewer Guidelines: rigor, clarity, impact."""


client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an expert ICLR reviewer. "
    "You MUST answer with a VALID JSON OBJECT ONLY. "
    "No explanation, no comments, no surrounding text. "
    "Your output must be EXACTLY one JSON object. "
    "You must be critical and rigorous. "
    "You must be concise."
    f"Use ONLY these labels: {VALID_LABELS}. "
    "Rules: "
    "- final_rating must reflect the criteria; "
    '- acceptance=true ONLY if final_rating is "good" or "excellent"; '
    "- acceptance=false otherwise. "
)

# ─────────────────────────────────────────────
# DESCRIZIONI PER 2-PASS (per campo)
# Usate per costruire un prompt di recupero mirato
# al campo che ha restituito un voto non valido.
# ─────────────────────────────────────────────
FIELD_DESCRIPTIONS = {
    "originality":   (
        "originality and novelty of the research idea "
        "(how new/different is this from prior work?)"
    ),
    "quality":       (
        "technical quality and rigor of the methodology "
        "(are claims well-supported? is the experimental setup sound?)"
    ),
    "clarity":       (
        "clarity and organisation of the writing "
        "(is the paper easy to follow? are figures and tables clear?)"
    ),
    "significance":  (
        "significance and potential impact of the contribution "
        "(does it advance the field in a meaningful way?)"
    ),
    "final_rating":  (
        "overall rating that summarises all dimensions above "
        "(this must also determine acceptance: "
        '"good" or "excellent" → acceptance=true, otherwise → acceptance=false)'
    ),
}

# ─────────────────────────────────────────────
# SELEZIONE BILANCIATA 100+100
# ─────────────────────────────────────────────
def get_accepted_status(json_path: str) -> bool | None:
    review_path = json_path.replace('parsed_pdfs', 'reviews').replace('.pdf.json', '.json')
    if not os.path.exists(review_path):
        return None
    try:
        with open(review_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        val = data.get('accepted')
        if val is None:
            return None
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ('true', '1', 'yes')
    except Exception:
        return None


def select_balanced_papers(cartella: str, n_per_classe: int, seed: int) -> list[str]:
    tutti = glob.glob(os.path.join(cartella, "*.json"))
    if not tutti:
        raise FileNotFoundError(f"Nessun file JSON trovato in {cartella}")

    accettati, rifiutati = [], []
    n312 = []
    for path in tutti:
        if "bis" in path:
            n312.append(path)
            continue
        status = get_accepted_status(path)
        if status is True:
            accettati.append(path)
        elif status is False:
            rifiutati.append(path)

    print(f"Trovati: {len(accettati)} accettati, {len(rifiutati)} rifiutati")

    if len(accettati) < n_per_classe or len(rifiutati) < n_per_classe:
        raise ValueError(
            f"Non abbastanza paper: servono {n_per_classe} per classe, "
            f"trovati {len(accettati)} acc. e {len(rifiutati)} rif."
        )

    rng = random.Random(seed)
    selezionati = rng.sample(accettati, n_per_classe) + rng.sample(rifiutati, n_per_classe)
    rng.shuffle(selezionati)
    if n312:
        selezionati.append(n312[0])   # paper 312 per confronto diretto
    print(f"Selezionati {len(selezionati)} paper")
    return selezionati


# ─────────────────────────────────────────────
# VOTI UMANI
# ─────────────────────────────────────────────
def extract_human_scores(parsed_pdf_path: str) -> dict:
    empty = {"scores": [], "avg": None, "n": 0, "accepted": None,
             "human_originality": None, "human_soundness": None,
             "human_meaningful_comparison": None, "human_clarity": None,
             "human_comments": []}
    review_path = parsed_pdf_path.replace('parsed_pdfs', 'reviews').replace('.pdf.json', '.json')
    if not os.path.exists(review_path):
        return empty
    try:
        with open(review_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        reviews  = data.get('reviews', [])
        accepted = data.get('accepted', None)

        # Deduplicazione: per ogni reviewer tieni solo la review più recente
        best = {}
        for r in reviews:
            if r.get('IS_META_REVIEW', False):
                continue
            key = r.get('OTHER_KEYS', '__unknown__')
            if key not in best:
                best[key] = r
            else:
                try:
                    d_new = dateparser.parse(r.get('DATE', '').split('(')[0].strip())
                    d_old = dateparser.parse(best[key].get('DATE', '').split('(')[0].strip())
                    if d_new and d_old and d_new > d_old:
                        best[key] = r
                    elif d_new and not d_old:
                        best[key] = r
                except Exception:
                    pass
        reviews = list(best.values())

        scores = []
        orig_scores, sound_scores, comp_scores, clar_scores = [], [], [], []
        comments = []
        seen_comments = set()
        for r in reviews:
            voto = r.get('rating') or r.get('RATING') or r.get('RECOMMENDATION') or ''
            if isinstance(voto, str) and ':' in voto:
                voto = voto.split(':')[0].strip()
            m = re.search(r'\d+', str(voto))
            if m:
                scores.append(int(m.group()))
            if r.get('IS_ANNOTATED', False):
                if r.get('ORIGINALITY') is not None:
                    orig_scores.append(int(r['ORIGINALITY']))
                if r.get('SOUNDNESS_CORRECTNESS') is not None:
                    sound_scores.append(int(r['SOUNDNESS_CORRECTNESS']))
                if r.get('MEANINGFUL_COMPARISON') is not None:
                    comp_scores.append(int(r['MEANINGFUL_COMPARISON']))
                if r.get('CLARITY') is not None:
                    clar_scores.append(int(r['CLARITY']))
            c = r.get('comments', '').strip()
            if c and c not in seen_comments:
                seen_comments.add(c)
                comments.append(c)

        def avg_or_none(lst):
            return round(sum(lst) / len(lst), 2) if lst else None

        return {
            "scores":                      scores,
            "avg":                         avg_or_none(scores),
            "n":                           len(scores),
            "accepted":                    accepted,
            "human_originality":           avg_or_none(orig_scores),
            "human_soundness":             avg_or_none(sound_scores),
            "human_meaningful_comparison": avg_or_none(comp_scores),
            "human_clarity":               avg_or_none(clar_scores),
            "human_comments":              comments,
        }
    except Exception:
        return empty


# ─────────────────────────────────────────────
# TESTO PAPER  (full-paper, no RAG)
# ─────────────────────────────────────────────
def extract_clean_paper_text(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    md       = data.get("metadata", {})
    title    = md.get("title", "")
    abstract = md.get("abstractText", "")
    txt      = f"Title: {title}\n\nAbstract:\n{abstract}\n\n"
    for sec in md.get("sections", []):
        h = sec.get("heading", "") or ""
        if "reference" in h.lower():
            continue
        txt += f"### {h}\n{sec.get('text','')}\n\n"
    return txt 
"""if len(txt) <= MAX_CHARS_PAPER else txt[:MAX_CHARS_PAPER] + "\n[... truncated ...]"""


# ─────────────────────────────────────────────
# PARSING JSON
# ─────────────────────────────────────────────
def try_parse_json(text: str) -> dict | None:
    clean = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        return json.loads(clean)
    except Exception:
        pass
    for x in re.findall(r"\{[\s\S]{20,}\}", clean):
        try:
            return json.loads(x)
        except Exception:
            pass
    return None


# ─────────────────────────────────────────────
# PROMPT V1 / V2
# ─────────────────────────────────────────────
def build_prompt_v1(paper: str) -> str:
    return f"""
Use ONLY: {VALID_LABELS}.

Return ONLY this JSON:

{{
  "originality": "<label>",
  "quality": "<label>",
  "clarity": "<label>",
  "significance": "<label>",
  "final_rating": "<label>",
  "acceptance": <true or false>,
  "strengths": "<overall strengths>",
  "weaknesses": "<overall weaknesses>"
}}

Rules:
- acceptance=true ONLY if final_rating is "good" or "excellent".

Guidelines:
{GUIDELINES_V1}

PAPER:
{paper}
"""


def build_prompt_v2(paper: str) -> str:
    return f"""
Use ONLY: {VALID_LABELS}.

Return ONLY this JSON:

{{
  "quality": "<label>",
  "clarity": "<label>",
  "significance": "<label>",
  "final_rating": "<label>",
  "acceptance": <true or false>,
  "strengths": "<overall strengths>",
  "weaknesses": "<overall weaknesses>"
}}

Rules:
- acceptance=true ONLY if final_rating is "good" or "excellent".

Guidelines:
{GUIDELINES_V2}

PAPER:
{paper}
"""


# ─────────────────────────────────────────────
# PROMPT 2-PASS 
# ─────────────────────────────────────────────
def build_2pass_prompt(paper: str, missing_fields: list[str], partial_json: dict) -> str:
    """
    Costruisce un prompt di recupero mirato ai soli campi che hanno
    restituito un voto non valido nel primo pass.
    Mostra al modello il JSON parziale già ottenuto e chiede solo
    di completare/correggere i campi problematici.
    """
    fields_detail = "\n".join(
        f'  - "{f}": rate the {FIELD_DESCRIPTIONS.get(f, f)} of this paper'
        for f in missing_fields
    )
    partial_str = json.dumps(
        {k: v for k, v in partial_json.items() if k not in missing_fields},
        ensure_ascii=False,
        indent=2
    )
    # Costruisci il template JSON atteso (solo i campi mancanti + acceptance se final_rating è tra quelli)
    need_acceptance = "final_rating" in missing_fields
    missing_template = {f: "<label>" for f in missing_fields}
    if need_acceptance:
        missing_template["acceptance"] = "<true or false>"

    return f"""
Your previous response was missing or had invalid values for these fields:
{fields_detail}

Use ONLY these labels for text fields: {VALID_LABELS}.

The valid values you already provided (DO NOT change these):
{partial_str}

Now return ONLY a JSON object with the missing/invalid fields filled in correctly:

{json.dumps(missing_template, indent=2)}

Rules:
- Every text field MUST be one of: {VALID_LABELS}
- acceptance=true ONLY if final_rating is "good" or "excellent" (only include if "final_rating" is in the missing fields above).

PAPER (for reference):
{paper}
"""


# ─────────────────────────────────────────────
# CHIAMATA LLM via OpenRouter (OpenAI SDK)
# ─────────────────────────────────────────────
def call_llm(model_name: str, system: str, user: str) -> str:
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.0,
        #max_tokens=8192,
    )
    return response.choices[0].message.content or ""


# ─────────────────────────────────────────────
# VALIDAZIONE CAMPI
# ─────────────────────────────────────────────
def find_invalid_label_fields(parsed: dict, expected_fields: list[str]) -> list[str]:
    """
    Ritorna la lista dei campi di tipo label che sono assenti
    o contengono un valore non valido (non in TEXT_TO_NUM).
    """
    invalid = []
    for field in expected_fields:
        val = parsed.get(field)
        if val is None or str(val).lower().strip() not in TEXT_TO_NUM:
            invalid.append(field)
    return invalid


# ─────────────────────────────────────────────
# RUN REVIEW con 2-PASS
# ─────────────────────────────────────────────
FALLBACK_V1 = {
    "originality": "poor", "quality": "poor", "clarity": "poor",
    "significance": "poor", "final_rating": "poor", "acceptance": False,
    "strengths": "", "weaknesses": "",
}
FALLBACK_V2 = {
    "quality": "poor", "clarity": "poor", "significance": "poor",
    "final_rating": "poor", "acceptance": False,
    "strengths": "", "weaknesses": "",
}

# Campi label attesi per ciascuna versione
LABEL_FIELDS_V1 = ["originality", "quality", "clarity", "significance", "final_rating"]
LABEL_FIELDS_V2 = ["quality", "clarity", "significance", "final_rating"]


def run_review(model_name: str, paper_text: str, version: str) -> dict:
    """
    Esegue la review del paper con il modello indicato.

    Strategia 2-pass:
      PASS 1 — prompt standard; se tutti i campi label sono validi → fine.
      PASS 2 — solo se ci sono campi invalidi/mancanti: prompt mirato
               ai soli campi problematici, con descrizione specifica
               della dimensione da valutare. Il JSON parziale valido
               viene preservato e i campi recuperati vengono innestati.

    version: "v1" (con originality) | "v2" (senza originality)
    """
    prompt        = build_prompt_v1(paper_text) if version == "v1" else build_prompt_v2(paper_text)
    fallback      = FALLBACK_V1.copy()          if version == "v1" else FALLBACK_V2.copy()
    label_fields  = LABEL_FIELDS_V1             if version == "v1" else LABEL_FIELDS_V2

    raw    = None
    parsed = None
    used_fallback  = False   # True se almeno un campo ha usato il fallback
    fallback_fields: list[str] = []  # campi che hanno ricevuto il valore di fallback

    # ── PASS 1 ────────────────────────────────
    try:
        raw = call_llm(model_name, SYSTEM_PROMPT, prompt)
        time.sleep(10)
    except Exception as e:
        print(f"    [{version}] Pass 1 — LLM error: {e}")
        raw = f'{{"error": "{e}"}}'

    parsed = try_parse_json(raw)
    if parsed is None or "error" in parsed:
        print(f"    [{version}] Pass 1 — parse fallito, raw: {raw[:120]!r}")
        parsed = {}

    # ── Controlla campi invalidi ───────────────
    invalid_fields = find_invalid_label_fields(parsed, label_fields)

    if invalid_fields:
        print(
            f"    [{version}] Pass 1 — campi invalidi/mancanti: {invalid_fields}. "
            f"Avvio 2-pass mirato…"
        )

        # ── PASS 2 ────────────────────────────
        prompt2 = build_2pass_prompt(paper_text, invalid_fields, parsed)
        raw2    = None
        parsed2 = None

        try:
            raw2 = call_llm(model_name, SYSTEM_PROMPT, prompt2)
            time.sleep(10)
        except Exception as e:
            print(f"    [{version}] Pass 2 — LLM error: {e}")
            raw2 = "{}"

        parsed2 = try_parse_json(raw2)
        if parsed2 is None:
            print(f"    [{version}] Pass 2 — parse fallito, raw: {raw2[:120]!r}")
            parsed2 = {}

        # Innesta i campi recuperati nel parsed originale
        for field in invalid_fields:
            if field in parsed2:
                parsed[field] = parsed2[field]
        # Aggiorna acceptance se final_rating era tra i campi da recuperare
        if "final_rating" in invalid_fields and "acceptance" in parsed2:
            parsed["acceptance"] = parsed2["acceptance"]

        # Controlla se ci sono ancora campi invalidi dopo il 2-pass
        still_invalid = find_invalid_label_fields(parsed, label_fields)
        if still_invalid:
            print(
                f"    [{version}] 2-pass: ancora campi invalidi ({still_invalid}), "
                f"applico fallback per questi campi."
            )
            for field in still_invalid:
                parsed[field] = fallback[field]
            used_fallback = True
            fallback_fields = still_invalid
    else:
        print(f"    [{version}] Pass 1 — tutti i campi validi. ✓")

    # ── Assicurati che acceptance sia coerente ─
    final_text = str(parsed.get("final_rating", "")).lower().strip()
    if "acceptance" not in parsed or not isinstance(parsed.get("acceptance"), bool):
        parsed["acceptance"] = final_text in ("good", "excellent")

    # ── Normalizza e ritorna ───────────────────
    def to_num(x):
        return TEXT_TO_NUM.get(str(x).lower().strip(), None)

    final_num = to_num(parsed.get("final_rating"))
    return {
        "raw":               raw,
        "parsed":            parsed,
        "originality_text":  parsed.get("originality") if version == "v1" else None,
        "quality_text":      parsed.get("quality"),
        "clarity_text":      parsed.get("clarity"),
        "significance_text": parsed.get("significance"),
        "final_rating_text": parsed.get("final_rating"),
        "acceptance":        parsed.get("acceptance"),
        "strengths":         parsed.get("strengths"),
        "weaknesses":        parsed.get("weaknesses"),
        "originality":       to_num(parsed.get("originality")) if version == "v1" else None,
        "quality":           to_num(parsed.get("quality")),
        "clarity":           to_num(parsed.get("clarity")),
        "significance":      to_num(parsed.get("significance")),
        "final_1to5":        final_num,
        "final_1to10":       final_num * 2 if final_num is not None else None,
        "used_fallback":     used_fallback,
        "fallback_fields":   "|".join(fallback_fields) if fallback_fields else "",
    }



# ─────────────────────────────────────────────
# PIPELINE ALLINEAMENTO
# ─────────────────────────────────────────────
SYSTEM_PROMPT_ALIGNMENT = (
    "You are an expert ICLR reviewer. "
    "You MUST answer with a VALID JSON OBJECT ONLY. "
    "No explanation, no comments, no surrounding text."
)

def build_alignment_prompt(strengths: str, weaknesses: str, human_comments: list) -> str:
    comments_block = "\n\n".join(
        f"[Reviewer {i+1}]: {c}" for i, c in enumerate(human_comments)
    )
    return f"""You are given the strengths and weaknesses produced by an LLM reviewer for a research paper,
and the textual comments written by human reviewers for the same paper.

Evaluate how well the LLM strengths and weaknesses align with what the human reviewers said.

LLM STRENGTHS:
{strengths}

LLM WEAKNESSES:
{weaknesses}

HUMAN REVIEWER COMMENTS:
{comments_block}

Return ONLY this JSON:
{{
  "alignment_score": <float 0.0-1.0>,
  "alignment_label": "<aligned | partial | not_aligned>",
  "alignment_explanation": "<1-2 sentences>"
}}

Rules:
- 1.0 = LLM captured same key points as humans; 0.0 = completely different
- alignment_label must be exactly: "aligned", "partial", or "not_aligned"
"""

def run_alignment(model_name: str, strengths: str, weaknesses: str, human_comments: list) -> dict:
    empty = {"alignment_score": None, "alignment_label": None, "alignment_explanation": None}
    # Usa quello che c'è anche se parziale
    s = (strengths or "").strip()
    w = (weaknesses or "").strip()
    if not human_comments or (not s and not w):
        return empty
    prompt = build_alignment_prompt(s or "(not provided)", w or "(not provided)", human_comments)
    try:
        raw = call_llm(model_name, SYSTEM_PROMPT_ALIGNMENT, prompt)
        time.sleep(10)
    except Exception as e:
        print(f"    [alignment] LLM error: {e}")
        return empty
    parsed = try_parse_json(raw)
    if parsed is None:
        print(f"    [alignment] parse fallito: {raw[:120]!r}")
        return empty
    score = parsed.get("alignment_score")
    label = parsed.get("alignment_label", "")
    if label not in ("aligned", "partial", "not_aligned"):
        label = None
    try:
        score = round(float(score), 3) if score is not None else None
    except Exception:
        score = None
    return {
        "alignment_score":       score,
        "alignment_label":       label,
        "alignment_explanation": parsed.get("alignment_explanation"),
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print(f"ESPERIMENTO 50 PAPER × {len(MODELS)} MODELLI  (OpenRouter)")
    print("=" * 60)

    papers = select_balanced_papers(CARTELLA_PAPERS, N_PER_CLASSE, RANDOM_SEED)

    # ── Intestazioni CSV dettagliato ──────────────────────────
    CSV_HEADERS = [
        "model", "paper_id", "file", "ground_truth_accepted",
        "human_scores_raw", "human_avg_score", "human_n_reviewers",
        
        # Campi umani specifici
        "human_originality", "human_soundness", 
        "human_clarity", "human_meaningful_comparison",
        
        # V1 testuali
        "v1_originality_text", "v1_quality_text", "v1_clarity_text",
        "v1_significance_text", "v1_final_rating_text",
        "v1_strengths", "v1_weaknesses",
        # V1 numerici
        "v1_originality", "v1_quality", "v1_clarity", "v1_significance",
        "v1_final_rating_1to5", "v1_final_rating_1to10", "v1_acceptance",
        
        #Alignment V1
        "v1_alignment_score", "v1_alignment_label", "v1_alignment_explanation",

        # V2 testuali
        "v2_quality_text", "v2_clarity_text",
        "v2_significance_text", "v2_final_rating_text",
        "v2_strengths", "v2_weaknesses",
        # V2 numerici
        "v2_quality", "v2_clarity", "v2_significance",
        "v2_final_rating_1to5", "v2_final_rating_1to10", "v2_acceptance",
        
        #Alignment V2
        "v2_alignment_score", "v2_alignment_label", "v2_alignment_explanation",

        # Delta
        "delta_final_v1_vs_v2", "delta_quality_v1_vs_v2",
        "delta_clarity_v1_vs_v2", "delta_significance_v1_vs_v2",
        "delta_v1_vs_human", "delta_v2_vs_human",
        # Fallback
        "v1_used_fallback", "v1_fallback_fields",
        "v2_used_fallback", "v2_fallback_fields",
    ]

    # ── Intestazioni tabella acceptance ───────────────────────
    # Formato: paper | ground_truth | <shortmodel>_v1 | <shortmodel>_v2  ...
    ACCEPT_HEADERS = ["paper", "ground_truth"]
    for m in MODELS:
        short = m.split("/")[-1]        # es. "qwen3.5-9b"
        ACCEPT_HEADERS += [f"{short}_v1", f"{short}_v2"]

    # paper_id → riga tabella acceptance (si costruisce incrementalmente)
    accept_rows: dict[str, dict] = {}

    all_json = []

    with open(FILE_OUTPUT_CSV, "w", newline="", encoding="utf-8") as csv_file, \
         open(FILE_OUTPUT_TXT, "w", encoding="utf-8") as txt_file:

        writer = csv.DictWriter(csv_file, fieldnames=CSV_HEADERS, extrasaction='ignore')
        writer.writeheader()

        for model_name in MODELS:
            short_name = model_name.split("/")[-1]
            print(f"\n{'#'*60}\n  MODELLO: {model_name}\n{'#'*60}")

            for idx, json_path in enumerate(papers, 1):
                nome_file = os.path.basename(json_path)
                paper_id  = os.path.splitext(nome_file)[0]

                print(f"\n[{short_name}] {idx}/{len(papers)}: {nome_file}")
                txt_file.write(
                    f"\n{'='*60}\n[{model_name}] {idx}/{len(papers)}: {nome_file}\n{'='*60}\n"
                )

                paper_text   = extract_clean_paper_text(json_path)
                human        = extract_human_scores(json_path)
                ground_truth = human["accepted"]

                txt_file.write(f"Ground truth: {'ACCEPTED' if ground_truth else 'REJECTED'}\n")
                txt_file.write(f"Human avg: {human['avg']} (n={human['n']})\n")

                # ── Reviews ───────────────────────────────────
                print(f"  Review V1 (con originality)…")
                v1 = run_review(model_name, paper_text, version="v1")
                txt_file.write(
                    f"\n[V1]\n{json.dumps(v1['parsed'], indent=2, ensure_ascii=False)}\n"
                )

                print(f"  Review V2 (senza originality)…")
                v2 = run_review(model_name, paper_text, version="v2")
                txt_file.write(
                    f"\n[V2]\n{json.dumps(v2['parsed'], indent=2, ensure_ascii=False)}\n"
                )

                # ── Allineamento ─────────────────────────────────
                print(f"  Alignment V1…")
                aln_v1 = run_alignment(
                    model_name,
                    strengths=v1["strengths"],
                    weaknesses=v1["weaknesses"],
                    human_comments=human["human_comments"],
                )
                print(f"  Alignment V2…")
                aln_v2 = run_alignment(
                    model_name,
                    strengths=v2["strengths"],
                    weaknesses=v2["weaknesses"],
                    human_comments=human["human_comments"],
                )

                # ── Delta ─────────────────────────────────────
                def safe_delta(a, b):
                    try:
                        return round(float(a) - float(b), 2)
                    except Exception:
                        return None

                d_final = safe_delta(v1["final_1to5"],  v2["final_1to5"])
                d_qual  = safe_delta(v1["quality"],      v2["quality"])
                d_clar  = safe_delta(v1["clarity"],      v2["clarity"])
                d_sig   = safe_delta(v1["significance"], v2["significance"])
                d_v1_h  = safe_delta(v1["final_1to10"],  human["avg"])
                d_v2_h  = safe_delta(v2["final_1to10"],  human["avg"])

                # ── CSV dettagliato ───────────────────────────
                row = {
                    "model":                    model_name,
                    "paper_id":                 paper_id,
                    "file":                     nome_file,
                    "ground_truth_accepted":    ground_truth,
                    "human_scores_raw":         "|".join(str(s) for s in human["scores"]),
                    "human_avg_score":          human["avg"],
                    "human_n_reviewers":        human["n"],
                    
                    # --- INSERIMENTO DATI UMANI ---
                    "human_originality":           human.get("human_originality"),
                    "human_soundness":             human.get("human_soundness"),
                    "human_clarity":               human.get("human_clarity"),
                    "human_meaningful_comparison": human.get("human_meaningful_comparison"),

                    "v1_originality_text":      v1["originality_text"],
                    "v1_quality_text":          v1["quality_text"],
                    "v1_clarity_text":          v1["clarity_text"],
                    "v1_significance_text":     v1["significance_text"],
                    "v1_final_rating_text":     v1["final_rating_text"],
                    "v1_strengths":             v1["strengths"],
                    "v1_weaknesses":            v1["weaknesses"],
                    "v1_originality":           v1["originality"],
                    "v1_quality":               v1["quality"],
                    "v1_clarity":               v1["clarity"],
                    "v1_significance":          v1["significance"],
                    "v1_final_rating_1to5":     v1["final_1to5"],
                    "v1_final_rating_1to10":    v1["final_1to10"],
                    "v1_acceptance":            v1["acceptance"],

                    # --- INSERIMENTO ALIGNMENT V1 ---
                    "v1_alignment_score":       aln_v1.get("alignment_score"),
                    "v1_alignment_label":       aln_v1.get("alignment_label"),
                    "v1_alignment_explanation": aln_v1.get("alignment_explanation"),

                    "v2_quality_text":          v2["quality_text"],
                    "v2_clarity_text":          v2["clarity_text"],
                    "v2_significance_text":     v2["significance_text"],
                    "v2_final_rating_text":     v2["final_rating_text"],
                    "v2_strengths":             v2["strengths"],
                    "v2_weaknesses":            v2["weaknesses"],
                    "v2_quality":               v2["quality"],
                    "v2_clarity":               v2["clarity"],
                    "v2_significance":          v2["significance"],
                    "v2_final_rating_1to5":     v2["final_1to5"],
                    "v2_final_rating_1to10":    v2["final_1to10"],
                    "v2_acceptance":            v2["acceptance"],

                    # --- INSERIMENTO ALIGNMENT V2 ---
                    "v2_alignment_score":       aln_v2.get("alignment_score"),
                    "v2_alignment_label":       aln_v2.get("alignment_label"),
                    "v2_alignment_explanation": aln_v2.get("alignment_explanation"),

                    "delta_final_v1_vs_v2":         d_final,
                    "delta_quality_v1_vs_v2":        d_qual,
                    "delta_clarity_v1_vs_v2":        d_clar,
                    "delta_significance_v1_vs_v2":   d_sig,
                    "delta_v1_vs_human":             d_v1_h,
                    "delta_v2_vs_human":             d_v2_h,
                    "v1_used_fallback":              v1["used_fallback"],
                    "v1_fallback_fields":            v1["fallback_fields"],
                    "v2_used_fallback":              v2["used_fallback"],
                    "v2_fallback_fields":            v2["fallback_fields"],
                }
                writer.writerow(row)
                csv_file.flush()

                # ── Tabella acceptance (si aggiorna per ogni modello) ──
                if paper_id not in accept_rows:
                    accept_rows[paper_id] = {
                        "paper":        paper_id,
                        "ground_truth": ground_truth,
                    }
                accept_rows[paper_id][f"{short_name}_v1"] = v1["acceptance"]
                accept_rows[paper_id][f"{short_name}_v2"] = v2["acceptance"]

                # ── JSON ──────────────────────────────────────
                all_json.append({
                    "model": model_name, "paper_id": paper_id,
                    "ground_truth": ground_truth, "human": human,
                    "v1": {k: val for k, val in v1.items() if k != "raw"},
                    "v2": {k: val for k, val in v2.items() if k != "raw"},
                    "alignment": {"v1": aln_v1, "v2": aln_v2},
                    "deltas": {
                        "final_v1_vs_v2":   d_final, "quality_v1_vs_v2": d_qual,
                        "clarity_v1_vs_v2": d_clar,  "sig_v1_vs_v2":     d_sig,
                        "v1_vs_human":      d_v1_h,  "v2_vs_human":      d_v2_h,
                    }
                })

                print(
                    f"  ✓ V1={v1['final_rating_text']}({v1['final_1to5']}) acc={v1['acceptance']}  "
                    f"V2={v2['final_rating_text']}({v2['final_1to5']}) acc={v2['acceptance']}  "
                    f"Human avg={human['avg']} gt={ground_truth}"
                )

    # ── Salva JSON ────────────────────────────────────────────
    with open(FILE_OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_json, f, ensure_ascii=False, indent=2)

    # ── Salva tabella acceptance ──────────────────────────────
    with open(FILE_OUTPUT_ACCEPT, "w", newline="", encoding="utf-8") as acc_file:
        acc_writer = csv.DictWriter(
            acc_file, fieldnames=ACCEPT_HEADERS, extrasaction='ignore'
        )
        acc_writer.writeheader()
        for paper_id in sorted(accept_rows.keys()):
            acc_writer.writerow(accept_rows[paper_id])

    print(f"\n{'='*60}")
    print(f"Completato: {len(papers)} paper × {len(MODELS)} modelli")
    print(f"  CSV dettagliato  → {FILE_OUTPUT_CSV}")
    print(f"  CSV acceptance   → {FILE_OUTPUT_ACCEPT}")
    print(f"  JSON             → {FILE_OUTPUT_JSON}")
    print(f"  TXT log          → {FILE_OUTPUT_TXT}")
    print("=" * 60)

    # ── Genera tabelle di riepilogo Excel ─────────────────────
    generate_summary_tables(FILE_OUTPUT_CSV, FILE_OUTPUT_TABLES)
    print(f"  Tabelle riepilogo → {FILE_OUTPUT_TABLES}")


def generate_summary_tables(csv_path: str, xlsx_path: str):
    """
    Legge il CSV completo e genera un Excel con 4 fogli di riepilogo:
    1. Acceptance      — GT vs predizione per modello/versione
    2. Alignment       — score allineamento LLM vs testo umano
    3. Score Comparison — voti LLM per categoria vs voti umani
    4. Numerical Scores — voto finale numerico (1-10) LLM vs umano
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment as XlAlign, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("openpyxl non disponibile, skip tabelle Excel")
        return

    import csv as csv_mod

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv_mod.DictReader(f))

    if not rows:
        return

    models  = list(dict.fromkeys(r["model"] for r in rows))
    papers  = list(dict.fromkeys(r["paper_id"] for r in rows))
    shorts  = {m: m.split("/")[-1] for m in models}

    # Stili
    HDR_FILL  = PatternFill("solid", start_color="2F5496", end_color="2F5496")
    GRP_FILL  = PatternFill("solid", start_color="D6E4F7", end_color="D6E4F7")
    HDR_FONT  = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    BODY_FONT = Font(name="Arial", size=10)
    GRP_FONT  = Font(bold=True, name="Arial", size=10)
    CENTER    = XlAlign(horizontal="center", vertical="center", wrap_text=True)
    LEFT      = XlAlign(horizontal="left",   vertical="center", wrap_text=True)

    def hdr(ws, cell, val):
        ws[cell] = val
        ws[cell].font = HDR_FONT
        ws[cell].fill = HDR_FILL
        ws[cell].alignment = CENTER

    def grp(ws, cell, val):
        ws[cell] = val
        ws[cell].font = GRP_FONT
        ws[cell].fill = GRP_FILL
        ws[cell].alignment = CENTER

    def body(ws, cell, val, align=CENTER):
        ws[cell] = val
        ws[cell].font = BODY_FONT
        ws[cell].alignment = align

    def col(idx):
        return get_column_letter(idx)

    wb = openpyxl.Workbook()

    # ── FOGLIO 1: Acceptance ──────────────────────────────────
    ws1 = wb.active
    ws1.title = "Acceptance"

    # Header riga 1: gruppi modello
    ws1.column_dimensions["A"].width = 12
    ws1.column_dimensions["B"].width = 8
    hdr(ws1, "A1", "paper_id")
    hdr(ws1, "B1", "GT")
    c = 3
    for m in models:
        ws1.merge_cells(start_row=1, start_column=c, end_row=1, end_column=c+1)
        grp(ws1, f"{col(c)}1", shorts[m])
        ws1.column_dimensions[col(c)].width   = 10
        ws1.column_dimensions[col(c+1)].width = 10
        c += 2
    # Header riga 2: V1/V2
    hdr(ws1, "A2", ""); hdr(ws1, "B2", "")
    c = 3
    for _ in models:
        hdr(ws1, f"{col(c)}2",   "V1")
        hdr(ws1, f"{col(c+1)}2", "V2")
        c += 2
    # Dati
    lookup = {(r["model"], r["paper_id"]): r for r in rows}
    for row_i, pid in enumerate(papers, start=3):
        gt = None
        body(ws1, f"A{row_i}", pid, LEFT)
        for m in models:
            r = lookup.get((m, pid), {})
            if gt is None:
                gt = r.get("ground_truth_accepted", "")
        body(ws1, f"B{row_i}", gt)
        c = 3
        for m in models:
            r = lookup.get((m, pid), {})
            body(ws1, f"{col(c)}{row_i}",   r.get("v1_acceptance", ""))
            body(ws1, f"{col(c+1)}{row_i}", r.get("v2_acceptance", ""))
            c += 2

    # ── FOGLIO 2: Alignment ───────────────────────────────────
    ws2 = wb.create_sheet("Alignment")
    ws2.column_dimensions["A"].width = 12
    hdr(ws2, "A1", "paper_id")
    c = 2
    for m in models:
        ws2.merge_cells(start_row=1, start_column=c, end_row=1, end_column=c+1)
        grp(ws2, f"{col(c)}1", shorts[m])
        ws2.column_dimensions[col(c)].width   = 10
        ws2.column_dimensions[col(c+1)].width = 10
        c += 2
    hdr(ws2, "A2", "")
    c = 2
    for _ in models:
        hdr(ws2, f"{col(c)}2",   "V1 score")
        hdr(ws2, f"{col(c+1)}2", "V2 score")
        c += 2
    for row_i, pid in enumerate(papers, start=3):
        body(ws2, f"A{row_i}", pid, LEFT)
        c = 2
        for m in models:
            r = lookup.get((m, pid), {})
            body(ws2, f"{col(c)}{row_i}",   r.get("v1_alignment_score", ""))
            body(ws2, f"{col(c+1)}{row_i}", r.get("v2_alignment_score", ""))
            c += 2

    # ── FOGLIO 3: Score Comparison (categorie) ────────────────
    ws3 = wb.create_sheet("Score Comparison")
    cats = ["originality", "quality", "clarity", "significance"]
    ws3.column_dimensions["A"].width = 12

    # Riga 1: gruppi categoria
    hdr(ws3, "A1", "paper_id")
    c = 2
    for cat in cats:
        n_cols = 1 + len(models) * 2   # human + V1/V2 per ogni modello
        ws3.merge_cells(start_row=1, start_column=c, end_row=1, end_column=c+n_cols-1)
        grp(ws3, f"{col(c)}1", cat)
        for i in range(n_cols):
            ws3.column_dimensions[col(c+i)].width = 8
        c += n_cols
    # Riga 2: sub-header
    hdr(ws3, "A2", "")
    c = 2
    for cat in cats:
        hdr(ws3, f"{col(c)}2", "human")
        c += 1
        for m in models:
            hdr(ws3, f"{col(c)}2",   f"{shorts[m]}_V1")
            hdr(ws3, f"{col(c+1)}2", f"{shorts[m]}_V2")
            c += 2
    # Dati
    human_cat_map = {
        "originality": "human_originality",
        "quality":     "human_soundness",
        "clarity":     "human_clarity",
        "significance":"human_meaningful_comparison",
    }
    for row_i, pid in enumerate(papers, start=3):
        body(ws3, f"A{row_i}", pid, LEFT)
        c = 2
        for cat in cats:
            # Prendi human dal primo modello disponibile
            h_val = ""
            for m in models:
                r = lookup.get((m, pid), {})
                h_val = r.get(human_cat_map[cat], "")
                if h_val:
                    break
            body(ws3, f"{col(c)}{row_i}", h_val)
            c += 1
            for m in models:
                r = lookup.get((m, pid), {})
                v1_val = r.get(f"v1_{cat}", "") if cat != "originality" else r.get("v1_originality", "")
                v2_val = r.get(f"v2_{cat}", "") if cat != "originality" else ""
                body(ws3, f"{col(c)}{row_i}",   v1_val)
                body(ws3, f"{col(c+1)}{row_i}", v2_val)
                c += 2

    # ── FOGLIO 4: Numerical Scores ────────────────────────────
    ws4 = wb.create_sheet("Numerical Scores")
    ws4.column_dimensions["A"].width = 12
    ws4.column_dimensions["B"].width = 10
    hdr(ws4, "A1", "paper_id")
    hdr(ws4, "B1", "human_avg")
    c = 3
    for m in models:
        ws4.merge_cells(start_row=1, start_column=c, end_row=1, end_column=c+1)
        grp(ws4, f"{col(c)}1", shorts[m])
        ws4.column_dimensions[col(c)].width   = 10
        ws4.column_dimensions[col(c+1)].width = 10
        c += 2
    hdr(ws4, "A2", ""); hdr(ws4, "B2", "(1-10)")
    c = 3
    for _ in models:
        hdr(ws4, f"{col(c)}2",   "V1 (1-10)")
        hdr(ws4, f"{col(c+1)}2", "V2 (1-10)")
        c += 2
    for row_i, pid in enumerate(papers, start=3):
        body(ws4, f"A{row_i}", pid, LEFT)
        h_avg = ""
        for m in models:
            r = lookup.get((m, pid), {})
            if r.get("human_avg_score"):
                h_avg = r["human_avg_score"]
                break
        body(ws4, f"B{row_i}", h_avg)
        c = 3
        for m in models:
            r = lookup.get((m, pid), {})
            body(ws4, f"{col(c)}{row_i}",   r.get("v1_final_rating_1to10", ""))
            body(ws4, f"{col(c+1)}{row_i}", r.get("v2_final_rating_1to10", ""))
            c += 2

    wb.save(xlsx_path)


if __name__ == "__main__":
    main()