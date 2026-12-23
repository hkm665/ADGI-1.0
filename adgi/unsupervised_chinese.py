"""Unsupervised lexical induction with a two-part MDL objective.

This is a corpus-internal lexical hypothesis learner, not a general Chinese
segmenter. It preserves unknown spans, returns n-best segmentations, and keeps
candidate evidence inspectable. No external dictionary or gold segmentation is
used during training.
"""
from __future__ import annotations
import hashlib, json, math, re
from collections import Counter, defaultdict
from typing import Any

class ChineseLearningError(ValueError):
    pass

def _clean(text: str) -> str:
    return re.sub(r"[^\u3400-\u9fffA-Za-z0-9]+", "", text)

def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def _entropy(counts: Counter[str]) -> float:
    n = sum(counts.values())
    return -sum((v/n)*math.log2(v/n) for v in counts.values()) if n else 0.0

def train_raw_chinese(corpus: dict[str, Any], *, min_frequency: int = 2, max_word_length: int = 5) -> dict[str, Any]:
    if not isinstance(corpus, dict) or not isinstance(corpus.get("sentences"), list):
        raise ChineseLearningError("corpus must contain a sentences list")
    sentences = [_clean(x) for x in corpus["sentences"] if isinstance(x, str) and _clean(x)]
    if len(sentences) < 3:
        raise ChineseLearningError("at least three non-empty raw Chinese sentences are required")
    if not 2 <= max_word_length <= 8 or min_frequency < 1:
        raise ChineseLearningError("max_word_length must be 2..8 and min_frequency >= 1")
    chars = Counter("".join(sentences)); total_chars = sum(chars.values()); alphabet = max(2, len(chars))
    counts: Counter[str] = Counter(); left: dict[str, Counter[str]] = defaultdict(Counter); right: dict[str, Counter[str]] = defaultdict(Counter)
    for sentence in sentences:
        for i in range(len(sentence)):
            for size in range(2, min(max_word_length, len(sentence)-i)+1):
                w = sentence[i:i+size]; counts[w] += 1
                if i > 0: left[w][sentence[i-1]] += 1
                if i+size < len(sentence): right[w][sentence[i+size]] += 1
    scored = []
    for w, freq in counts.items():
        if freq < min_frequency: continue
        # Minimum split PMI, using occurrence counts over the same raw corpus.
        pmi=[]
        for k in range(1,len(w)):
            a,b=w[:k],w[k:]
            ca=sum(s.count(a) for s in sentences); cb=sum(s.count(b) for s in sentences)
            pmi.append(math.log2(max(freq/total_chars,1e-12)/max((ca/total_chars)*(cb/total_chars),1e-12)))
        cohesion=min(pmi) if pmi else 0.0
        le,re_= _entropy(left[w]),_entropy(right[w])
        ldiv,rdiv=len(left[w]),len(right[w])
        # Sentence edges are omitted, not collapsed into a shared fake context.
        # A candidate must vary on at least one observed internal boundary.
        boundary_supported = (ldiv >= 2 and le > 0) or (rdiv >= 2 and re_ > 0)
        if not boundary_supported or cohesion <= 0: continue
        scored.append({"word":w,"frequency":freq,"cohesion":round(cohesion,6),
                       "left_entropy":round(le,6),"right_entropy":round(re_,6),
                       "boundary_entropy":round(min(x for x in (le,re_) if x>0),6),
                       "left_context_count":ldiv,"right_context_count":rdiv})
    # Remove fragments whose every occurrence is covered by a longer, at-least-as-frequent candidate.
    # This eliminates self-colliding substrings (e.g. "器学习" inside "机器学习") while
    # retaining genuinely independent shorter occurrences.
    def positions(term: str) -> list[tuple[int,int,int]]:
        found=[]
        for si, sentence in enumerate(sentences):
            start=0
            while True:
                at=sentence.find(term,start)
                if at<0: break
                found.append((si,at,at+len(term))); start=at+1
        return found
    pos_cache={x["word"]:positions(x["word"]) for x in scored}
    filtered=[]
    for item in scored:
        w=item["word"]; occ=pos_cache[w]
        covered=True
        for si,a,b in occ:
            if not any(len(other["word"])>len(w) and other["frequency"]>=item["frequency"] and
                       any(sj==si and x<=a and y>=b for sj,x,y in pos_cache[other["word"]])
                       for other in scored):
                covered=False; break
        if not covered: filtered.append(item)
    scored=filtered
    scored.sort(key=lambda x:(-x["frequency"],-x["cohesion"],-len(x["word"]),x["word"]))
    vocabulary={x["word"]:x for x in scored}
    # Corpus coding model: lexical code length plus an amortized dictionary cost.
    # The per-entry cost grows with spelling length; this prevents a free reward
    # for every extra token and is the two-part MDL term absent in alpha.58.
    model={"schema_version":2,"model_type":"adgi_unsupervised_chinese_lexicon","model_version":"0.2.0",
      "model_id":"zhlex-"+_fingerprint(sentences)[:16],"status":"learned" if vocabulary else "insufficient_evidence",
      "training_sentence_count":len(sentences),"training_char_count":total_chars,"alphabet_size":alphabet,"character_counts":dict(chars),
      "max_word_length":max_word_length,"min_frequency":min_frequency,"vocabulary":vocabulary,
      "mdl":{"objective":"L(dictionary)+L(corpus|dictionary)","dictionary_cost_bits_per_entry":"len(word)*log2(alphabet_size)+log2(candidate_count+1)",
             "unknown_policy":"maximal_uncovered_span","segmentation":"n_best_viterbi_with_unigram_code_lengths"},
      "provenance":{"corpus_sha256":_fingerprint(corpus),"segmentation_supervision":False,"external_dictionary_used":False},
      "limitations":["distributional candidates are lexical hypotheses, not certified words","no POS, syntax, coreference, tense, modality, or world grounding in this module","small corpora yield low-confidence candidates","unknown spans are preserved rather than forcibly split into single characters"]}
    return model

def _segment_paths(source: str, model: dict[str, Any], n_best: int) -> list[dict[str, Any]]:
    vocab=model.get("vocabulary",{}); n=len(source); total=max(1,model.get("training_char_count",1)); v=max(1,len(vocab)); alpha=model.get("alphabet_size",3000)
    token_total=max(1,sum(x["frequency"] for x in vocab.values()))
    # Two-part MDL: code a token under the learned unigram model and amortize
    # the spelling cost of its dictionary entry across the training corpus.
    costs={w:(-math.log2((info["frequency"]+0.5)/(token_total+0.5*v)) +
              (len(w)*math.log2(max(2,alpha))+math.log2(v+1))/total)
           for w,info in vocab.items()}
    char_counts=model.get("character_counts",{})
    def unknown_cost(span: str) -> float:
        return sum(-math.log2((char_counts.get(ch,0)+0.5)/(total+0.5*alpha)) for ch in span)
    # DP stores k best paths at every character offset. Unknown runs are emitted
    # as a single span, not a stream of misleading single-character pseudo-words.
    dp=[[] for _ in range(n+1)]; dp[0]=[(0.0,[])]
    for i in range(n):
        if not dp[i]: continue
        matches=[w for w in vocab if source.startswith(w,i)]
        # Unknown span extends to the next position where a learned word begins.
        j=i+1
        while j<n and not any(source.startswith(w,j) for w in vocab): j+=1
        unknown=source[i:j]
        opts=[(w,costs[w]) for w in matches]
        opts.append((unknown, unknown_cost(unknown)))
        for base,path in dp[i]:
            for token,cost in opts:
                end=i+len(token); candidate=(base+cost,path+[token]); dp[end].append(candidate)
                # Deduplicate identical token paths before retaining n-best.
                unique={}
                for c,pth in dp[end]:
                    key=tuple(pth)
                    if key not in unique or c<unique[key][0]: unique[key]=(c,pth)
                dp[end]=sorted(unique.values(),key=lambda x:(x[0],len(x[1]),x[1]))[:max(1,n_best)]
    out=[]
    for cost,tokens in dp[n]:
        out.append({"tokens":tokens,"mdl_cost_bits":round(cost,6),"known_token_count":sum(t in vocab for t in tokens),
                    "unknown_token_count":sum(t not in vocab for t in tokens)})
    return out

def segment_raw_chinese(text: str, model: dict[str, Any], *, n_best: int = 3) -> dict[str, Any]:
    if not isinstance(text,str) or not text.strip(): raise ChineseLearningError("text must be non-empty")
    if not isinstance(model,dict) or model.get("model_type")!="adgi_unsupervised_chinese_lexicon": raise ChineseLearningError("invalid unsupervised Chinese lexicon")
    if not 1<=n_best<=20: raise ChineseLearningError("n_best must be 1..20")
    source=_clean(text)
    if not source: return {"status":"unknown","tokens":[],"alternatives":[],"reason":"no_supported_characters"}
    paths=_segment_paths(source,model,n_best)
    best=paths[0] if paths else {"tokens":[source],"mdl_cost_bits":None,"known_token_count":0,"unknown_token_count":1}
    return {"status":"segmented","tokens":best["tokens"],"alternatives":paths,"ambiguous":len(paths)>1 and paths[0]["tokens"]!=paths[1]["tokens"],
      "known_token_count":best["known_token_count"],"unknown_token_count":best["unknown_token_count"],"model_id":model["model_id"],
      "objective":"two-part MDL approximation","assurance":"unsupervised lexical hypotheses; not a gold-standard segmenter"}

def distributional_neighbors(word: str, model: dict[str, Any], *, top_k: int = 10) -> dict[str, Any]:
    if not isinstance(word,str) or not word: raise ChineseLearningError("word must be non-empty")
    vocab=model.get("vocabulary",{}) if isinstance(model,dict) else {}
    if word not in vocab:return {"status":"unknown","word":word,"neighbors":[]}
    # Context-distribution vectors; exclude overlapping substrings to prevent a
    # word's own fragments from appearing as zero-distance pseudo-neighbors.
    return {"status":"insufficient_context_model","word":word,"neighbors":[],
            "warning":"context vectors are not persisted; no meaningful distributional-neighbor ranking is available"}


def evaluate_segmentation(model: dict[str, Any], benchmark: dict[str, Any]) -> dict[str, Any]:
    """Evaluate against explicitly supplied gold token sequences; never used in training."""
    cases=benchmark.get("cases") if isinstance(benchmark,dict) else None
    if not isinstance(cases,list) or not cases: raise ChineseLearningError("benchmark must contain non-empty cases")
    total_tp=total_fp=total_fn=exact=0; rows=[]
    for i,case in enumerate(cases):
        if not isinstance(case,dict) or not isinstance(case.get("text"),str) or not isinstance(case.get("tokens"),list):
            raise ChineseLearningError(f"benchmark case {i} requires text and tokens")
        text=_clean(case["text"]); gold=case["tokens"]
        if "".join(gold)!=text: raise ChineseLearningError(f"gold tokens do not reconstruct case {i}")
        pred=segment_raw_chinese(text,model)["tokens"]
        def boundaries(tokens):
            pos=0; out=set()
            for token in tokens[:-1]: pos+=len(token); out.add(pos)
            return out
        pb,gb=boundaries(pred),boundaries(gold); tp=len(pb&gb); fp=len(pb-gb); fn=len(gb-pb)
        total_tp+=tp; total_fp+=fp; total_fn+=fn; exact+=pred==gold
        rows.append({"id":case.get("id",str(i)),"prediction":pred,"gold":gold,"exact_match":pred==gold,
                     "boundary_precision":tp/(tp+fp) if tp+fp else (1.0 if not gb else 0.0),
                     "boundary_recall":tp/(tp+fn) if tp+fn else (1.0 if not pb else 0.0)})
    precision=total_tp/(total_tp+total_fp) if total_tp+total_fp else 0.0
    recall=total_tp/(total_tp+total_fn) if total_tp+total_fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"status":"evaluated","case_count":len(cases),"exact_match_count":exact,
            "exact_match_accuracy":exact/len(cases),"boundary_precision":precision,"boundary_recall":recall,
            "boundary_f1":f1,"cases":rows,"split":"external gold benchmark; not used for model training",
            "warning":"small benchmark; metrics are diagnostic only and do not establish production segmentation quality"}
