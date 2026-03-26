import argparse
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was",
    "were", "has", "have", "had", "not", "but", "its", "into", "via",
    "can", "also", "all", "more", "than", "been", "which", "about",
    "they", "their", "when", "will", "after", "over", "each", "some",
    "https", "www", "com", "org", "net", "html", "http",
    "jpg", "png", "avif", "svg",
    "source", "published", "created",
    "content", "images", "sites",
    "title", "author", "tags",
}


def _tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


@dataclass
class SubjectModel:
    token_weights: Dict[str, float] = field(default_factory=dict)
    phrase_weights: Dict[str, float] = field(default_factory=dict)
    bias: float = -1.0


@dataclass
class TuningSuggestion:
    learning_rate: Optional[float] = None
    bias_delta: float = 0.0
    token_adjustments: Dict[str, float] = field(default_factory=dict)
    phrase_adjustments: Dict[str, float] = field(default_factory=dict)
    rationale: str = ""


def _load_dotenv(dotenv_path: str = ".env") -> None:
    env_file = Path(dotenv_path)
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _coerce_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return default
    return default


def _coerce_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


class LLMTuningAdvisor:
    """
    Blackbox/OpenAI-compatible tuning advisor that suggests bounded updates
    based on score explanations and feedback context.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: int = 30,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def suggest(self, context: Dict[str, object]) -> TuningSuggestion:
        system_prompt = (
            "You are a careful model tuning assistant for a deterministic relevance scorer. "
            "Return only JSON with keys: learning_rate, bias_delta, token_adjustments, "
            "phrase_adjustments, rationale. "
            "Rules: keep changes incremental; learning_rate in [0.01, 1.0]; "
            "bias_delta in [-0.5, 0.5]; each token/phrase adjustment in [-1.0, 1.0]."
        )
        user_payload = json.dumps(context, ensure_ascii=False)

        body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
        }

        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, ValueError):
            return TuningSuggestion(rationale="LLM call failed; fallback to no-op tuning suggestion.")

        try:
            payload = json.loads(raw)
            content = payload["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                return TuningSuggestion(rationale="LLM returned non-string content.")
            return self._parse_suggestion(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            return TuningSuggestion(rationale="Unable to parse LLM response; fallback to no-op suggestion.")

    def _parse_suggestion(self, content: str) -> TuningSuggestion:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return TuningSuggestion(rationale="Malformed suggestion JSON.")
            try:
                parsed = json.loads(content[start : end + 1])
            except json.JSONDecodeError:
                return TuningSuggestion(rationale="Malformed suggestion JSON after extraction.")

        learning_rate = parsed.get("learning_rate")
        if learning_rate is not None:
            learning_rate = _clamp(_coerce_float(learning_rate, default=0.3), 0.01, 1.0)

        bias_delta = _clamp(_coerce_float(parsed.get("bias_delta", 0.0), default=0.0), -0.5, 0.5)

        token_adjustments = {}
        for k, v in (parsed.get("token_adjustments", {}) or {}).items():
            if isinstance(k, str):
                token_adjustments[k.strip().lower()] = _clamp(_coerce_float(v, 0.0), -1.0, 1.0)

        phrase_adjustments = {}
        for k, v in (parsed.get("phrase_adjustments", {}) or {}).items():
            if isinstance(k, str):
                phrase_adjustments[k.strip().lower()] = _clamp(_coerce_float(v, 0.0), -1.0, 1.0)

        rationale = parsed.get("rationale", "")
        if not isinstance(rationale, str):
            rationale = ""

        return TuningSuggestion(
            learning_rate=learning_rate,
            bias_delta=bias_delta,
            token_adjustments=token_adjustments,
            phrase_adjustments=phrase_adjustments,
            rationale=rationale,
        )


class SubjectApplicabilityScorer:
    """
    Dependency-free relevance scorer with feedback updates.

    - score(article, subject) -> [0.0, 1.0]
    - submit_feedback(article, subject, is_relevant)
    - save()/load() to persist learned weights
    """

    def __init__(self, model_path: str = "scorer_state.json", learning_rate: float = 0.3):
        self.model_path = Path(model_path)
        self.learning_rate = learning_rate
        self.subject_models: Dict[str, SubjectModel] = {}
        self._load_if_exists()

    def _subject_key(self, subject: str) -> str:
        return subject.strip().lower()

    def _extract_subject_seed(self, subject: str) -> Tuple[List[str], List[str]]:
        tokens = [t for t in _tokenize(subject) if len(t) > 2]
        phrases = []
        split_phrases = [p.strip().lower() for p in re.split(r"[,;/]+", subject) if p.strip()]
        phrases.extend([p for p in split_phrases if " " in p and len(p) >= 4])
        unique_tokens = list(dict.fromkeys(tokens))
        unique_phrases = list(dict.fromkeys(phrases))
        return unique_tokens, unique_phrases

    def _get_or_create_model(self, subject: str) -> SubjectModel:
        key = self._subject_key(subject)
        if key not in self.subject_models:
            model = SubjectModel()
            tokens, phrases = self._extract_subject_seed(subject)
            for tok in tokens:
                model.token_weights.setdefault(tok, 1.0)
            for ph in phrases:
                model.phrase_weights.setdefault(ph, 1.5)
            self.subject_models[key] = model
        return self.subject_models[key]

    def _features(self, article: str, model: SubjectModel) -> Tuple[Dict[str, float], Dict[str, float], float]:
        article_lower = article.lower()
        article_tokens = _tokenize(article_lower)
        token_counts = Counter(article_tokens)

        total_terms = len(article_tokens) if article_tokens else 1

        token_features: Dict[str, float] = {}
        for token in model.token_weights.keys():
            tf = token_counts.get(token, 0)
            if tf > 0:
                token_features[token] = (1.0 + math.log1p(tf)) / total_terms

        phrase_features: Dict[str, float] = {}
        for phrase in model.phrase_weights.keys():
            count = article_lower.count(phrase)
            if count > 0:
                phrase_features[phrase] = (1.0 + math.log1p(count)) / total_terms
        positive_token_matches = sum(1 for t in token_features if model.token_weights.get(t, 0.0) > 0)
        positive_phrase_matches = sum(1 for p in phrase_features if model.phrase_weights.get(p, 0.0) > 0)
        positive_model_tokens = sum(1 for w in model.token_weights.values() if w > 0)
        positive_model_phrases = sum(1 for w in model.phrase_weights.values() if w > 0)
        coverage = (positive_token_matches + positive_phrase_matches) / max(1, positive_model_tokens + positive_model_phrases)
        density = sum(token_features.values()) / total_terms
        meta_feature = 2.0 * coverage + density

        return token_features, phrase_features, meta_feature

    def score(self, article: str, subject: str) -> float:
        model = self._get_or_create_model(subject)
        token_features, phrase_features, meta_feature = self._features(article, model)

        raw = model.bias + meta_feature
        for token, feat_val in token_features.items():
            raw += model.token_weights.get(token, 0.0) * feat_val
        for phrase, feat_val in phrase_features.items():
            raw += model.phrase_weights.get(phrase, 0.0) * feat_val

        return max(0.0, min(1.0, _sigmoid(raw)))

    def explain_score(self, article: str, subject: str) -> Dict[str, object]:
        """
        Returns a detailed breakdown of how the score was computed.
        """
        model = self._get_or_create_model(subject)
        token_features, phrase_features, meta_feature = self._features(article, model)

        token_details = []
        phrase_details = []

        raw = model.bias + meta_feature

        for token, feat_val in token_features.items():
            weight = model.token_weights.get(token, 0.0)
            contribution = weight * feat_val
            raw += contribution
            token_details.append(
                {
                    "token": token,
                    "weight": weight,
                    "feature_value": feat_val,
                    "contribution": contribution,
                }
            )

        for phrase, feat_val in phrase_features.items():
            weight = model.phrase_weights.get(phrase, 0.0)
            contribution = weight * feat_val
            raw += contribution
            phrase_details.append(
                {
                    "phrase": phrase,
                    "weight": weight,
                    "feature_value": feat_val,
                    "contribution": contribution,
                }
            )

        token_details.sort(key=lambda x: x["contribution"], reverse=True)
        phrase_details.sort(key=lambda x: x["contribution"], reverse=True)

        score = max(0.0, min(1.0, _sigmoid(raw)))
        return {
            "subject": subject,
            "raw_score": raw,
            "score": score,
            "bias": model.bias,
            "meta_feature": meta_feature,
            "token_details": token_details,
            "phrase_details": phrase_details,
        }

    def submit_feedback(self, article: str, subject: str, is_relevant: bool) -> float:
        """
        Online update:
        target=1 for relevant, 0 for not relevant
        error = target - prediction
        weight += lr * error * feature
        """
        model = self._get_or_create_model(subject)

        # expand vocabulary with salient article tokens for positive feedback
        article_tokens = [t for t in _tokenize(article) if len(t) > 2]
        if is_relevant:
            top_candidates = [
            t for t, c in Counter(article_tokens).most_common(50)
            if c >= 2 and t not in _STOP_WORDS
        ]
            for tok in top_candidates:
                model.token_weights.setdefault(tok, 0.2)

        pred = self.score(article, subject)
        target = 1.0 if is_relevant else 0.0
        error = target - pred

        token_features, phrase_features, meta_feature = self._features(article, model)

        model.bias += self.learning_rate * error * meta_feature

        for token, feat_val in token_features.items():
            model.token_weights[token] = model.token_weights.get(token, 0.0) + self.learning_rate * error * feat_val

        for phrase, feat_val in phrase_features.items():
            model.phrase_weights[phrase] = (
                model.phrase_weights.get(phrase, 0.0) + self.learning_rate * error * feat_val
            )

        decay = 0.005
        for k in list(model.token_weights.keys()):
            model.token_weights[k] = max(-3.0, min(5.0, model.token_weights[k] * (1 - decay)))
        for k in list(model.phrase_weights.keys()):
            model.phrase_weights[k] = max(-3.0, min(6.0, model.phrase_weights[k] * (1 - decay)))

        self.save()
        return self.score(article, subject)

    def tune_from_feedback_with_llm(
        self,
        article: str,
        subject: str,
        is_relevant: bool,
        advisor: LLMTuningAdvisor,
        eval_summary: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        model = self._get_or_create_model(subject)
        before_explain = self.explain_score(article, subject)

        context: Dict[str, object] = {
            "subject": subject,
            "is_relevant": is_relevant,
            "current_learning_rate": self.learning_rate,
            "score_explanation": before_explain,
            "guardrails": {
                "learning_rate": [0.01, 1.0],
                "bias_delta": [-0.5, 0.5],
                "token_adjustments": [-1.0, 1.0],
                "phrase_adjustments": [-1.0, 1.0],
            },
        }
        if eval_summary is not None:
            context["evaluation_summary"] = eval_summary

        suggestion = advisor.suggest(context)

        if suggestion.learning_rate is not None:
            self.learning_rate = _clamp(float(suggestion.learning_rate), 0.01, 1.0)

        model.bias = _clamp(model.bias + suggestion.bias_delta, -5.0, 5.0)

        for token, delta in suggestion.token_adjustments.items():
            current = model.token_weights.get(token, 0.0)
            model.token_weights[token] = _clamp(current + delta, -3.0, 5.0)

        for phrase, delta in suggestion.phrase_adjustments.items():
            current = model.phrase_weights.get(phrase, 0.0)
            model.phrase_weights[phrase] = _clamp(current + delta, -3.0, 6.0)

        updated_score = self.submit_feedback(article, subject, is_relevant=is_relevant)

        return {
            "suggestion": {
                "learning_rate": suggestion.learning_rate,
                "bias_delta": suggestion.bias_delta,
                "token_adjustments": suggestion.token_adjustments,
                "phrase_adjustments": suggestion.phrase_adjustments,
                "rationale": suggestion.rationale,
            },
            "updated_score": updated_score,
            "applied_learning_rate": self.learning_rate,
        }

    def evaluate(self, eval_items: List[Dict[str, object]], threshold: float = 0.5) -> Dict[str, object]:
        """
        Score all items in eval_items and return precision, recall, F1,
        and details on false positives and false negatives.

        Each eval item must have: file (str), subject (str), relevant (bool).
        """
        tp = fp = fn = tn = 0
        false_positives: List[Dict[str, object]] = []
        false_negatives: List[Dict[str, object]] = []

        for item in eval_items:
            article_text = Path(str(item["file"])).read_text(encoding="utf-8")
            subject = str(item["subject"])
            expected = bool(item["relevant"])

            score = self.score(article_text, subject)
            predicted = score >= threshold

            if expected and predicted:
                tp += 1
            elif not expected and not predicted:
                tn += 1
            else:
                explanation = self.explain_score(article_text, subject)
                top_tokens = [d["token"] for d in explanation["token_details"][:5]]
                detail: Dict[str, object] = {
                    "file": str(item["file"]),
                    "score": round(score, 6),
                    "top_tokens": top_tokens,
                }
                if not expected and predicted:
                    fp += 1
                    false_positives.append(detail)
                else:
                    fn += 1
                    false_negatives.append(detail)

        total_predicted_positive = tp + fp
        total_actual_positive = tp + fn
        precision = tp / total_predicted_positive if total_predicted_positive > 0 else 0.0
        recall = tp / total_actual_positive if total_actual_positive > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "threshold": threshold,
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives_count": fp,
            "false_negatives_count": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }

    def save(self) -> None:
        payload = {}
        for subject, model in self.subject_models.items():
            payload[subject] = {
                "token_weights": model.token_weights,
                "phrase_weights": model.phrase_weights,
                "bias": model.bias,
            }
        self.model_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_if_exists(self) -> None:
        if not self.model_path.exists():
            return
        data = json.loads(self.model_path.read_text(encoding="utf-8"))
        for subject, model_data in data.items():
            self.subject_models[subject] = SubjectModel(
                token_weights=dict(model_data.get("token_weights", {})),
                phrase_weights=dict(model_data.get("phrase_weights", {})),
                bias=float(model_data.get("bias", -1.0)),
            )


def demo() -> None:
    scorer = SubjectApplicabilityScorer()

    subject = "machine learning, neural networks"
    article = """
    This article covers optimization methods for deep neural networks,
    including gradient descent variants, regularization, and model evaluation.
    """

    before = scorer.score(article, subject)
    print(f"Initial score: {before:.3f}")

    after_positive = scorer.submit_feedback(article, subject, is_relevant=True)
    print(f"Score after positive feedback: {after_positive:.3f}")

    unrelated = "This piece discusses soil pH levels and irrigation strategies for tomato farming."
    unrelated_score = scorer.score(unrelated, subject)
    print(f"Unrelated score: {unrelated_score:.3f}")

    after_negative = scorer.submit_feedback(unrelated, subject, is_relevant=False)
    print(f"Unrelated score after negative feedback: {after_negative:.3f}")


def _print_explanation(explanation: Dict[str, object], top_n: int = 15) -> None:
    print(f"Subject: {explanation['subject']}")
    print(f"Bias: {explanation['bias']:.6f}")
    print(f"Meta feature: {explanation['meta_feature']:.6f}")
    print(f"Raw score: {explanation['raw_score']:.6f}")
    print(f"Final score (sigmoid): {explanation['score']:.6f}")

    token_details = explanation["token_details"]
    phrase_details = explanation["phrase_details"]

    print("\nTop token contributions:")
    if token_details:
        for item in token_details[:top_n]:
            print(
                f"  token='{item['token']}' "
                f"weight={item['weight']:.4f} "
                f"feature={item['feature_value']:.4f} "
                f"contribution={item['contribution']:.4f}"
            )
    else:
        print("  (none)")

    print("\nTop phrase contributions:")
    if phrase_details:
        for item in phrase_details[:top_n]:
            print(
                f"  phrase='{item['phrase']}' "
                f"weight={item['weight']:.4f} "
                f"feature={item['feature_value']:.4f} "
                f"contribution={item['contribution']:.4f}"
            )
    else:
        print("  (none)")


def _print_evaluation(result: Dict[str, object]) -> None:
    print(f"Threshold:        {result['threshold']}")
    print(f"True positives:   {result['true_positives']}")
    print(f"True negatives:   {result['true_negatives']}")
    print(f"False positives:  {result['false_positives_count']}")
    print(f"False negatives:  {result['false_negatives_count']}")
    print(f"Precision:        {result['precision']:.4f}")
    print(f"Recall:           {result['recall']:.4f}")
    print(f"F1:               {result['f1']:.4f}")

    fps = result["false_positives"]
    if fps:
        print("\nFalse positives (scored relevant, should be irrelevant):")
        for item in fps:
            print(f"  {item['file']}  score={item['score']}  top_tokens={item['top_tokens']}")

    fns = result["false_negatives"]
    if fns:
        print("\nFalse negatives (scored irrelevant, should be relevant):")
        for item in fns:
            print(f"  {item['file']}  score={item['score']}  top_tokens={item['top_tokens']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Subject applicability scorer")
    parser.add_argument("--subject", type=str, help="Subject to score against")
    parser.add_argument("--article-file", type=str, help="Path to markdown/text article file")
    parser.add_argument("--model-path", type=str, default=None, help="Path to persisted model JSON")
    parser.add_argument("--explain", action="store_true", help="Print feature-level contribution breakdown")
    parser.add_argument(
        "--feedback",
        choices=["relevant", "irrelevant"],
        help="Optional feedback to update model after scoring",
    )
    parser.add_argument(
        "--tune-with-llm",
        action="store_true",
        help="Use LLM to suggest bounded parameter updates before feedback update",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Model name for tuning advisor",
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
        help="Base URL for Blackbox/OpenAI-compatible API",
    )
    parser.add_argument(
        "--llm-api-key-env",
        type=str,
        default="BLACKBOX_API_KEY",
        help="Environment variable name that stores API key",
    )
    parser.add_argument(
        "--dotenv-path",
        type=str,
        default=".env",
        help="Optional .env file path for local API key loading",
    )
    parser.add_argument(
        "--evaluate",
        type=str,
        default=None,
        metavar="EVAL_SET",
        help="Path to eval set JSON; runs evaluation and prints metrics",
    )
    parser.add_argument(
        "--eval-set",
        type=str,
        default=None,
        metavar="EVAL_SET",
        help="Path to eval set JSON to include as context in LLM tuning calls",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for evaluation (default: 0.5)",
    )
    args = parser.parse_args()

    _load_dotenv(args.dotenv_path)

    env_model_path = os.environ.get("SCORER_MODEL_PATH", "scorer_state.json")
    resolved_model_path = args.model_path if args.model_path else env_model_path

    env_lr = _coerce_float(os.environ.get("SCORER_LEARNING_RATE"), default=0.3)
    resolved_learning_rate = _clamp(env_lr, 0.01, 1.0)

    # Evaluate-only mode: no subject/article-file required
    if args.evaluate and not args.subject and not args.article_file:
        eval_items = json.loads(Path(args.evaluate).read_text(encoding="utf-8"))
        scorer = SubjectApplicabilityScorer(model_path=resolved_model_path, learning_rate=resolved_learning_rate)
        result = scorer.evaluate(eval_items, threshold=args.threshold)
        _print_evaluation(result)
        return

    if not args.subject and not args.article_file and not args.explain and not args.feedback:
        demo()
        return

    if not args.subject or not args.article_file:
        raise SystemExit("When using CLI mode, both --subject and --article-file are required.")

    article_text = Path(args.article_file).read_text(encoding="utf-8")
    scorer = SubjectApplicabilityScorer(model_path=resolved_model_path, learning_rate=resolved_learning_rate)

    score = scorer.score(article_text, args.subject)
    print(f"Score: {score:.6f}")

    if args.explain:
        explanation = scorer.explain_score(article_text, args.subject)
        _print_explanation(explanation)

    if args.evaluate:
        eval_items = json.loads(Path(args.evaluate).read_text(encoding="utf-8"))
        eval_result = scorer.evaluate(eval_items, threshold=args.threshold)
        print("\nEvaluation:")
        _print_evaluation(eval_result)

    if args.feedback:
        is_relevant = args.feedback == "relevant"
        if args.tune_with_llm:
            api_key = os.environ.get(args.llm_api_key_env)
            if not api_key:
                raise SystemExit(
                    f"--tune-with-llm was set but API key env '{args.llm_api_key_env}' is missing."
                )
            llm_model = args.llm_model or os.environ.get("BLACKBOX_MODEL", "gpt-4o-mini")
            llm_base_url = args.llm_base_url or os.environ.get("BLACKBOX_BASE_URL", "https://api.openai.com/v1")
            llm_timeout = _coerce_int(os.environ.get("BLACKBOX_TIMEOUT_SECONDS"), default=30)
            llm_timeout = max(1, llm_timeout)

            advisor = LLMTuningAdvisor(
                api_key=api_key,
                model=llm_model,
                base_url=llm_base_url,
                timeout_seconds=llm_timeout,
            )

            eval_summary: Optional[Dict[str, object]] = None
            eval_set_path = args.eval_set or args.evaluate
            if eval_set_path:
                eval_items = json.loads(Path(eval_set_path).read_text(encoding="utf-8"))
                eval_summary = scorer.evaluate(eval_items, threshold=args.threshold)

            result = scorer.tune_from_feedback_with_llm(
                article=article_text,
                subject=args.subject,
                is_relevant=is_relevant,
                advisor=advisor,
                eval_summary=eval_summary,
            )
            print("LLM tuning suggestion:")
            print(json.dumps(result["suggestion"], indent=2))
            print(f"Updated score after LLM-assisted feedback ({args.feedback}): {result['updated_score']:.6f}")
            print(f"Applied learning rate: {result['applied_learning_rate']:.6f}")
        else:
            updated_score = scorer.submit_feedback(article_text, args.subject, is_relevant=is_relevant)
            print(f"Updated score after feedback ({args.feedback}): {updated_score:.6f}")


if __name__ == "__main__":
    main()
