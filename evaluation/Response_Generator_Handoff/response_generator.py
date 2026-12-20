"""Portable inference-only MNL and panel-MMNL SP response generators.

Both models use the frozen JATM-style interaction specification. For MMNL,
draw one private taste vector per respondent and keep it fixed over tasks.
No human survey data, personal paths, or training routines are required.
"""
from pathlib import Path
import json
import numpy as np

ALTERNATIVES = ("A", "B", "C", "NONE")
ATTRIBUTES = ("DNS_B", "DNS_A", "MSA_P", "MSA_F", "WIFI_B", "WIFI_H",
              "PERF_A", "PERF_F", "ENG_B", "ENG_F", "ENV_2", "ENV_3", "CTSA_A")
PERSON_FIELDS = ("GEN_Z", "GEND_F", "GEND_O", "GEND_PNO",
                 "EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6")
EDUCATION_FIELDS = ("EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6")
GENDER_FIELDS = ("GEND_F", "GEND_O", "GEND_PNO")
PAIRED_LEVELS = (("DNS_B", "DNS_A"), ("MSA_P", "MSA_F"),
                 ("WIFI_B", "WIFI_H"), ("PERF_A", "PERF_F"),
                 ("ENG_B", "ENG_F"), ("ENV_2", "ENV_3"))
FEATURES = ("ASC_A", "ASC_B", "ASC_C") + ATTRIBUTES + ("NONE_LAYOVER", "NONE_STOPOVER") + (
    "MSA_PxGENZ", "MSA_FxGENZ", "MSA_PxGENDf", "MSA_FxGENDf",
    "MSA_PxGENDunmapped", "MSA_FxGENDunmapped") + tuple(
    f"{attribute}x{education}" for education in EDUCATION_FIELDS for attribute in ("ENV_2", "ENV_3"))
RANDOM_FEATURES = ("NONE_ASC", "WIFI_H", "CTSA_A", "PERF_F", "MSA_F")


def _binary(value):
    return isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)) and value in (0, 1)


def _features(alternatives, context, person):
    if context not in ("transfer", "layover", "stopover"):
        raise ValueError("context must be transfer, layover, or stopover")
    if len(alternatives) != 4:
        raise ValueError("alternatives must be [A, B, C, NONE]")
    if not isinstance(person, dict) or any(k not in person or not _binary(person[k]) for k in PERSON_FIELDS):
        raise ValueError("person must have all nine binary fields; see README")
    if sum(person[k] for k in EDUCATION_FIELDS) > 1 or sum(person[k] for k in GENDER_FIELDS) > 1:
        raise ValueError("education and gender indicators must be mutually exclusive")
    for a in alternatives[:3]:
        if not isinstance(a, dict) or set(a) != set(ATTRIBUTES) or any(not _binary(a[k]) for k in ATTRIBUTES):
            raise ValueError("each airport requires exactly the 13 binary attributes")
        if any(a[u] + a[v] > 1 for u, v in PAIRED_LEVELS):
            raise ValueError("each airport may have at most one non-reference level per attribute")
    none = alternatives[3]
    if not isinstance(none, dict) or set(none) - set(ATTRIBUTES) or any(not _binary(v) or v != 0 for v in none.values()):
        raise ValueError("NONE must be {} or contain only zero-valued known attributes")

    x = np.zeros((4, len(FEATURES)), dtype=float)
    for k, a in enumerate(alternatives[:3]):
        x[k, k] = 1.0
        x[k, 3:16] = [a[name] for name in ATTRIBUTES]
        p, f = a["MSA_P"], a["MSA_F"]
        unmapped = int(bool(person["GEND_O"] or person["GEND_PNO"]))
        x[k, 18:24] = [p*person["GEN_Z"], f*person["GEN_Z"],
                       p*person["GEND_F"], f*person["GEND_F"], p*unmapped, f*unmapped]
        x[k, 24:] = [a[attribute]*person[education]
                     for education in EDUCATION_FIELDS for attribute in ("ENV_2", "ENV_3")]
    x[3, 16] = int(context == "layover")
    x[3, 17] = int(context == "stopover")
    return x


class ResponseGenerator:
    """An inference-only frozen MNL or MMNL response generator.

    The model files are resolved relative to this Python file. Pass a NumPy
    Generator explicitly for reproducibility. MMNL requires a taste vector
    sampled once per respondent, including the NONE random constant.
    """

    def __init__(self, mode):
        if mode not in ("mnl", "mmnl"):
            raise ValueError("mode must be 'mnl' or 'mmnl'")
        path = Path(__file__).resolve().parent / "models" / f"{mode}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["feature_names"] != list(FEATURES) or data["model"] != mode:
            raise ValueError("model feature order or type is incompatible")
        self.mode = mode
        self._beta = np.asarray(data["mean_coefficients"], dtype=float)
        if self._beta.shape != (len(FEATURES),) or not np.isfinite(self._beta).all():
            raise ValueError("invalid model mean coefficients")
        if mode == "mmnl":
            if data["random_features"] != list(RANDOM_FEATURES):
                raise ValueError("invalid random-effect order")
            self._sd = np.asarray(data["random_sd"], dtype=float)
            if self._sd.shape != (len(RANDOM_FEATURES),) or not np.isfinite(self._sd).all() or (self._sd < 0).any():
                raise ValueError("invalid random-effect standard deviations")

    def draw_person_taste(self, rng):
        """Return latent deviations for one MMNL person; reuse across tasks."""
        if self.mode != "mmnl":
            raise ValueError("MNL does not use a personal random-taste vector")
        return rng.normal(size=len(RANDOM_FEATURES)) * self._sd

    def probabilities(self, alternatives, context, person, taste=None):
        """Return A/B/C/NONE probabilities conditional on the given person."""
        x = _features(alternatives, context, person)
        utility = x @ self._beta
        if self.mode == "mmnl":
            t = np.asarray(taste, dtype=float) if taste is not None else np.array([])
            if t.shape != (len(RANDOM_FEATURES),) or not np.isfinite(t).all():
                raise ValueError("MMNL requires one finite five-component taste vector per respondent")
            for name, value in zip(RANDOM_FEATURES, t):
                if name == "NONE_ASC":
                    utility[3] += value
                else:
                    utility += x[:, FEATURES.index(name)] * value
        elif taste is not None:
            raise ValueError("MNL does not accept a taste vector")
        p = np.exp(utility - np.max(utility))
        return p / p.sum()

    def sample_response(self, alternatives, context, person, rng, taste=None):
        """Return (choice_label, probabilities); reuse MMNL taste over tasks."""
        p = self.probabilities(alternatives, context, person, taste)
        return ALTERNATIVES[int(rng.choice(len(ALTERNATIVES), p=p))], p
