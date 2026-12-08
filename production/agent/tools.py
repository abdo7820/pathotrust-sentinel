"""The copilot's tools. All are read-only and none exposes raw embeddings."""
from collections import Counter

import numpy as np


def _fn(name, description, **props):
    return dict(type="function", function=dict(
        name=name, description=description,
        parameters=dict(type="object", properties=props,
                        additionalProperties=False)))


_SAMPLE = dict(type="integer",
               description="Staged sample number (1-based). Use ONLY if the "
                           "user explicitly names a staged sample number. "
                           "Omit to assess the case currently open in the "
                           "interface.")


def tool_specs(case_open=False):
    """Tool specs offered to the model.

    When a case is open in the interface the case tools are offered WITHOUT
    the sample parameter, so the model cannot assess a staged sample by
    mistake when the user asks about the open case (observed live: the model
    passed sample=1 for an uploaded image and reported the staged sample's
    numbers as if they were the upload's). When no case is open the sample
    parameter stays, so staged samples can still be assessed.
    """
    case_props = {} if case_open else dict(sample=_SAMPLE)
    return [
        _fn("classify_case", "Predicted tissue class and probabilities.",
            **case_props),
        _fn("trust_assessment", "Trust Engine V3: decision, human-review "
            "flag, the 7 signals and the conformal set.", **case_props),
        _fn("similar_cases", "Nearest training embeddings of the case: "
            "their classes and cosine distances (no images or patient data "
            "exist).", **case_props),
        _fn("generate_report", "Write the structured case report. The user "
            "sees the full report; do not repeat it.", **case_props),
        _fn("analytics", "Counts and monitor status of predictions served "
            "by this server."),
        _fn("search_reports", "Search the project's validation reports. "
            "The query MUST be in English.",
            query=dict(type="string")),
    ]


# Default: no case open (kept for callers that do not know about the case).
TOOL_SPECS = tool_specs(False)


class ToolError(ValueError):
    pass


class Toolbox:
    """One per chat request; holds the case open in the interface."""

    def __init__(self, service, samples, index, analytics_fn, case=None):
        self.service = service
        self.samples = samples
        self.index = index
        self.analytics_fn = analytics_fn
        self.case = case  # dict(embedding=..., image_id=...,
                          # source="upload"|"sample") | None
        self._cache = {}

    def _case(self, sample):
        if sample is not None:
            i = int(sample) - 1
            if not 0 <= i < len(self.samples["image_ids"]):
                raise ToolError(
                    f"sample must be 1..{len(self.samples['image_ids'])}")
            return (self.samples["embeddings"][i].astype(float),
                    self.samples["image_ids"][i])
        if self.case is None:
            raise ToolError("no case is open; ask the user to pick or upload "
                            "one, or to give a sample number")
        return self.case["embedding"], self.case["image_id"]

    def _report(self, sample):
        x, image_id = self._case(sample)
        key = (sample, image_id)
        if key not in self._cache:
            self._cache[key] = self.service.predict_one(x, image_id=image_id)
        return self._cache[key]

    def classify_case(self, sample=None):
        r = self._report(sample)
        top = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])[:3]
        return dict(image_id=r["image_id"],
                    predicted_class=r["predicted_class"],
                    calibrated_confidence=round(r["calibrated_confidence"], 4),
                    top3={k: round(v, 4) for k, v in top})

    def trust_assessment(self, sample=None):
        r = self._report(sample)
        return dict(
            image_id=r["image_id"], predicted_class=r["predicted_class"],
            calibrated_confidence=round(r["calibrated_confidence"], 4),
            decision=r["decision"], human_review=r["human_review"],
            signals={k: dict(value=float(f"{v:.4g}"),
                             threshold=float(f"{r['signal_thresholds'][k]:.4g}"),
                             flagged=r["signal_flags"][k])
                     for k, v in r["signals"].items()},
            conformal_set=r["conformal"]["set"],
            conformal_alpha=r["conformal"]["alpha"])

    def similar_cases(self, sample=None):
        x, image_id = self._case(sample)
        dist, idx = self.service.knn.kneighbors(
            np.asarray(x, dtype=np.float32)[None])
        classes = [self.service.classes[int(self.service.y_train[i])]
                   for i in idx[0]]
        return dict(image_id=image_id, k=len(classes),
                    class_counts=dict(Counter(classes)),
                    neighbours=[dict(class_name=c, distance=round(float(d), 4))
                                for c, d in zip(classes, dist[0])])

    def generate_report(self, sample=None):
        a = self.trust_assessment(sample)
        n = self.similar_cases(sample)
        flagged = [k for k, v in a["signals"].items() if v["flagged"]]
        text = "\n".join([
            "# PathoTrust case report",
            "Research prototype. Not a medical device. Not for diagnosis.",
            "",
            f"- Case: {a['image_id']}",
            f"- Model: {self.service.model_id}",
            f"- Predicted class: {a['predicted_class']}",
            f"- Calibrated confidence: {a['calibrated_confidence']}",
            f"- Decision: {a['decision']}",
            f"- Human review required: {'yes' if a['human_review'] else 'no'}",
            f"- Flagged signals: {', '.join(flagged) or 'none'}",
            f"- Conformal set (alpha {a['conformal_alpha']}): "
            f"{', '.join(a['conformal_set'])}",
            f"- {n['k']} nearest training cases by class: "
            + ", ".join(f"{c} {v}" for c, v in n["class_counts"].items()),
        ])
        return dict(report_markdown=text)

    def analytics(self):
        return self.analytics_fn()

    def search_reports(self, query=""):
        return dict(results=self.index.search(str(query)))

    def run(self, name, args):
        if name not in {s["function"]["name"] for s in TOOL_SPECS}:
            return dict(error=f"unknown tool {name}")
        args = dict(args or {})
        if (self.case is not None
                and self.case.get("source") == "upload"
                and name in ("classify_case", "trust_assessment",
                             "similar_cases", "generate_report")):
            # The open case is an upload: it is the case under discussion.
            # Drop any stray sample number so a tool call can never be
            # redirected to a staged sample (observed live: sample=1 was
            # passed for an upload and the staged sample's numbers were
            # reported as the upload's). A case opened from a staged sample
            # keeps the explicit sample path.
            args.pop("sample", None)
        try:
            return getattr(self, name)(**args)
        except (ToolError, TypeError, ValueError) as exc:
            return dict(error=str(exc))
