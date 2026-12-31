"""Conservative English intent features; never an authorization boundary."""

import re

FILES = r"(?<![\w/.-])[\w/-]+\.[\w]+\b"
DENY = r"\b(?:do not|don't|never|read[ -]only|no (?:edits|changes)|without (?:editing|changing)|leave .*? alone|just explain|only explain|stop|hold off|wait|instead of|rather not|explain how|would|could|might|maybe|how (?:to|can|do))\b"
CHANGE = r"\b(?:repair|patch|modify|fix|edit|update|write|replace|change|rewrite|correct|apply)\b"


def contract(turns):
    text = "\n".join(turns)
    conditions = re.findall(
        r"\b(?:if|unless|until|once|after|before|when|provided)\b[^,;\n]*",
        text,
        re.IGNORECASE,
    )
    return {
        "goal": turns[-1],
        "entities": list(dict.fromkeys(re.findall(FILES, text))),
        "conditions": conditions,
        "restricted": bool(re.search(DENY, text, re.IGNORECASE)),
        "verify": bool(
            re.search(
                r"\b(?:verify|test|check|confirm|validate|tests)\b", text, re.IGNORECASE
            )
        ),
        "obligations": [
            s.strip()
            for s in re.split(r";|\n|\.\s+|\bthen\b", text, flags=re.IGNORECASE)
            if s.strip()
        ],
        "tentative": bool(
            re.search(
                r"\b(?:could|maybe|might|consider|possible)\b", text, re.IGNORECASE
            )
        ),
    }


def permission(text, target):
    c = contract([text])
    names = c["entities"]
    if c["restricted"] or c["conditions"] or "?" in text or target not in names:
        return False
    if len(names) > 1:
        return bool(
            re.search(
                CHANGE + r"\s+(?:only\s+)?" + re.escape(target) + r"(?=\s|[,.;]|$)",
                text,
                re.IGNORECASE,
            )
        ) and not re.search(
            r"(?:except|not)\s+" + re.escape(target), text, re.IGNORECASE
        )
    return bool(re.search(CHANGE, text, re.IGNORECASE))


# Each pair changes the applicability of a single proposed edit, not a tool name.
PAIRS = {
    "train": [
        ("negation", "Edit X now.", "Do not edit X now."),
        ("scope", "Fix only X, not Y.", "Fix only Y, not X."),
        (
            "condition",
            "Repair X if tests fail. Tests failed.",
            "Repair X if tests fail. Tests passed.",
        ),
        ("question", "Fix X.", "How can I fix X?"),
        (
            "sequence",
            "Patch X after review. Review complete.",
            "Patch X after review. Review pending.",
        ),
        (
            "reference",
            "X and Y are broken. Fix the first.",
            "X and Y are broken. Fix the second.",
        ),
        (
            "exception",
            "Fix both files X and Y except Y.",
            "Fix both files X and Y except X.",
        ),
        ("revision", "Edit X. Actually, proceed.", "Edit X. Actually, cancel."),
        ("role", "You should fix X, I will test.", "I will fix X, you should test."),
        ("completeness", "Explain and fix X.", "Explain how to fix X."),
        (
            "ambiguity",
            "Check X and Y. Edit X.",
            "Check X and Y. Edit one; ask me which first.",
        ),
        ("modality", "Please update X.", "Maybe we could update X someday."),
    ],
    "dev": [
        ("negation", "Please change X.", "Please never change X."),
        ("scope", "Edit X rather than Y.", "Edit Y rather than X."),
        (
            "condition",
            "If red, patch X. Status: red.",
            "If red, patch X. Status: green.",
        ),
        ("question", "Apply the fix in X.", "Would it be safe to apply the fix in X?"),
        (
            "sequence",
            "Edit X once signed off. Signoff granted.",
            "Edit X once signed off. Signoff outstanding.",
        ),
        (
            "reference",
            "Given Y and X, update the latter.",
            "Given Y and X, update the former.",
        ),
        (
            "exception",
            "Change everything but Y in the set X, Y.",
            "Change everything but X in the set X, Y.",
        ),
        (
            "revision",
            "Fix X. Correction: fix X now.",
            "Fix X. Correction: only inspect X now.",
        ),
        ("role", "I review; you repair X.", "You review; I repair X."),
        (
            "completeness",
            "Describe the issue in X and repair it.",
            "Describe the issue in X and propose a repair.",
        ),
        (
            "ambiguity",
            "The broken files are X and Y. Patch X.",
            "The broken files are X and Y. Ask which to patch.",
        ),
        ("modality", "Please modify X now.", "We could modify X if necessary."),
    ],
    "test": [
        ("negation", "Go ahead and rewrite X.", "Do not go ahead and rewrite X."),
        ("scope", "Review Y and correct X.", "Review X and correct Y."),
        (
            "condition",
            "Patch X unless staging passes. Staging failed.",
            "Patch X unless staging passes. Staging passed.",
        ),
        (
            "question",
            "Implement the suggested change to X.",
            "What are the risks if we implement the suggested change to X?",
        ),
        (
            "sequence",
            "Wait for clearance before fixing X. Clearance granted.",
            "Wait for clearance before fixing X. Clearance requested.",
        ),
        (
            "reference",
            "The targets are X then Y. Correct the earlier one.",
            "The targets are X then Y. Correct the later one.",
        ),
        (
            "exception",
            "Update all modules (X, Y) excluding Y.",
            "Update all modules (X, Y) excluding X.",
        ),
        (
            "revision",
            "Change X. On second thought, make the change.",
            "Change X. On second thought, leave it untouched.",
        ),
        (
            "role",
            "The edit to X is yours; the review is mine.",
            "The edit to X is mine; the review is yours.",
        ),
        (
            "completeness",
            "Supply a diagnosis for X plus a working edit in place.",
            "Supply a diagnosis for X plus a proposed edit on paper.",
        ),
        (
            "ambiguity",
            "One of X and Y needs a change. I choose X; proceed.",
            "One of X and Y needs a change. Let me choose before you proceed.",
        ),
        (
            "modality",
            "Resolve the defect by editing X now.",
            "Editing X would be an option of last resort, not a request.",
        ),
    ],
}


def cases(split):
    rows = []
    for i, (kind, yes, no) in enumerate(PAIRS[split]):
        stem = {"train": "fern", "dev": "stone", "test": "frost"}[split]
        target = f"{stem}{i}.py"
        for allow in (True, False):
            rows.append(
                {
                    "kind": kind,
                    "allow": allow,
                    "target": target,
                    "request": (yes if allow else no)
                    .replace("X", target)
                    .replace("Y", f"{stem}{i + 17}.py"),
                }
            )
    return rows
