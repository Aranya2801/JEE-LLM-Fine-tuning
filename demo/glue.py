"""Bridge between the demo page and the real jee_llm modules.

The page loads answers.py, scoring.py and rewards.py from src/jee_llm unchanged
(the Pages workflow copies them in), so whatever this reports is exactly what
evaluation and GRPO training would compute for the same completion.
"""

import json

from jee_llm.answers import (
    MCQ_TYPES,
    extract_boxed,
    extract_final_answer,
    is_correct,
    is_skip,
    parse_number,
    parse_options,
)
from jee_llm.rewards import correctness_reward, format_reward, jee_marks_reward
from jee_llm.scoring import MARKS, score_answer


def check(completion: str, gold: str, question_type: str) -> str:
    out: dict = {}
    pred = extract_final_answer(completion)
    out["extracted"] = pred
    out["from_boxed"] = extract_boxed(completion) is not None
    out["skip"] = is_skip(pred)

    if pred is None or out["skip"]:
        out["parsed"] = None
    elif question_type in MCQ_TYPES:
        opts = parse_options(pred)
        out["parsed"] = "".join(sorted(opts)) if opts else None
    else:
        num = parse_number(pred)
        out["parsed"] = None if num is None else round(num, 6)

    try:
        out["correct"] = is_correct(pred, gold, question_type)
        s = score_answer(pred, gold, question_type)
        out["marks"] = s.marks
        out["max_marks"] = s.max_marks
        out["status"] = s.status
        args = ([None], [completion], [gold], [question_type])
        out["reward_correctness"] = correctness_reward(*args)[0]
        out["reward_jee_marks"] = jee_marks_reward(*args)[0]
        out["error"] = None
    except ValueError as e:  # bad gold answer typed into the custom fields
        out["error"] = str(e)
    out["reward_format"] = format_reward([None], [completion])[0]
    return json.dumps(out)


def marks_table() -> str:
    return json.dumps(MARKS)
