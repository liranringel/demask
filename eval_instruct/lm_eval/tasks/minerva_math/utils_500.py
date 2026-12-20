"""
KLASS-style evaluation utilities for MATH-500 dataset.
Based on: https://github.com/shkim0116/KLASS

This module provides robust answer parsing and comparison that matches
the KLASS paper's evaluation methodology.
"""
import logging
import re
import signal
import ast
import regex
from importlib.metadata import version
from typing import Dict, List, Optional

import datasets


eval_logger = logging.getLogger(__name__)


try:
    import antlr4
    import sympy
    from math_verify import parse, verify
    from sympy.parsing.latex import parse_latex

    assert version("antlr4-python3-runtime").startswith("4.11")
except (ModuleNotFoundError, AssertionError) as e:
    raise type(e)(
        "`sympy`, `math_verify` and `antlr4-python3-runtime==4.11` are required for generating translation task prompt templates. "
        "Please install the required packages via pip install lm-eval[math] or pip install -e .[math]"
    ) from e


def doc_to_text(doc: dict) -> str:
    """
    KLASS format: Just return the problem directly.
    The system message guides the output format.
    Use with --system_instruction and --apply_chat_template.
    """
    return doc["problem"]


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict) -> dict:
        out_doc = {
            "problem": doc["problem"],
            "solution": doc["solution"],
            "answer": normalize_final_answer(
                remove_boxed(last_boxed_only_string(doc["solution"]))
            ),
        }
        if getattr(doc, "few_shot", None) is not None:
            out_doc["few_shot"] = True
        return out_doc

    return dataset.map(_process_doc)


def list_fewshot_samples() -> list[dict]:
    """Empty for 0-shot KLASS-style evaluation."""
    return []


def process_results(doc: dict, results: List[str]) -> Dict[str, int]:
    """
    Process results using KLASS-style answer extraction and comparison.
    """
    candidates = results[0]
    question = doc["problem"]

    # ===== KLASS-STYLE: klass_match =====
    # Uses robust answer extraction from KLASS paper
    parsed_answer = extract_math_answer(question, candidates)
    parsed_label = extract_math_answer(question, doc["solution"])
    
    if compare_answers(question, parsed_label, parsed_answer):
        klassval = 1
    else:
        klassval = 0

    # ===== math_verify library (as backup) =====
    try:
        res = verify(parse(doc["answer"]), parse(candidates))
        mathval = 1 if res else 0
    except Exception:
        mathval = 0

    results = {
        "klass_match": klassval,
        "math_verify": mathval,
    }
    return results


# ============================================================================
# KLASS-STYLE ANSWER PARSING (from https://github.com/shkim0116/KLASS)
# ============================================================================

def _fix_fracs(string):
    """Fix shorthand fraction notation like \\frac12 -> \\frac{1}{2}"""
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def _fix_a_slash_b(string):
    """Convert a/b to \\frac{a}{b}"""
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        if "sqrt" not in a:
            a = int(a)
        if "sqrt" not in b:
            b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except:
        return string


def _fix_sqrt(string):
    """Fix shorthand sqrt notation like \\sqrt2 -> \\sqrt{2}"""
    _string = re.sub(r"\\sqrt(-?[0-9.a-zA-Z]+)", r"\\sqrt{\1}", string)
    _string = re.sub(r"\\sqrt\s+(\w+)$", r"\\sqrt{\1}", _string)
    return _string


def _fix_tan(string):
    """Fix shorthand tan notation"""
    _string = re.sub(r"\\tan(-?[0-9.a-zA-Z]+)", r"\\tan{\1}", string)
    _string = re.sub(r"\\tan\s+(\w+)$", r"\\tan{\1}", _string)
    return _string


def strip_string(string):
    """
    Comprehensive LaTeX string normalization (KLASS-style).
    """
    string = str(string).strip()
    # linebreaks
    string = string.replace("\n", "")

    # right "."
    string = string.rstrip(".")

    # remove inverse spaces
    string = string.replace("\\!", "")

    if string.startswith("\\text{") and string.endswith("}"):
        string = string.split("{", 1)[1][:-1]

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("cfrac", "frac")

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")

    # Remove unit: miles, dollars if after is not none
    _string = re.sub(r"\\text{.*?}$", "", string).strip()
    if _string != "" and _string != string:
        string = _string

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "").strip()
    string = string.replace("^\\circ", "").strip()

    string = regex.sub(r"\{(c|m)?m\}(\^(2|3))?", "", string).strip()
    string = regex.sub(r"p\.m\.$", "", string).strip()
    string = regex.sub(r"(\d)\s*t$", r"\1", string).strip()

    # remove dollar signs
    string = string.replace("\\$", "")
    string = string.replace("$", "")

    string = string.replace("x\\in", "")

    # remove percentage
    string = string.replace("\\%", "%")
    string = string.replace("\%", "%")

    # " 0." equivalent to " ." and "{0." equivalent to "{."
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")

    # cdot
    string = string.replace("\\cdot", "")

    # inf
    string = string.replace("infinity", "\\infty")
    if "\\infty" not in string:
        string = string.replace("inf", "\\infty")
    string = string.replace("+\\inity", "\\infty")

    # and 
    string = string.replace("\\mathbf", "")
    string = string.replace("\\mathrm", "")

    # use regex to remove \mbox{...}
    string = re.sub(r"\\mbox{.*?}", "", string)

    # quote
    string = string.replace("'", "")
    string = string.replace("\"", "")
    
    # i, j
    if "j" in string and "i" not in string:
        string = string.replace("j", "i")

    # replace a.000b where b is not number or b is end, with ab
    string = re.sub(r"(\d+)\.0+([^\d])", r"\1\2", string)
    string = re.sub(r"(\d+)\.0+$", r"\1", string)

    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    string = _fix_sqrt(string)
    string = _fix_tan(string)
    string = string.replace(" ", "")

    string = _fix_fracs(string)
    string = _fix_a_slash_b(string)

    string = regex.sub(r"(\\|,|\.)+$", "", string)

    return string


def extract_boxed_answers(text):
    """Extract all \\boxed{...} answers, handling nested braces."""
    answers = []
    for piece in text.split('boxed{')[1:]:
        n = 0
        for i in range(len(piece)):
            if piece[i] == '{':
                n += 1
            elif piece[i] == '}':
                n -= 1
                if n < 0:
                    if i + 1 < len(piece) and piece[i + 1] == '%':
                        answers.append(piece[: i + 1])
                    else:
                        answers.append(piece[:i])
                    break
    return answers


def parse_fraction(input_str):
    """
    Parses LaTeX fraction strings and evaluates them as float decimals.
    Returns None if parsing fails.
    """
    cleaned_str = input_str.replace("\\dfrac", "").replace("\\frac", "")
    
    is_negative = cleaned_str.startswith("-")
    
    if is_negative:
        cleaned_str = cleaned_str[1:]
    
    cleaned_str_lst = cleaned_str.strip("{}").split("}{")
    if len(cleaned_str_lst) != 2:
        return None
    else:
        numerator = cleaned_str_lst[0]
        denominator = cleaned_str_lst[1]
    if re.fullmatch(r"-?\d+", numerator):
        numerator = int(numerator)
    else:
        return None
    if re.fullmatch(r"-?\d+", denominator):
        denominator = int(denominator)
        if denominator == 0:
            return None
    else:
        return None
    
    result = numerator / denominator
    
    if is_negative:
        result = -result
    
    return str(float(result))


def handle_minor_cases(ans, in_the_form=False, separated_by_commas=False):
    """Handle various minor formatting cases in answers."""
    # get rid of "~~~ is"
    ans = ans.split('is')[-1].strip()

    # remove \( answer \)
    ans = re.sub(r'\\\((.*?)\\\)', r'\1', ans)

    # remove ** answer **
    ans = re.sub(r'\*\*(.*?)\*\*', r'\1', ans)

    # remove ** in front and back
    ans = ans.lstrip("**")
    ans = ans.rstrip("**")
    
    # Extract the last single alphabet inside parentheses (A), (B), etc.
    matches = re.findall(r'\(([A-Za-z])\)', ans)
    if matches:
        ans = matches[-1]

    # Split words and check if all except the last are alphabetic
    words = ans.split()
    if len(words) > 1 and all(re.match(r"^[A-Za-z']+$", word) for word in words[:-1]):
        ans = words[-1]
            
    # Get rid of units: if last element is alphabetic and second-last is not
    list_temp = ans.split()
    if len(list_temp) > 1:
        if list_temp[-1].isalpha():
            if re.search(r'\d', list_temp[-2]):
                ans = " ".join(list_temp[:-1])
            elif len(list_temp) > 2 and re.search(r'\d', list_temp[-3]):
                ans = " ".join(list_temp[:-2])

    # get rid of x=, y=
    if not in_the_form:
        ans = ans.split('=')[-1].strip()

    # get rid of commas except in interval notation
    if not separated_by_commas and not re.search(r'\(\d+,\d+\)', ans):
        pattern = r'-?\d{1,3}(?:,\d{3})*(?:\.\d+)?'
        ans = re.sub(pattern, lambda x: x.group().replace(",", ""), ans)

    # get rid of %
    ans = ans.rstrip("%")

    # get rid of °
    ans = ans.rstrip("°")

    # split " \\in "
    ans = ans.split(" \\in ")[-1].strip()

    # Remove trailing zeros from decimals
    if re.match(r'^-?\d+\.\d+$', ans):
        ans = ans.rstrip('0').rstrip('.')
    
    return ans


def extract_answer(pred_str, in_the_form=False, separated_by_commas=False, exhaust=False):
    """
    Extract answer(s) from model prediction string.
    Tries multiple strategies: boxed, "answer is", last numeric word.
    """
    pred = []

    if 'boxed' in pred_str:
        pred = extract_boxed_answers(pred_str)
    elif 'answer is' in pred_str.lower():
        # Case-insensitive matching for "answer is"
        temp = re.split(r'answer is', pred_str, flags=re.IGNORECASE)[-1].strip()
        # remove the rest of the words after the answer
        temp = temp.split('.\n')[0].strip()
        temp = temp.split('. ')[0].strip()
        if " or " in temp:
            pred = temp.split(" or ")
        else:
            pred = [temp]
    elif 'final answer' in pred_str.lower():
        # Also try "final answer:" pattern
        temp = re.split(r'final answer[:\s]+', pred_str, flags=re.IGNORECASE)[-1].strip()
        temp = temp.split('.\n')[0].strip()
        temp = temp.split('. ')[0].strip()
        pred = [temp]
    else: 
        # use the last word that has number
        words = pred_str.split()
        for word in reversed(words):
            if re.search(r'\d', word):
                pred.append(word)
                break

        if pred == []:
            pred.append(pred_str)

    # Process each predicted answer
    _pred = []
    for ans in pred:
        ans = ans.strip()
        ans = ans.lstrip(":")
        ans = ans.rstrip(".")
        ans = ans.rstrip("/")
        # remove $ signs
        ans = ans.replace("\\$", "")
        ans = ans.replace("$", "")

        # handle minor cases
        ans = handle_minor_cases(ans, in_the_form, separated_by_commas)
        ans = strip_string(ans)
        _pred.append(ans)

    if exhaust:
        return _pred
    else:
        return _pred[-1] if _pred else ""


def extract_math_answer(question, reasoning):
    """
    Extract mathematical answer from model reasoning, considering question type.
    Returns a list of possible answers.
    """
    answer = []
    
    # Handle cases where desired answer is multiple separated by commas
    in_the_form = 'in the form' in question
    
    if 'separated by commas' in question:
        for ans in extract_answer(reasoning, in_the_form=in_the_form, separated_by_commas=True, exhaust=True):
            ans = ans.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
            temp = [a.strip() for a in ans.split(",")]
            answer.append(temp)
            # handle fractions - add decimal equivalents
            num_temp = []
            frac_flag = False
            for a in temp:
                if 'frac' in a:
                    frac_a = parse_fraction(a)
                    if frac_a is not None:
                        num_temp.append(frac_a)
                        frac_flag = True
                    else:
                        num_temp.append(a)
                else:
                    num_temp.append(a)
            if frac_flag:
                answer.append(num_temp)
        return answer
    
    # Handle cases where desired answer is one (but could be multiple)
    else:
        for ans in extract_answer(reasoning, in_the_form=in_the_form, separated_by_commas=False, exhaust=True):
            if regex.search(r"\\text\{\s*and\s*\}", ans):
                temp = [a.strip() for a in regex.sub(r"\\text\{\s*and\s*\}", "[SEP]", ans).split("[SEP]")]
                for a in temp:
                    if 'frac' in a:
                        frac_a = parse_fraction(a)
                        if frac_a is not None:
                            temp.append(frac_a)
                answer.extend(temp)
            else:
                answer.append(ans.strip())
                # Also add decimal equivalent if it's a fraction
                if 'frac' in ans.strip():
                    frac_a = parse_fraction(ans.strip())
                    if frac_a is not None:
                        answer.append(frac_a)
        return list(set(answer))


def compare_answers(question, parsed_label, parsed_answer):
    """
    Compare parsed answers, handling various formats.
    Returns True if any answer matches any label.
    """
    # Convert string representations to lists if needed
    if isinstance(parsed_label, str):
        try:
            parsed_label = ast.literal_eval(parsed_label)
        except (ValueError, SyntaxError):
            parsed_label = [parsed_label]
    if isinstance(parsed_answer, str):
        try:
            parsed_answer = ast.literal_eval(parsed_answer)
        except (ValueError, SyntaxError):
            parsed_answer = [parsed_answer]
    
    # Ensure we have lists
    if not isinstance(parsed_label, list):
        parsed_label = [parsed_label]
    if not isinstance(parsed_answer, list):
        parsed_answer = [parsed_answer]
    
    if 'separated by commas' in question:
        # Convert each sublist to a frozen set for hashability
        answer_sets = set()
        for ans in parsed_answer:
            if isinstance(ans, list):
                answer_sets.add(frozenset(str(x) for x in ans))
            else:
                answer_sets.add(frozenset([str(ans)]))
        
        label_sets = set()
        for lab in parsed_label:
            if isinstance(lab, list):
                label_sets.add(frozenset(str(x) for x in lab))
            else:
                label_sets.add(frozenset([str(lab)]))
        
        return bool(answer_sets & label_sets)
    else:
        # Convert lists to sets for efficient membership testing
        answer_set = set(str(x) for x in parsed_answer)
        label_set = set(str(x) for x in parsed_label)
        return bool(answer_set & label_set)


# ============================================================================
# HELPER UTILITIES (shared with original minerva_math)
# ============================================================================

def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s: str) -> str:
    if s is None:
        return ""
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return s[len(left) : -1]


SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]
REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "ft",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]


def normalize_final_answer(final_answer: str) -> str:
    """
    Normalize a final answer to a quantitative reasoning question.
    Copied character for character from appendix D of Lewkowycz et al. (2022)
    """
    if final_answer is None:
        return ""
    
    final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Extract answer that is in LaTeX math, is bold,
    # is surrounded by a box, etc.
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    # Normalize shorthand TeX
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    # Normalize 100,000 -> 100000
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer
