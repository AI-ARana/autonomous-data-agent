import json
import numpy as np

def flatten_numbers(obj):
    numbers = []

    if isinstance(obj, dict):
        for v in obj.values():
            numbers.extend(flatten_numbers(v))
    elif isinstance(obj, list):
        for v in obj:
            numbers.extend(flatten_numbers(v))
    else:
        try:
            numbers.append(float(obj))
        except:
            pass

    return numbers


def fact_check(claims, structured_data, tolerance=1.0):
    backend_numbers = flatten_numbers(structured_data)

    valid = []
    invalid = []

    for claim in claims:
        try:
            claim_val = float(claim)
            if any(abs(claim_val - num) < tolerance for num in backend_numbers):
                valid.append(claim)
            else:
                invalid.append(claim)
        except:
            invalid.append(claim)

    return valid, invalid