def confidence_score(valid, invalid):
    total = len(valid) + len(invalid)
    if total == 0:
        return 1.0

    return len(valid) / total