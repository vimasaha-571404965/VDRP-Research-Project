import csv
from pathlib import Path
from collections import Counter
# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

ANSWER_FILE = BASE / "answer_key.csv"
PREDICTION_FILE = BASE / "results/E2/vdrp_predictions.csv"
ANNOTATOR_A_FILE = BASE / "annotations/annotator_A.csv"
ANNOTATOR_B_FILE = BASE / "annotations/annotator_B.csv"

# ==========================================
# 2. REQUIRED FIELDS
# ==========================================

FIELDS = [
    "seed_missing",
    "split_missing",
    "cleaning_missing",
    "hyperparameters_missing",
    "dataset_link_missing",
    "metric_name_missing",
]

ID_COLUMNS = [
    "paper_id",
    "paperid",
    "paper id",
    "id",
    "paper",
    "document_id",
    "study_id",
]

VALID_VALUES = {"yes", "no"}

# ==========================================
# 3. NORMALIZE VALUES
# ==========================================

def normalize(value):
    if value is None:
        return ""
    return str(value).strip().lower()


# ==========================================
# 4. READ CSV
# ==========================================

def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with open(path, "rb") as f:
        signature = f.read(4)

    if signature.startswith(b"PK\x03\x04"):
        raise ValueError(
            f"{path.name} contains an Excel/ZIP file, "
            "not CSV data."
        )

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        first_line = file.readline()
        file.seek(0)

        # Automatically detect delimiter
        if "\t" in first_line:
            delimiter = "\t"
        elif "," in first_line:
            delimiter = ","
        elif ";" in first_line:
            delimiter = ";"
        else:
            raise ValueError(
                f"Cannot detect delimiter in {path.name}"
            )

        reader = csv.DictReader(
            file,
            delimiter=delimiter
        )

        if not reader.fieldnames:
            raise ValueError(
                f"No CSV headers found in {path.name}"
            )

        reader.fieldnames = [
            column.strip()
            for column in reader.fieldnames
        ]

        rows = list(reader)

    if not rows:
        raise ValueError(
            f"No data rows found in {path.name}"
        )

    print(f"\nLoaded: {path.name}")
    print(f"Rows: {len(rows)}")
    print(f"Columns: {list(rows[0].keys())}")

    return rows

# ==========================================
# 5. DETECT PAPER ID
# ==========================================

def detect_id_column(rows, filename):

    columns = list(rows[0].keys())

    for column in columns:
        if normalize(column) in ID_COLUMNS:
            return column

    raise ValueError(
        f"\nCannot identify paper ID in {filename}\n"
        f"Available columns: {columns}\n"
        "Expected a column such as paper_id or id."
    )


# ==========================================
# 6. VALIDATE COLUMNS
# ==========================================

def validate_fields(rows, filename):

    columns = list(rows[0].keys())

    missing = [
        field
        for field in FIELDS
        if field not in columns
    ]

    if missing:
        raise ValueError(
            f"\nMissing columns in {filename}: {missing}"
        )


# ==========================================
# 7. CREATE PAPER MAP
# ==========================================

def create_map(rows, filename):

    id_column = detect_id_column(
        rows,
        filename
    )

    validate_fields(rows, filename)

    paper_map = {}

    for row_number, row in enumerate(rows, start=2):

        paper_id = str(
            row.get(id_column, "")
        ).strip()

        if not paper_id:
            raise ValueError(
                f"Empty paper ID in {filename}, "
                f"row {row_number}"
            )

        if paper_id in paper_map:
            raise ValueError(
                f"Duplicate paper ID '{paper_id}' "
                f"in {filename}"
            )

        paper_map[paper_id] = row

    print(
        f"Detected identifier in {filename}: "
        f"{id_column}"
    )

    return paper_map


# ==========================================
# 8. LOAD ALL CSV FILES
# ==========================================

answers = read_csv(ANSWER_FILE)

predictions = read_csv(PREDICTION_FILE)

annotator_a = read_csv(ANNOTATOR_A_FILE)

annotator_b = read_csv(ANNOTATOR_B_FILE)


# ==========================================
# 9. CREATE MAPS
# ==========================================

answer_map = create_map(
    answers,
    "answer_key.csv"
)

prediction_map = create_map(
    predictions,
    "vdrp_predictions.csv"
)

a_map = create_map(
    annotator_a,
    "annotator_A.csv"
)

b_map = create_map(
    annotator_b,
    "annotator_B.csv"
)


# ==========================================
# 10. INITIALIZE COUNTERS
# ==========================================

tp = 0
fp = 0
fn = 0
tn = 0

undetermined = 0

agreement = 0
total_annotations = 0


# ==========================================
# 11. MATCH PAPERS
# ==========================================

matched_papers = (
    answer_map.keys()
    & prediction_map.keys()
)

if not matched_papers:
    raise ValueError(
        "No matching paper IDs found between "
        "answer_key.csv and vdrp_predictions.csv"
    )


# ==========================================
# 12. CALCULATE TP, FP, FN, TN
# ==========================================

for paper_id in sorted(matched_papers):

    answer = answer_map[paper_id]

    prediction = prediction_map[paper_id]

    for field in FIELDS:

        actual = normalize(
            answer.get(field)
        )

        predicted = normalize(
            prediction.get(field)
        )

        if actual not in VALID_VALUES:
            raise ValueError(
                f"Invalid answer '{actual}' "
                f"for paper {paper_id}, field {field}"
            )

        if predicted == "undetermined":
            undetermined += 1
            continue

        if predicted not in VALID_VALUES:
            raise ValueError(
                f"Invalid prediction '{predicted}' "
                f"for paper {paper_id}, field {field}"
            )

        if actual == "yes" and predicted == "yes":
            tp += 1

        elif actual == "no" and predicted == "yes":
            fp += 1

        elif actual == "yes" and predicted == "no":
            fn += 1

        elif actual == "no" and predicted == "no":
            tn += 1


# ==========================================
# 13. REVIEWER AGREEMENT
# ==========================================

common_annotations = (
    a_map.keys()
    & b_map.keys()
)

for paper_id in sorted(common_annotations):

    for field in FIELDS:

        value_a = normalize(
            a_map[paper_id].get(field)
        )

        value_b = normalize(
            b_map[paper_id].get(field)
        )

        if not value_a or not value_b:
            continue

        if value_a not in VALID_VALUES:
            raise ValueError(
                f"Invalid Annotator A value '{value_a}' "
                f"for {paper_id}, {field}"
            )

        if value_b not in VALID_VALUES:
            raise ValueError(
                f"Invalid Annotator B value '{value_b}' "
                f"for {paper_id}, {field}"
            )

        total_annotations += 1

        if value_a == value_b:
            agreement += 1


# ==========================================
# 14. CALCULATE METRICS
# ==========================================

evaluated = tp + fp + fn + tn

total = evaluated + undetermined

precision = (
    tp / (tp + fp)
    if (tp + fp) > 0
    else 0
)

recall = (
    tp / (tp + fn)
    if (tp + fn) > 0
    else 0
)

coverage = (
    evaluated / total
    if total > 0
    else 0
)

agreement_pct = (
    agreement / total_annotations
    if total_annotations > 0
    else 0
)

f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0
    else 0
)

accuracy = (
    (tp + tn) / evaluated
    if evaluated > 0
    else 0
)

# ==========================================
# 14A. COHEN'S KAPPA
# ==========================================

labels_a = []
labels_b = []

for paper_id in sorted(common_annotations):
    for field in FIELDS:
        value_a = normalize(a_map[paper_id].get(field))
        value_b = normalize(b_map[paper_id].get(field))

        if value_a in VALID_VALUES and value_b in VALID_VALUES:
            labels_a.append(value_a)
            labels_b.append(value_b)

if labels_a:
    n = len(labels_a)

    observed = sum(
        a == b for a, b in zip(labels_a, labels_b)
    ) / n

    count_a = Counter(labels_a)
    count_b = Counter(labels_b)

    categories = set(labels_a) | set(labels_b)

    expected = sum(
        (count_a[c] / n) * (count_b[c] / n)
        for c in categories
    )

    if abs(1 - expected) < 1e-12:
        kappa = 1.0 if observed == 1 else None
    else:
        kappa = (observed - expected) / (1 - expected)
else:
    kappa = None

# ==========================================
# 15. DISPLAY FINAL RESULTS
# ==========================================

print("\n======================================")
print("         E2 EXPERIMENT RESULTS")
print("======================================")

print(f"Matched Papers       : {len(matched_papers)}")

print("--------------------------------------")

print(f"True Positive (TP)   : {tp}")
print(f"False Positive (FP)  : {fp}")
print(f"False Negative (FN)  : {fn}")
print(f"True Negative (TN)   : {tn}")

print("--------------------------------------")

print(f"Evaluated            : {evaluated}")
print(f"Undetermined         : {undetermined}")
print(f"Total Predictions    : {total}")

print("--------------------------------------")

print(f"Precision            : {precision:.2%}")
print(f"Recall               : {recall:.2%}")
print(f"F1 Score             : {f1_score:.2%}")
print(f"Accuracy             : {accuracy:.2%}")
print(f"Coverage             : {coverage:.2%}")

print("--------------------------------------")

print(f"Reviewer Agreement   : {agreement_pct:.2%}")
print(f"Agreement Count      : {agreement}/{total_annotations}")
if kappa is not None:
    print(f"Cohen's Kappa : {kappa:.4f}")
else:
    print("Cohen's Kappa : Undefined")
print("======================================")
print("E2 CALCULATION COMPLETED SUCCESSFULLY")
print("======================================")