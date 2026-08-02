"""
Synthetic medical-report corpus generator.

Produces CORPUS_NUM_DOCS (150-300) fully synthetic documents that *look like*
real clinical documentation (patient visit notes, lab summaries, discharge
summaries) but contain no real patient data whatsoever -- every name, ID,
date, and value is generated from templates with a fixed random seed so the
corpus (and therefore the hand-labeled eval set) is 100% reproducible.

Run:
    python data/generate_corpus.py

Writes:
    data/corpus/<DOC_ID>.txt      -- one file per document
    data/corpus/manifest.jsonl    -- one JSON metadata record per line
"""

import json
import random
import sys
from pathlib import Path

# Allow running as a script (python data/generate_corpus.py) or as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery",
    "Quinn", "Reese", "Skyler", "Rowan", "Emerson", "Dakota", "Hayden",
    "Elliot", "Finley", "Sawyer", "Blake", "Charlie",
]
LAST_NAMES = [
    "Nordin", "Berg", "Lindqvist", "Karlsson", "Svensson", "Johansson",
    "Andersen", "Holt", "Fischer", "Novak", "Petrov", "Ricci", "Suzuki",
    "Okafor", "Patel", "Silva", "Muller", "Kowalski", "Dubois", "Hansen",
]
PHYSICIANS = [
    "Dr. E. Malmquist", "Dr. R. Chen", "Dr. A. Osei", "Dr. L. Ferrante",
    "Dr. S. Kowalczyk", "Dr. M. Haddad", "Dr. T. Lindgren", "Dr. N. Bianchi",
]
CLINICS = [
    "Northgate Family Clinic", "Riverside Internal Medicine",
    "Lakeview Community Health Center", "St. Ambrose Outpatient Clinic",
    "Harborview Primary Care", "Meridian Medical Group",
]

# Each diagnosis maps to plausible medications and symptoms so generated text
# stays internally consistent (useful for retrieval/eval keyword matching).
DIAGNOSIS_PROFILES = {
    "Type 2 Diabetes Mellitus": {
        "symptoms": ["increased thirst", "frequent urination", "fatigue", "blurred vision"],
        "medications": ["Metformin 500mg twice daily", "Metformin 1000mg twice daily", "Glipizide 5mg daily"],
        "labs": [("HbA1c", "7.8%"), ("Fasting glucose", "156 mg/dL"), ("HbA1c", "8.4%")],
    },
    "Hypertension": {
        "symptoms": ["headache", "dizziness", "occasional chest tightness"],
        "medications": ["Lisinopril 10mg daily", "Amlodipine 5mg daily", "Losartan 50mg daily"],
        "labs": [("Blood pressure", "148/92 mmHg"), ("Blood pressure", "152/94 mmHg")],
    },
    "Acute Bronchitis": {
        "symptoms": ["persistent cough", "mild fever", "chest discomfort", "fatigue"],
        "medications": ["Dextromethorphan as needed", "Azithromycin 500mg day 1 then 250mg days 2-5"],
        "labs": [("SpO2", "97%"), ("WBC count", "9.8 x10^9/L")],
    },
    "Community-Acquired Pneumonia": {
        "symptoms": ["productive cough", "fever", "shortness of breath", "pleuritic chest pain"],
        "medications": ["Amoxicillin-clavulanate 875mg twice daily", "Azithromycin 500mg daily"],
        "labs": [("Chest X-ray", "right lower lobe consolidation"), ("WBC count", "13.2 x10^9/L")],
    },
    "Osteoarthritis": {
        "symptoms": ["joint stiffness", "knee pain on exertion", "reduced range of motion"],
        "medications": ["Acetaminophen 650mg as needed", "Naproxen 250mg twice daily"],
        "labs": [("Knee X-ray", "joint space narrowing, osteophytes")],
    },
    "Major Depressive Disorder": {
        "symptoms": ["low mood", "anhedonia", "poor sleep", "low energy"],
        "medications": ["Sertraline 50mg daily", "Escitalopram 10mg daily"],
        "labs": [("PHQ-9 score", "16 (moderately severe)"), ("PHQ-9 score", "12 (moderate)")],
    },
    "Chronic Kidney Disease Stage 3": {
        "symptoms": ["fatigue", "mild ankle swelling", "decreased appetite"],
        "medications": ["Lisinopril 20mg daily", "Sodium bicarbonate 650mg twice daily"],
        "labs": [("eGFR", "42 mL/min/1.73m2"), ("Creatinine", "1.7 mg/dL")],
    },
    "Migraine": {
        "symptoms": ["throbbing unilateral headache", "photophobia", "nausea"],
        "medications": ["Sumatriptan 50mg as needed", "Propranolol 40mg daily (prophylaxis)"],
        "labs": [("Neurological exam", "non-focal")],
    },
    "Atrial Fibrillation": {
        "symptoms": ["palpitations", "irregular heartbeat", "mild dyspnea on exertion"],
        "medications": ["Apixaban 5mg twice daily", "Metoprolol succinate 50mg daily"],
        "labs": [("ECG", "irregularly irregular rhythm, no P waves"), ("INR", "not applicable (DOAC)")],
    },
    "Hypothyroidism": {
        "symptoms": ["fatigue", "cold intolerance", "weight gain", "dry skin"],
        "medications": ["Levothyroxine 75mcg daily", "Levothyroxine 100mcg daily"],
        "labs": [("TSH", "8.9 mIU/L"), ("Free T4", "0.7 ng/dL")],
    },
    "Asthma": {
        "symptoms": ["wheezing", "shortness of breath", "chest tightness", "nighttime cough"],
        "medications": ["Albuterol inhaler as needed", "Fluticasone/salmeterol inhaler twice daily"],
        "labs": [("Spirometry", "FEV1/FVC 68%, reversible with bronchodilator")],
    },
    "Gastroesophageal Reflux Disease": {
        "symptoms": ["heartburn", "regurgitation", "epigastric discomfort"],
        "medications": ["Omeprazole 20mg daily", "Famotidine 20mg twice daily"],
        "labs": [("Upper endoscopy", "mild esophagitis")],
    },
    "Iron Deficiency Anemia": {
        "symptoms": ["fatigue", "pallor", "shortness of breath on exertion"],
        "medications": ["Ferrous sulfate 325mg daily"],
        "labs": [("Hemoglobin", "9.8 g/dL"), ("Ferritin", "8 ng/mL")],
    },
    "Urinary Tract Infection": {
        "symptoms": ["dysuria", "urinary frequency", "suprapubic discomfort"],
        "medications": ["Nitrofurantoin 100mg twice daily", "Trimethoprim-sulfamethoxazole DS twice daily"],
        "labs": [("Urinalysis", "positive leukocyte esterase and nitrites")],
    },
    "Seasonal Allergic Rhinitis": {
        "symptoms": ["nasal congestion", "sneezing", "itchy watery eyes"],
        "medications": ["Cetirizine 10mg daily", "Fluticasone nasal spray daily"],
        "labs": [("Allergy panel", "elevated IgE to seasonal pollens")],
    },
}

DIAGNOSES = list(DIAGNOSIS_PROFILES.keys())
DOC_TYPES = ["visit_note", "lab_summary", "discharge_summary"]


def _rand_date(rng: random.Random) -> str:
    year = rng.choice([2023, 2024])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return f"{year:04d}-{month:02d}-{day:02d}"


def _make_patient(rng: random.Random, idx: int) -> dict:
    return {
        "patient_id": f"PT-{1000 + idx}",
        "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
        "age": rng.randint(19, 87),
        "sex": rng.choice(["female", "male"]),
    }


def _render_visit_note(patient, diagnosis, profile, date, physician, clinic, rng) -> str:
    symptoms = ", ".join(rng.sample(profile["symptoms"], k=min(2, len(profile["symptoms"]))))
    meds = rng.choice(profile["medications"])
    return (
        f"PATIENT VISIT NOTE\n"
        f"Clinic: {clinic}\n"
        f"Date: {date}\n"
        f"Patient: {patient['name']} (ID: {patient['patient_id']}), "
        f"{patient['age']}-year-old {patient['sex']}\n"
        f"Attending physician: {physician}\n\n"
        f"Chief complaint: {symptoms}.\n\n"
        f"Assessment: Patient presents with symptoms consistent with {diagnosis}. "
        f"Physical exam findings are consistent with prior history. "
        f"No acute distress noted at time of visit.\n\n"
        f"Plan: Diagnosis of {diagnosis} confirmed/continued. "
        f"Prescribed {meds}. "
        f"Patient advised to follow up in 4-6 weeks and to seek urgent care if symptoms worsen.\n"
    )


def _render_lab_summary(patient, diagnosis, profile, date, physician, clinic, rng) -> str:
    lab_name, lab_value = rng.choice(profile["labs"])
    return (
        f"LABORATORY SUMMARY REPORT\n"
        f"Clinic: {clinic}\n"
        f"Date collected: {date}\n"
        f"Patient: {patient['name']} (ID: {patient['patient_id']}), "
        f"{patient['age']}-year-old {patient['sex']}\n"
        f"Ordering physician: {physician}\n\n"
        f"Relevant clinical context: evaluation for {diagnosis}.\n\n"
        f"Result: {lab_name}: {lab_value}.\n\n"
        f"Interpretation: Result is consistent with a diagnosis of {diagnosis}. "
        f"Recommend clinical correlation and follow-up testing as indicated.\n"
    )


def _render_discharge_summary(patient, diagnosis, profile, date, physician, clinic, rng) -> str:
    symptoms = ", ".join(rng.sample(profile["symptoms"], k=min(2, len(profile["symptoms"]))))
    meds = rng.choice(profile["medications"])
    return (
        f"DISCHARGE SUMMARY\n"
        f"Facility: {clinic}\n"
        f"Admission/visit date: {date}\n"
        f"Patient: {patient['name']} (ID: {patient['patient_id']}), "
        f"{patient['age']}-year-old {patient['sex']}\n"
        f"Discharging physician: {physician}\n\n"
        f"Reason for visit: {symptoms}.\n\n"
        f"Final diagnosis: {diagnosis}.\n\n"
        f"Hospital/clinic course: Patient was evaluated and treated for {diagnosis}. "
        f"Condition improved with treatment and patient was discharged in stable condition.\n\n"
        f"Discharge medications: {meds}.\n\n"
        f"Follow-up instructions: Follow up with primary care physician within 1-2 weeks. "
        f"Return immediately if symptoms recur or worsen.\n"
    )


RENDERERS = {
    "visit_note": _render_visit_note,
    "lab_summary": _render_lab_summary,
    "discharge_summary": _render_discharge_summary,
}


def generate_corpus(num_docs: int = None, seed: int = None, out_dir: Path = None):
    num_docs = num_docs or config.CORPUS_NUM_DOCS
    seed = seed if seed is not None else config.CORPUS_SEED
    out_dir = out_dir or config.CORPUS_DIR

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_records = []

    for i in range(num_docs):
        doc_id = f"DOC-{i:04d}"
        doc_type = DOC_TYPES[i % len(DOC_TYPES)]
        diagnosis = rng.choice(DIAGNOSES)
        profile = DIAGNOSIS_PROFILES[diagnosis]
        patient = _make_patient(rng, i)
        date = _rand_date(rng)
        physician = rng.choice(PHYSICIANS)
        clinic = rng.choice(CLINICS)

        text = RENDERERS[doc_type](patient, diagnosis, profile, date, physician, clinic, rng)

        (out_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")

        manifest_records.append({
            "doc_id": doc_id,
            "doc_type": doc_type,
            "diagnosis": diagnosis,
            "patient_id": patient["patient_id"],
            "patient_age": patient["age"],
            "patient_sex": patient["sex"],
            "date": date,
            "physician": physician,
            "clinic": clinic,
            "filename": f"{doc_id}.txt",
        })

    manifest_path = out_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in manifest_records:
            f.write(json.dumps(rec) + "\n")

    return manifest_records


if __name__ == "__main__":
    records = generate_corpus()
    print(f"Generated {len(records)} synthetic documents in {config.CORPUS_DIR}")
    print(f"Manifest written to {config.CORPUS_DIR / 'manifest.jsonl'}")
