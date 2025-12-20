from flask import Flask, request, jsonify
from flask_cors import CORS
import gc
import json
import re
import joblib
import pandas as pd
import numpy as np
import os
import psutil
from pathlib import Path
import threading

def start_memory_monitor(interval=0.1):
    process = psutil.Process(os.getpid())
    peak = [0]
    stop_event = threading.Event()

    def monitor():
        while not stop_event.is_set():
            memory_mb = process.memory_info().rss / (1024 * 1024)
            peak[0] = max(peak[0], memory_mb)
            stop_event.wait(interval)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

    def stop():
        stop_event.set()
        thread.join(timeout=1)
        current_mb = process.memory_info().rss / (1024 * 1024)
        peak[0] = max(peak[0], current_mb)
        return peak[0]

    return stop


def mem(label):
    mb = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    print(f"[MEM] {label}: {mb:.0f} MB", flush=True)

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from agents.affordability_agent import assess_affordability
from agents.valuation_agent import assess_valuation

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# Reject dossiers where stated price / financing figures drift too far apart.
PRICE_CONSISTENCY_TOLERANCE = 0.02  # 2%
TRAIL_MAX_CHARS = 2000

# AL-Core / Firestore snake_case (matches ML pipeline via valuation_agent mapping).
PROPERTY_REQUIRED_FIELDS = [
    'property_type',
    'county',
    'ber_rating',
    'number_of_bedrooms',
    'number_of_bathrooms',
    'property_size',
    'area_grouped',
]


def _model_input_df(data: dict) -> pd.DataFrame:
    """Random Forest pipeline expects training-time column names."""
    return pd.DataFrame([{
        'Property Type': data['property_type'],
        'County': data['county'],
        'BER Rating': data['ber_rating'],
        'Number of Bedrooms': data['number_of_bedrooms'],
        'Number of Bathrooms': data['number_of_bathrooms'],
        'Floor Area (m2)': data['property_size'],
        'Area_grouped': data['area_grouped'],
    }])

app = Flask(__name__)
CORS(app)

@app.get('/health')
def health():
    return 'ok'

def _load_valuation_model():
    """Prefer Hugging Face Hub when configured; otherwise use local joblib."""
    local_path = PROJECT_ROOT / "models" / "rf_pipeline.joblib"
    repo = os.environ.get("HF_MODEL_REPO")

    if repo:
        try:
            model_path = hf_hub_download(
                repo_id=repo,
                filename="rf_pipeline.joblib",
                token=os.environ.get("HF_TOKEN"),
            )
            return joblib.load(model_path)
        except Exception as exc:
            if not local_path.exists():
                raise RuntimeError(
                    f"Failed to download model from {repo} and no local "
                    f"fallback at {local_path}: {exc}"
                ) from exc

    if local_path.exists():
        return joblib.load(local_path)

    raise RuntimeError(
        "No valuation model available. Set HF_MODEL_REPO or place "
        f"rf_pipeline.joblib at {local_path}."
    )


_model = None


def get_model():
    """Load the RF pipeline on first use so idle RSS stays lower on Render."""
    global _model
    if _model is None:
        _model = _load_valuation_model()
    return _model


def release_model():
    """Drop the forest so CrewAI can fit in Render's 512 MB cap."""
    global _model
    _model = None
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class _ModelProxy:
    def predict(self, *args, **kwargs):
        return get_model().predict(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(get_model(), name)


model = _ModelProxy()
mem("startup after imports")


def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1.0)
    return abs(a - b) / denom


def _validate_price_consistency(property_value, asking_price, deposit, loan):
    """Ensure Mobile/Web don't feed an inconsistent loan dossier."""
    if _rel_diff(property_value, asking_price) > PRICE_CONSISTENCY_TOLERANCE:
        raise ValueError(
            f"property_value ({property_value}) and asking_price ({asking_price}) "
            f"differ by more than {PRICE_CONSISTENCY_TOLERANCE:.0%}"
        )
    financed = deposit + loan
    if _rel_diff(financed, property_value) > PRICE_CONSISTENCY_TOLERANCE:
        raise ValueError(
            f"deposit + requested_loan_amount ({financed}) must approximately "
            f"equal property_value ({property_value}) "
            f"(tolerance {PRICE_CONSISTENCY_TOLERANCE:.0%})"
        )


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    missing = [f for f in PROPERTY_REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    input_df = _model_input_df(data)

    log_prediction = model.predict(input_df)[0]
    price_prediction = np.expm1(log_prediction)

    return jsonify({
        'predicted_price': round(float(price_prediction), 2)
    })


@app.route('/assess-affordability', methods=['POST'])
def affordability():
    data = request.get_json()

    required_fields = [
        'gross_annual_income', 'existing_monthly_debts', 'deposit',
        'property_value', 'requested_loan_amount',
    ]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        result = assess_affordability(
            gross_annual_income=data['gross_annual_income'],
            existing_monthly_debts=data['existing_monthly_debts'],
            deposit=data['deposit'],
            property_value=data['property_value'],
            requested_loan_amount=data['requested_loan_amount'],
            interest_rate=data.get('interest_rate', 4.0),
            term_years=data.get('term_years', 30),
            first_time_buyer=data.get('first_time_buyer', False),
        )
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    return jsonify(result)


@app.route('/assess-valuation', methods=['POST'])
def valuation():
    data = request.get_json()

    missing = [f for f in PROPERTY_REQUIRED_FIELDS if f not in data]
    if missing or 'asking_price' not in data:
        if 'asking_price' not in data:
            missing = list(missing) + ['asking_price']
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        result = assess_valuation(
            model=model,
            property_type=data['property_type'],
            county=data['county'],
            ber_rating=data['ber_rating'],
            number_of_bedrooms=data['number_of_bedrooms'],
            number_of_bathrooms=data['number_of_bathrooms'],
            property_size=data['property_size'],
            area_grouped=data['area_grouped'],
            asking_price=data['asking_price'],
            requested_loan_amount=data.get('requested_loan_amount'),
        )
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    return jsonify(result)


def _parse_agent_json(text):
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return json.loads(cleaned)


def _crew_output_text(result) -> str:
    """Use the task text only — not the full CrewAI object dump."""
    return str(getattr(result, "raw", None) or result).strip()


def _trim_trail(text, limit=TRAIL_MAX_CHARS):
    if not text:
        return text
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _macro_public(macro):
    """Audit-sized market payload: drop search snippets, keep a few sources."""
    if macro is None:
        return None
    data = macro.model_dump()
    data.pop("snippets", None)
    data["sources"] = (data.get("sources") or [])[:5]
    return data


@app.route('/committee', methods=['POST'])
def committee():
    data = request.get_json(silent=True) or {}
    
    stop_memory_monitor = start_memory_monitor()

    required_fields = [
        'gross_annual_income', 'existing_monthly_debts', 'deposit',
        'property_value', 'requested_loan_amount', 'asking_price',
        *PROPERTY_REQUIRED_FIELDS,
    ]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        _validate_price_consistency(
            property_value=float(data['property_value']),
            asking_price=float(data['asking_price']),
            deposit=float(data['deposit']),
            loan=float(data['requested_loan_amount']),
        )
        affordability_result = assess_affordability(
            gross_annual_income=data['gross_annual_income'],
            existing_monthly_debts=data['existing_monthly_debts'],
            deposit=data['deposit'],
            property_value=data['property_value'],
            requested_loan_amount=data['requested_loan_amount'],
            interest_rate=data.get('interest_rate', 4.0),
            term_years=data.get('term_years', 30),
            first_time_buyer=data.get('first_time_buyer', False),
        )
        mem("before get_model")
        loaded_model = get_model()
        mem("after get_model")
        valuation_result = assess_valuation(
            model=loaded_model,
            property_type=data['property_type'],
            county=data['county'],
            ber_rating=data['ber_rating'],
            number_of_bedrooms=data['number_of_bedrooms'],
            number_of_bathrooms=data['number_of_bathrooms'],
            property_size=data['property_size'],
            area_grouped=data['area_grouped'],
            asking_price=data['asking_price'],
            requested_loan_amount=data['requested_loan_amount'],
        )
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    release_model()
    mem("after release_model")

    applicant = {
        'gross_annual_income': data['gross_annual_income'],
        'existing_monthly_debts': data['existing_monthly_debts'],
        'deposit': data['deposit'],
        'property_value': data['property_value'],
        'requested_loan_amount': data['requested_loan_amount'],
        'interest_rate': data.get('interest_rate', 4.0),
        'term_years': data.get('term_years', 30),
        'first_time_buyer': data.get('first_time_buyer', False),
    }
    prop = {
        'property_type': data['property_type'],
        'county': data['county'],
        'ber_rating': data['ber_rating'],
        'number_of_bedrooms': data['number_of_bedrooms'],
        'number_of_bathrooms': data['number_of_bathrooms'],
        'property_size': data['property_size'],
        'area_grouped': data['area_grouped'],
        'asking_price': data['asking_price'],
        'requested_loan_amount': data['requested_loan_amount'],
    }

    affordability_trail = None
    valuation_trail = None
    market_trail = None
    strategist_raw = None
    macro = None
    set_valuation_cache = None
    for key, value in (
        ("CREWAI_DISABLE_TELEMETRY", "true"),
        ("OTEL_SDK_DISABLED", "true"),
        ("ANONYMIZED_TELEMETRY", "false"),
    ):
        os.environ.setdefault(key, value)
    try:
        mem("before crewai import")
        from agents.market_researcher import research_market
        from crews.affordability_crew import build_affordability_crew
        from crews.valuation_crew import build_valuation_crew
        from crews.market_crew import build_market_crew
        from crews.strategist_crew import build_strategist_crew
        from tools.al_tools import set_model, set_valuation_cache

        mem("after crewai import")
        set_model(None)
        set_valuation_cache(valuation_result)
        macro = research_market(county=data['county'])
        
        mem("before affordability crew")
        affordability_trail = _trim_trail(
            _crew_output_text(build_affordability_crew(applicant).kickoff())
        )
        mem("after affordability crew")
        gc.collect()

        mem("before valuation crew")
        valuation_trail = _trim_trail(
            _crew_output_text(build_valuation_crew(prop).kickoff())
        )
        mem("after valuation crew")
        gc.collect()

        mem("before market crew")
        market_trail = _trim_trail(
            _crew_output_text(build_market_crew(data['county']).kickoff())
        )
        mem("after market crew")
        gc.collect()

        mem("before strategist crew")
        strategist_raw = _crew_output_text(
            build_strategist_crew(
                affordability_result,
                valuation_result,
                macro.to_prompt_text(),
            ).kickoff()
        )
        mem("after strategist crew")

        decision = _parse_agent_json(strategist_raw)

    except RuntimeError as e:
        return jsonify({'error': str(e)}), 500
    except json.JSONDecodeError:
        return jsonify({
            'error': 'Strategist did not return valid JSON',
            'affordability': affordability_result,
            'valuation': valuation_result,
            'macro': _macro_public(macro),
            'affordability_trail': affordability_trail,
            'valuation_trail': valuation_trail,
            'market_trail': market_trail,
            'strategist_raw': _trim_trail(strategist_raw),
        }), 502
    finally:

        peak_memory = stop_memory_monitor()
        print(f"[MEMORY TEST] Committee peak memory: {peak_memory:.1f} MB")

        if set_valuation_cache is not None:
            set_valuation_cache(None)

    return jsonify({
        'affordability': affordability_result,
        'valuation': valuation_result,
        'macro': _macro_public(macro),
        'affordability_trail': affordability_trail,
        'valuation_trail': valuation_trail,
        'market_trail': market_trail,
        'decision': decision.get('decision'),
        'reasons': decision.get('reasons', []),
        'conditions': decision.get('conditions', []),
        'credit_memo': decision.get('credit_memo', ''),
    })


if __name__ == '__main__':
    app.run(debug=True)
