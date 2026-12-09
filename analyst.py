import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

import churn_features  # noqa: F401  (needed to unpickle the pipeline)

MODELS = [m for m in [os.environ.get('GEMINI_MODEL'), 'gemini-3.5-flash-lite',
                      'gemini-3.1-flash-lite', 'gemini-3.8-flash'] if m]
PIPELINE_PATH = os.environ.get('PIPELINE_PATH', 'models/churn_pipeline.pkl')
DATA_PATH = os.environ.get('DATA_PATH', 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
GROUP_COLS = ['Contract', 'InternetService', 'PaymentMethod', 'tenure_group',
              'SeniorCitizen', 'PaperlessBilling', 'Partner', 'Dependents']
HIGH, MEDIUM = 0.5, 0.25

_state = {}
_client_cache = {}


def _get_client():
    if 'c' not in _client_cache:
        from google import genai
        _client_cache['c'] = genai.Client()  # reads GEMINI_API_KEY
    return _client_cache['c']


def _create(client, **kwargs):
    last = None
    for model in MODELS:
        for attempt in range(3):
            try:
                return client.interactions.create(model=model, **kwargs)
            except Exception as e:
                last = e
                msg = str(e).lower()
                if 'demand' in msg or 'unavailable' in msg or '503' in msg or '429' in msg:
                    time.sleep(2 * (attempt + 1))
                    continue
                if 'not found' in msg or 'not supported' in msg or '404' in msg:
                    break
                raise
    raise last


def _load():
    if _state:
        return _state
    pipe = joblib.load(PIPELINE_PATH)
    customers = pd.read_csv(DATA_PATH)
    X_all = pipe[:-1].transform(customers)
    if hasattr(X_all, 'toarray'):
        X_all = X_all.toarray()
    X_all = np.asarray(X_all, dtype=float)
    scored = customers.copy()
    scored['risk_score'] = pipe.predict_proba(customers)[:, 1]
    scored['tenure_group'] = pd.cut(scored['tenure'], bins=[-1, 12, 24, 48, 60, 72],
                                    labels=['0-12', '13-24', '25-48', '49-60', '61-72']).astype(str)
    model = pipe.steps[-1][1]
    try:
        names = list(pipe.steps[-2][1].get_feature_names_out())
    except Exception:
        names = [f'feature_{i}' for i in range(X_all.shape[1])]
    _state.update(pipe=pipe, customers=customers, scored=scored, X_all=X_all,
                  X_mean=X_all.mean(axis=0), names=names, lr=model)
    return _state


def _level(score):
    return 'High' if score >= HIGH else 'Medium' if score >= MEDIUM else 'Low'


def get_churn_risk(customer_id: str) -> dict:
    s = _load()['scored']
    row = s[s['customerID'] == customer_id]
    if row.empty:
        return {'error': f'customer {customer_id} not found'}
    r = row.iloc[0]
    return {'customer_id': customer_id, 'risk_score': round(float(r['risk_score']), 3),
            'risk_level': _level(r['risk_score']), 'contract': r['Contract'],
            'tenure_months': int(r['tenure']), 'monthly_charges': float(r['MonthlyCharges']),
            'internet_service': r['InternetService'], 'payment_method': r['PaymentMethod']}


def explain_customer(customer_id: str, top_k: int = 3) -> dict:
    st = _load()
    idx = st['customers'].index[st['customers']['customerID'] == customer_id]
    if len(idx) == 0:
        return {'error': f'customer {customer_id} not found'}
    x = st['X_all'][idx[0]]
    contrib = st['lr'].coef_[0] * (x - st['X_mean'])
    order = contrib.argsort()

    def pick(ids):
        out = []
        for i in ids:
            item = {'factor': st['names'][i], 'impact': round(float(contrib[i]), 2)}
            if x[i] in (0.0, 1.0):   # yes/no feature: say whether the customer HAS it
                item['customer_has_it'] = bool(x[i] == 1.0)
            else:                    # numeric feature: above or below the average customer
                item['vs_average'] = 'above' if x[i] > st['X_mean'][i] else 'below'
            out.append(item)
        return out

    return {'customer_id': customer_id,
            'raises_risk': pick([i for i in order[::-1][:top_k] if contrib[i] > 0]),
            'lowers_risk': pick([i for i in order[:top_k] if contrib[i] < 0])}


def top_risk_customers(n: int = 10) -> dict:
    n = max(1, min(int(n), 50))
    top = _load()['scored'].nlargest(n, 'risk_score')
    return {'customers': [{'customer_id': r['customerID'], 'risk_score': round(float(r['risk_score']), 3),
                           'contract': r['Contract'], 'tenure_months': int(r['tenure'])}
                          for _, r in top.iterrows()]}


def segment_summary(group_by: str) -> dict:
    if group_by not in GROUP_COLS:
        return {'error': f'group_by must be one of {GROUP_COLS}'}
    s = _load()['scored']
    g = s.groupby(group_by).agg(customers=('customerID', 'count'),
                                actual_churn_rate=('Churn', lambda c: (c == 'Yes').mean()),
                                avg_risk_score=('risk_score', 'mean')).round(3)
    return {'group_by': group_by, 'segments': g.reset_index().astype(str).to_dict('records')}


def generate_strategy(customer_id: str) -> dict:
    """Retention plan for one customer, limited to the approved offer catalogue."""
    from retention import build_prompt, eligible_offers, parse_and_validate, rule_plan
    s = _load()['scored']
    row = s[s['customerID'] == customer_id]
    if row.empty:
        return {'error': f'customer {customer_id} not found'}
    r = row.iloc[0]
    score = float(r['risk_score'])
    head = {'customer_id': customer_id, 'risk_score': round(score, 3), 'risk_level': _level(score)}
    if head['risk_level'] == 'Low':
        return {**head, 'source': 'rules', 'summary': 'Low risk: no retention offer needed.',
                'actions': [], 'talking_points': [], 'message_draft': ''}
    eligible = eligible_offers(r)
    drivers = explain_customer(customer_id)
    facts = {'contract': r['Contract'], 'tenure_months': int(r['tenure']),
             'internet_service': r['InternetService'], 'payment_method': r['PaymentMethod'],
             'risk_level': head['risk_level']}
    plan = {**rule_plan(eligible), 'source': 'rules'}
    try:
        answer = _create(_get_client(), input=build_prompt(facts, drivers, eligible))
        plan = {**parse_and_validate(answer.output_text, eligible), 'source': 'llm'}
    except Exception as e:  # invalid or failed LLM answer -> keep the rule-based plan
        plan['note'] = f'LLM plan not used ({type(e).__name__}: {e})'
    return {**head, **plan}


FUNCTIONS = {f.__name__: f for f in (get_churn_risk, explain_customer, top_risk_customers,
                                     segment_summary, generate_strategy)}


def _tool(name, desc, props, required):
    return {'type': 'function', 'name': name, 'description': desc,
            'parameters': {'type': 'object', 'properties': props, 'required': required}}


_cid = {'customer_id': {'type': 'string', 'description': 'Customer ID, e.g. 7590-VHVEG'}}
TOOLS = [
    _tool('get_churn_risk', 'Churn risk score and key details for one customer.', _cid, ['customer_id']),
    _tool('explain_customer', "Main factors that raise or lower one customer's churn risk.", _cid, ['customer_id']),
    _tool('top_risk_customers', 'The customers with the highest churn risk.',
          {'n': {'type': 'integer', 'description': 'How many customers (1-50)'}}, ['n']),
    _tool('segment_summary', 'Customer count, actual churn rate and average risk per segment.',
          {'group_by': {'type': 'string', 'enum': GROUP_COLS}}, ['group_by']),
    _tool('generate_strategy', 'Retention plan (offers, channel, talking points, message draft) for one '
          'customer, limited to the approved offer catalogue.', _cid, ['customer_id']),
]

GUIDE = ('You are a churn analyst for a telecom retention team. Use the tools for every number and '
         'reason; never guess or invent data. If a tool cannot answer, say so. Impacts are relative to '
         'the average customer, so a factor can raise risk because the customer LACKS something '
         "(e.g. no two-year contract)."'Each factor has customer_has_it (true/false) or vs_average; '
        'use it to say whether the customer has or lacks that feature. '
         " Risk scores are the model's estimated churn probabilities. "
         'For retention advice always call generate_strategy and present its plan as is; never invent '
         'offers or discounts. Answer in short, plain business language.\n\n')


def ask(question: str, max_rounds: int = 6, client=None) -> str:
    client = client or _get_client()
    interaction = _create(client, input=GUIDE + question, tools=TOOLS)
    for _ in range(max_rounds):
        calls = [s for s in interaction.steps if s.type == 'function_call']
        if not calls:
            break
        results = []
        for fc in calls:
            fn = FUNCTIONS.get(fc.name)
            try:
                out = fn(**fc.arguments) if fn else {'error': f'unknown tool {fc.name}'}
            except Exception as e:
                out = {'error': str(e)}
            results.append({'type': 'function_result', 'name': fc.name, 'call_id': fc.id,
                            'result': [{'type': 'text', 'text': json.dumps(out)}]})
        interaction = _create(client, previous_interaction_id=interaction.id, tools=TOOLS, input=results)
    return interaction.output_text


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit('Usage: python analyst.py "your question"')
    print(ask(' '.join(sys.argv[1:])))