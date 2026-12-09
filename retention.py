import json
import re

OFFERS = {
    'CONTRACT_1Y': {
        'name': '1-year contract incentive',
        'description': 'Discount on the monthly bill in exchange for a 1-year contract',
        'max_discount_pct': 15, 'max_credit_usd': 0, 'channel': 'call', 'priority': 1,
        'why': 'Month-to-month customers churn the most; a commitment lowers the risk',
        'talking_point': 'Offer a monthly discount (up to the approved limit) for a 1-year contract.',
    },
    'ONBOARDING_CALL': {
        'name': 'Proactive onboarding call',
        'description': 'A friendly check-in call to fix any setup problem',
        'max_discount_pct': 0, 'max_credit_usd': 0, 'channel': 'call', 'priority': 2,
        'why': 'Customers in their first 12 months are the most likely to leave',
        'talking_point': 'Ask how the service is working and fix any early problem.',
    },
    'SECURITY_TRIAL': {
        'name': 'Free security and support trial',
        'description': '3 months free of Online Security and Tech Support',
        'max_discount_pct': 0, 'max_credit_usd': 0, 'channel': 'email', 'priority': 3,
        'why': 'Customers without online security or tech support churn far more',
        'talking_point': 'Offer 3 months free of Online Security and Tech Support.',
    },
    'AUTOPAY_CREDIT': {
        'name': 'Autopay bill credit',
        'description': 'One-time bill credit for switching to automatic payment',
        'max_discount_pct': 0, 'max_credit_usd': 5, 'channel': 'sms', 'priority': 4,
        'why': 'Electronic-check payers have the highest churn rate',
        'talking_point': 'Offer a small one-time credit for moving to automatic payment.',
    },
    'FIBER_PLAN_REVIEW': {
        'name': 'Fiber plan and price review',
        'description': "Review the fiber plan to make sure it fits the customer's usage and budget",
        'max_discount_pct': 10, 'max_credit_usd': 0, 'channel': 'call', 'priority': 5,
        'why': 'High-bill fiber customers churn more',
        'talking_point': 'Review the plan and price; a small discount is allowed if needed.',
    },
    'GENERAL_CHECKIN': {
        'name': 'Courtesy check-in',
        'description': 'A short courtesy message asking about their experience',
        'max_discount_pct': 0, 'max_credit_usd': 0, 'channel': 'email', 'priority': 9,
        'why': 'A low-cost touchpoint for any at-risk customer',
        'talking_point': 'Thank the customer and ask about their experience.',
    },
}
CHANNELS = {'call', 'sms', 'email'}


def eligible_offers(r) -> list:
    ids = []
    if r['Contract'] == 'Month-to-month':
        ids.append('CONTRACT_1Y')
    if r['tenure'] <= 12:
        ids.append('ONBOARDING_CALL')
    if r['InternetService'] != 'No' and (r['OnlineSecurity'] != 'Yes' or r['TechSupport'] != 'Yes'):
        ids.append('SECURITY_TRIAL')
    if r['PaymentMethod'] == 'Electronic check':
        ids.append('AUTOPAY_CREDIT')
    if r['InternetService'] == 'Fiber optic' and r['MonthlyCharges'] >= 80:
        ids.append('FIBER_PLAN_REVIEW')
    ids.append('GENERAL_CHECKIN')
    return sorted(ids, key=lambda i: OFFERS[i]['priority'])


def rule_plan(eligible: list) -> dict:
    chosen = eligible[:2]
    return {
        'summary': 'Rule-based plan from the approved offer catalogue.',
        'actions': [{'offer_id': i, 'rationale': OFFERS[i]['why'],
                     'channel': OFFERS[i]['channel'], 'priority': n + 1}
                    for n, i in enumerate(chosen)],
        'talking_points': [OFFERS[i]['talking_point'] for i in chosen],
        'message_draft': 'Thank you for being with us. ' +
                         ' '.join(OFFERS[i]['description'] + '.' for i in chosen),
    }


def build_prompt(facts: dict, drivers: dict, eligible: list) -> str:
    catalogue = [{'offer_id': i, 'name': OFFERS[i]['name'], 'description': OFFERS[i]['description'],
                  'max_discount_pct': OFFERS[i]['max_discount_pct'],
                  'max_credit_usd': OFFERS[i]['max_credit_usd']} for i in eligible]
    return (
        'You write retention plans for a telecom company.\n'
        'Customer facts: ' + json.dumps(facts) + '\n'
        'Main risk drivers (from the model): ' + json.dumps(drivers) + '\n'
        'Eligible offers (the ONLY offers you may use): ' + json.dumps(catalogue) + '\n\n'
        'Rules: choose 1 to 3 offers from the eligible list. Never invent offers, discounts or prices. '
        "Any percentage or dollar amount you mention must be exactly an allowed limit from the list. "
        "Do not mention the customer's bill amount.\n"
        "When you mention a discount say 'up to' (for example 'up to 15%'). "
        'Return ONLY valid JSON with this shape:\n'
        '{"summary": "one sentence", '
        '"actions": [{"offer_id": "...", "rationale": "short, based on the drivers", '
        '"channel": "call|sms|email", "priority": 1}], '
        '"talking_points": ["2 to 4 short points for the agent"], '
        '"message_draft": "short customer message, max 400 characters"}'
    )


def parse_and_validate(text: str, eligible: list) -> dict:
    text = (text or '').strip()
    text = re.sub(r'^```(?:json)?|```$', '', text, flags=re.M).strip()
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end < 0:
        raise ValueError('no JSON found')
    plan = json.loads(text[start:end + 1])

    if not isinstance(plan.get('summary'), str):
        raise ValueError('summary missing')
    actions = plan.get('actions')
    if not isinstance(actions, list) or not 1 <= len(actions) <= 3:
        raise ValueError('need 1-3 actions')
    seen = set()
    for a in actions:
        if a.get('offer_id') not in eligible:
            raise ValueError(f"offer not allowed: {a.get('offer_id')}")
        if a['offer_id'] in seen:
            raise ValueError('duplicate offer')
        seen.add(a['offer_id'])
        if a.get('channel') not in CHANNELS:
            raise ValueError('bad channel')
        if not isinstance(a.get('priority'), int) or not isinstance(a.get('rationale'), str):
            raise ValueError('bad action fields')
    tp = plan.get('talking_points')
    if not isinstance(tp, list) or not 1 <= len(tp) <= 5 or not all(isinstance(x, str) for x in tp):
        raise ValueError('bad talking_points')
    msg = plan.get('message_draft')
    if not isinstance(msg, str) or len(msg) > 600:
        raise ValueError('bad message_draft')

    ok_pct = {float(OFFERS[i]['max_discount_pct']) for i in eligible if OFFERS[i]['max_discount_pct']}
    ok_usd = {float(OFFERS[i]['max_credit_usd']) for i in eligible if OFFERS[i]['max_credit_usd']}
    blob = ' '.join([plan['summary'], msg] + tp + [a['rationale'] for a in actions])
    for n in re.findall(r'(\d+(?:\.\d+)?)\s*%', blob):
        if float(n) not in ok_pct:
            raise ValueError(f'unapproved percentage: {n}%')
    for n in re.findall(r'\$\s*(\d+(?:\.\d+)?)', blob):
        if float(n) not in ok_usd:
            raise ValueError(f'unapproved amount: ${n}')
    return {k: plan[k] for k in ('summary', 'actions', 'talking_points', 'message_draft')}