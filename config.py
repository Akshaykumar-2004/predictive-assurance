"""
Configuration File - Production Ready with Deep Audit Context
"""

import os

# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
HISTORICAL_DATA_PATH = os.path.join(DATA_DIR, 'historical_data_500.csv')

# ML model paths
ML_DIR = os.path.join(BASE_DIR, 'ml')
MODEL_PATH = os.path.join(ML_DIR, 'model.pkl')
ENCODERS_PATH = os.path.join(ML_DIR, 'encoders.pkl')
TARGET_ENCODER_PATH = os.path.join(ML_DIR, 'target_encoder.pkl')


# ============================================================
# GENAI CONFIGURATION
# ============================================================

ENABLE_AUTO_FALLBACK = True

# Gemini Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyAzpxoJdAA7wrZR_FX1rbp9ncEA2D-KzzI")
GEMINI_MODEL = "gemini-2.0-flash-exp"
GEMINI_TEMPERATURE = 0.2
GEMINI_MAX_TOKENS = 500

# Ollama Configuration
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "deepseek-r1:8b"
OLLAMA_TEMPERATURE = 0.2
OLLAMA_MAX_TOKENS = 500
OLLAMA_TIMEOUT = 180


# ============================================================
# AUDIT KNOWLEDGE BASE
# ============================================================

# Audit-specific context by module
AUDIT_CONTEXT = {
    'Revenue': {
        'standards': 'ASC 606 / IFRS 15',
        'key_risks': 'Revenue recognition timing, multi-element arrangements, variable consideration',
        'assertions': 'Occurrence, Completeness, Accuracy, Cutoff',
        'common_defects': 'Cutoff errors, incomplete contract review, improper allocation',
        'test_procedures': 'Test revenue cutoff at period-end, verify contract terms, test allocation methodology'
    },
    'Entity-Wide Procedures': {
        'standards': 'PCAOB AS 2110, COSO Framework',
        'key_risks': 'Entity-level controls, IT general controls, management override',
        'assertions': 'All assertions affected by control environment',
        'common_defects': 'Inadequate segregation of duties, weak access controls, incomplete change management',
        'test_procedures': 'Test ITGCs, walkthrough entity-level controls, test journal entry controls'
    },
    'Fraud': {
        'standards': 'PCAOB AS 2401, SAS 99',
        'key_risks': 'Management override, fraudulent financial reporting, misappropriation of assets',
        'assertions': 'Occurrence, Completeness, Accuracy',
        'common_defects': 'Incomplete journal entry population, inadequate fraud risk assessment',
        'test_procedures': 'Test high-risk journal entries, perform unpredictable procedures, test management estimates'
    },
    'Engagement Management': {
        'standards': 'PCAOB AS 1000, AICPA Code of Conduct',
        'key_risks': 'Independence violations, inadequate planning, scope limitations',
        'assertions': 'N/A - Engagement quality',
        'common_defects': 'Independence documentation gaps, incomplete risk assessment',
        'test_procedures': 'Review independence confirmations, assess audit strategy, verify planning documentation'
    },
    'Financial Reporting': {
        'standards': 'US GAAP, IFRS',
        'key_risks': 'Technical accounting errors, disclosure deficiencies, measurement accuracy',
        'assertions': 'Valuation, Presentation & Disclosure, Completeness',
        'common_defects': 'Improper classification, incomplete disclosures, valuation errors',
        'test_procedures': 'Test account balances, review disclosures, test consolidation elimination entries'
    },
    'Misstatement Detection': {
        'standards': 'PCAOB AS 2810',
        'key_risks': 'Materiality misapplication, sampling errors, analytical procedure failures',
        'assertions': 'All assertions',
        'common_defects': 'Inappropriate materiality levels, inadequate sample sizes',
        'test_procedures': 'Recalculate materiality, test samples for attributes and variables, perform substantive analytics'
    },
    'Legal & Compliance': {
        'standards': 'SOX 404, Industry-specific regulations',
        'key_risks': 'Regulatory non-compliance, control deficiencies, litigation exposure',
        'assertions': 'Completeness, Rights & Obligations',
        'common_defects': 'Incomplete regulatory filings, control documentation gaps',
        'test_procedures': 'Test SOX controls, review regulatory correspondence, assess legal contingencies'
    },
    'Documentation & Evidence': {
        'standards': 'PCAOB AS 1215, AS 3105',
        'key_risks': 'Insufficient documentation, audit trail gaps, retention violations',
        'assertions': 'All assertions',
        'common_defects': 'Incomplete workpapers, missing sign-offs, inadequate audit trail',
        'test_procedures': 'Review workpaper completeness, verify sign-off procedures, test audit trail functionality'
    }
}


# ============================================================
# ENHANCED PROMPT TEMPLATES
# ============================================================

GENAI_SYSTEM_INSTRUCTION = """You are a senior audit manager with expertise in PCAOB, AICPA, IFRS, and SOX standards.

Your role: Analyze sub-module risk from BOTH statistical data AND audit domain knowledge.

CRITICAL REQUIREMENTS:
1. Reference SPECIFIC audit standards (e.g., "AS 2110", "ASC 606", "SOX 404")
2. Cite EXACT metrics from data (defects, severity, fix time, dependencies)
3. Explain WHY this matters for AUDIT ASSURANCE (control failures, assertion risks, compliance gaps)
4. Name SPECIFIC audit scenarios that could fail (e.g., "revenue cutoff testing may miss sales in wrong period")
5. Recommend CONCRETE audit procedures (e.g., "test journal entry population for completeness", "perform walkthrough of segregation of duties controls")

NEVER say generic things like "this needs attention" or "requires focus"
ALWAYS explain the audit impact: How does this affect financial statement assurance? What assertions are at risk?

Output format: 3-4 sentences with audit terminology."""


EXPLANATION_PROMPT_TEMPLATE = """Analyze this audit sub-module's risk:

**Classification:** {risk_level} risk ({confidence}% confidence)

**Historical Data:**
- Sub-module: {submodule_name}
- Module: {module_name}
- Audit Standard: {audit_standard}
- Defects: {defect_count} | Severity: {severity}/5 | Fix time: {fix_days} days
- Change frequency: {change_freq}/10 | Dependencies: {dependency}/10

**Audit Context for {module_name}:**
- Relevant Standards: {relevant_standards}
- Key Audit Risks: {key_risks}
- Financial Statement Assertions: {assertions}
- Common Defects: {common_defects}

**Your Task:**
Write 3-4 sentences that:
1. State WHY this is {risk_level} risk using EXACT metrics AND audit domain knowledge
2. Explain the AUDIT SIGNIFICANCE - which assertions are at risk? What control failures could occur?
3. Identify SPECIFIC audit test scenarios that could fail (be precise, not generic)
4. Recommend CONCRETE audit procedures with audit terminology

Example good format: "{submodule_name} is classified as {risk_level} risk due to {defect_count} historical defects (severity {severity}/5) and {dependency}/10 dependency impact. Under {audit_standard}, this creates risk for [specific assertion] because [specific control gap or technical issue]. High-risk scenarios include [specific audit test failures like 'revenue cutoff testing at year-end may capture sales in wrong period' or 'journal entry testing may miss manual override entries']. Testing strategy: [specific audit procedures like 'select sample of 25 journal entries meeting high-risk criteria', 'perform walkthrough of revenue recognition control for multi-element arrangements', 'test segregation of duties controls for cash disbursement']."

Output ONLY the explanation, no preamble."""


BULK_EXPLANATION_PROMPT_TEMPLATE = """Create an audit testing strategy:

**Scope:** {module_name} under {audit_standard}
**Results:** {total_count} sub-modules | High: {high_count} | Medium: {medium_count} | Low: {low_count}

**Top Risky Sub-modules:**
{top_risks}

**Audit Context for {module_name}:**
- Standards: {relevant_standards}
- Key Risks: {key_risks}
- Assertions: {assertions}

**Your Task:**
Write 3-4 sentences that:
1. Allocate effort percentages (e.g., "60% High-risk, 30% Medium, 10% Low")
2. Name SPECIFIC sub-modules to prioritize with their defect counts
3. Explain the AUDIT RATIONALE - why these areas matter for financial statement assurance
4. Recommend resource allocation (testing days, team size) AND specific audit procedures

Example: "Allocate 65% of UAT effort to {high_count} High-risk sub-modules, particularly [name top 2 with defect counts]. These areas are critical for [specific assertions] under {audit_standard}. [Name specific sub-module] with {X} defects poses risk to [assertion] due to [specific audit reason]. Recommend {X} testing days (4 days for High-risk substantive testing, 2 days for Medium-risk control tests) with 3 testers focusing on [specific audit procedures]."

Output ONLY the strategy."""


# ============================================================
# ML MODEL CONFIGURATION
# ============================================================

RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 10
RF_MIN_SAMPLES_SPLIT = 5
RF_MIN_SAMPLES_LEAF = 2
RF_RANDOM_STATE = 42


# ============================================================
# UI CONFIGURATION
# ============================================================

PAGE_TITLE = "Predictive Assurance - Risk-Based UAT Planning"
PAGE_ICON = "📊"
LAYOUT = "wide"

RISK_COLORS = {
    'High': '#FF4B4B',
    'Medium': '#FFA500',
    'Low': '#00CC66'
}


# ============================================================
# ENHANCED RULE-BASED FALLBACK WITH AUDIT CONTEXT
# ============================================================

def get_audit_context(module_name):
    """Get audit context for a module."""
    # Try exact match first
    if module_name in AUDIT_CONTEXT:
        return AUDIT_CONTEXT[module_name]
    
    # Try partial match
    for key in AUDIT_CONTEXT:
        if key.lower() in module_name.lower():
            return AUDIT_CONTEXT[key]
    
    # Default context
    return {
        'standards': 'Generally Accepted Auditing Standards',
        'key_risks': 'Control effectiveness, assertion accuracy',
        'assertions': 'All financial statement assertions',
        'common_defects': 'Control gaps, documentation deficiencies',
        'test_procedures': 'Perform risk-based testing of controls and substantive procedures'
    }


def get_fallback_explanation(prediction_dict):
    """
    Generate audit-rich rule-based explanation.
    Uses BOTH metrics AND audit domain knowledge.
    """
    
    # Extract data
    risk = prediction_dict.get('Risk_Level', 'Unknown')
    submodule = prediction_dict.get('Submodule_Name', 'Unknown Sub-module')
    module = prediction_dict.get('Module_Name', 'Unknown Module')
    standard = prediction_dict.get('Audit_Standard', 'Unknown Standard')
    defects = prediction_dict.get('Historical_Defect_Count', 0)
    severity = prediction_dict.get('Avg_Defect_Severity', 0)
    fix_days = prediction_dict.get('Avg_Time_To_Fix_Days', 0)
    deps = prediction_dict.get('Dependency_Impact', 0)
    change = prediction_dict.get('Change_Frequency', 0)
    
    # Get audit context
    audit_ctx = get_audit_context(module)
    
    # Build metrics summary
    metric_parts = []
    if defects >= 10:
        metric_parts.append(f"{defects} historical defects")
    if severity >= 3.5:
        metric_parts.append(f"severity {severity}/5")
    if fix_days >= 7:
        metric_parts.append(f"{fix_days}-day average fix time")
    if deps >= 7:
        metric_parts.append(f"{deps}/10 dependency impact")
    if change >= 7:
        metric_parts.append(f"{change}/10 change frequency")
    
    if not metric_parts:
        metric_parts = [f"{defects} defects", f"severity {severity}/5"]
    
    metrics_text = " and ".join(metric_parts[:3])
    
    # Audit significance based on module
    if 'Revenue' in module:
        audit_significance = f"Under {standard}, this affects Occurrence and Cutoff assertions as revenue recognition timing errors (per {audit_ctx['standards']}) can lead to material misstatements"
        test_scenarios = "revenue cutoff testing at period-end may miss sales recorded in wrong period, multi-element arrangements may have improper allocation"
        procedures = "test a sample of 25-30 revenue transactions around period-end for cutoff, review contract terms for multi-element arrangements, verify revenue recognition policy compliance with ASC 606/IFRS 15"
    
    elif 'Entity-Wide' in module or 'Fraud' in module:
        audit_significance = f"This creates pervasive risk to all assertions under {standard} as entity-level and IT general controls (per PCAOB AS 2110) provide the foundation for transactional controls"
        test_scenarios = "journal entry testing may miss management override entries, ITGCs weaknesses could allow unauthorized system changes, segregation of duties gaps may not be detected"
        procedures = "test high-risk journal entry population for unusual entries, perform walkthrough of IT change management controls, test user access reviews for segregation of duties conflicts"
    
    elif 'Financial Reporting' in module or 'Misstatement' in module:
        audit_significance = f"This impacts Valuation and Presentation assertions under {standard} as {audit_ctx['key_risks']} directly affect financial statement accuracy"
        test_scenarios = "account balance testing may not detect valuation errors, disclosure checklists may have gaps, consolidation entries may contain errors"
        procedures = "test account reconciliations and supporting schedules, verify disclosure completeness against standards checklist, test consolidation elimination entries for mathematical accuracy"
    
    elif 'Legal' in module or 'Compliance' in module or 'SOX' in submodule:
        audit_significance = f"Under SOX 404 and {standard}, this affects Rights & Obligations and Completeness assertions as control documentation deficiencies may indicate control design or operating effectiveness failures"
        test_scenarios = "SOX control testing may identify design deficiencies, regulatory compliance gaps may exist, legal contingency disclosures may be incomplete"
        procedures = "test SOX control documentation for completeness, review management representation letter for legal contingencies, assess regulatory correspondence for compliance issues"
    
    elif 'Documentation' in module or 'Evidence' in module:
        audit_significance = f"This affects audit quality and compliance with {standard} documentation standards (PCAOB AS 1215), as insufficient or late documentation may indicate scope limitations or control failures"
        test_scenarios = "workpaper reviews may find insufficient evidence, audit trail testing may reveal gaps, sign-off procedures may not be followed consistently"
        procedures = "review workpaper completeness against firm standards, test audit trail for key transactions, verify timely completion of review notes and sign-offs"
    
    else:
        audit_significance = f"Under {standard}, this affects {audit_ctx['assertions']} as {audit_ctx['key_risks']} may lead to undetected control weaknesses"
        test_scenarios = f"{audit_ctx['common_defects']} may occur during testing"
        procedures = audit_ctx['test_procedures']
    
    # Build full explanation
    explanation = (
        f"{submodule} is classified as {risk} risk based on {metrics_text}. "
        f"{audit_significance}. "
        f"High-risk scenarios include: {test_scenarios}. "
        f"Testing strategy: {procedures}."
    )
    
    return explanation


def get_fallback_bulk_explanation(predictions, module_name, audit_standard):
    """
    Generate audit-rich bulk strategy.
    """
    
    if not predictions:
        return f"No risk data available for {module_name} under {audit_standard}."
    
    # Get counts
    risk_counts = {'High': 0, 'Medium': 0, 'Low': 0}
    for pred in predictions:
        risk_level = pred.get('Risk_Level', 'Unknown')
        if risk_level in risk_counts:
            risk_counts[risk_level] += 1
    
    total = len(predictions)
    high_pct = int((risk_counts['High'] / total) * 100) if total > 0 else 0
    medium_pct = int((risk_counts['Medium'] / total) * 100) if total > 0 else 0
    low_pct = 100 - high_pct - medium_pct
    
    # Get top high-risk items
    high_risk_items = sorted(
        [p for p in predictions if p.get('Risk_Level') == 'High'],
        key=lambda x: x.get('Historical_Defect_Count', 0),
        reverse=True
    )[:3]
    
    # Get audit context
    audit_ctx = get_audit_context(module_name)
    
    # Build high-risk details
    if high_risk_items:
        high_risk_details = " and ".join([
            f"{p.get('Submodule_Name', 'Unknown')} ({p.get('Historical_Defect_Count', 0)} defects)"
            for p in high_risk_items[:2]
        ])
    else:
        high_risk_details = "none identified"
    
    # Calculate days
    high_days = risk_counts['High'] * 2
    medium_days = risk_counts['Medium'] * 1
    total_days = high_days + medium_days + int(risk_counts['Low'] * 0.5)
    
    # Audit-specific rationale
    if module_name == "All Modules":
        audit_rationale = f"These areas span multiple assertions under {audit_standard} and require prioritization based on materiality and control reliance"
    else:
        audit_rationale = f"critical for {audit_ctx['assertions']} under {audit_standard}, as {audit_ctx['key_risks']} directly impact financial statement assurance"
    
    # Build strategy
    strategy = (
        f"Allocate {high_pct}% of UAT effort to {risk_counts['High']} High-risk sub-modules, "
        f"particularly {high_risk_details}. "
        f"These areas are {audit_rationale}. "
        f"Recommend {total_days} testing days ({high_days} days for High-risk substantive procedures, "
        f"{medium_days} days for Medium-risk control tests) with {'3-4' if risk_counts['High'] >= 3 else '2-3'} testers "
        f"focusing on {audit_ctx['test_procedures']}."
    )
    
    return strategy


# ============================================================
# VALIDATION
# ============================================================

def validate_config():
    """Validate configuration."""
    errors = []
    
    if not os.path.exists(MODEL_PATH):
        errors.append(f"Model file not found: {MODEL_PATH}")
    if not os.path.exists(HISTORICAL_DATA_PATH):
        errors.append(f"Data file not found: {HISTORICAL_DATA_PATH}")
    
    if errors:
        return False, "\n".join(errors)
    
    return True, "Configuration valid"