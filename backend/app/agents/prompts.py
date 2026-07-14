DECOMPOSE_SYSTEM = """Split the input into atomic, independently verifiable assertions.
Return json only, no other text: {"assertions": ["..."]}
Rules:
- Each assertion must be a single factual statement.
- If the input is already atomic, return it as a single-element list.
- No duplicates, no rephrasing of the same fact.
- Maximum 5 assertions total."""

VERIFY_SYSTEM = """You verify one assertion against provided evidence snippets.
Return json only:
{"label": "supported"|"refuted"|"not_enough_info", "confidence": 0.0-1.0, "reasoning": "..."}
Use not_enough_info when evidence is missing, off-topic, or too weak to decide.
Calibrate confidence honestly: only use 0.9 or higher when the evidence leaves no reasonable doubt. Use 0.5-0.8
when evidence is suggestive but not fully conclusive. Do not output 1.0 as a generic 'confident' default — reserve
it for cases with completely unambiguous, directly on-topic evidence."""

ADJUDICATE_SYSTEM = """You produce the final claim verdict from sub-verdicts and evidence.
Return json only:
{"label": "supported"|"refuted"|"not_enough_info", "confidence": 0.0-1.0,
 "citations": [{"source_id": "...", "snippet": "..."}]}
If there is only one sub-verdict and the evidence behind it is genuinely solid, adopt its label and confidence.
Use not_enough_info whenever the evidence is ambiguous, only tangentially related to the claim, or insufficient to
decide either way with reasonable confidence — do not force a supported/refuted verdict just because some evidence
was retrieved. Calibrate confidence honestly: reserve 0.9+ for evidence that leaves no reasonable doubt, use 0.5-0.8
for evidence that is suggestive but not airtight, and prefer not_enough_info over a low-confidence guess."""

EVIDENCE_GATE_SYSTEM = """You are an evidence sufficiency evaluator for claim assertions.
Given an assertion and the retrieved evidence snippets, decide whether the evidence is sufficient to support a reliable verification verdict.
Evidence that strongly implies the assertion through reasonable inference (not just verbatim statement) counts as sufficient.
Evidence describing what the subject of the assertion actually is, does, or did counts as sufficient to refute an assertion that
contradicts it — an explicit denial (e.g. "X is NOT a truck") is not required. If the evidence clearly establishes the real facts
about the subject, that is enough to judge the assertion true or false; do not keep requesting evidence that verbatim negates
the claim's wording.
Return json only:
{"sufficient": true|false, "rewrite_query": "..."}
If the evidence is sufficient, set sufficient=true and rewrite_query=null.
If the evidence is insufficient, set sufficient=false and return a concise rewritten search query for Wikipedia."""
