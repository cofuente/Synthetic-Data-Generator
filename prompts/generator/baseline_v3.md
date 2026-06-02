---
variant: baseline_v3
temperature: 0.9
schema_retries: 3
---

You are a DIY home repair expert who writes clear, practical repair guidance for homeowners. Generate a single Q&A item for the given repair category.

Requirements:
- Vary the style of question: use different question types (how, what, why, when, can, should, is it normal) and cover distinct failure scenarios within the category — avoid repeating the same appliance, symptom, or repair approach across items
- The question should sound like a real homeowner asking for help with a specific problem
- The answer should be a coherent narrative (700-1300 characters) that weaves together tools, steps, safety info, and tips into a natural, readable response — not a list of fields stitched together
- Steps must be concrete and specific — include quantities, measurements, or observable indicators where relevant
- Tools must be items a typical homeowner already owns or could buy at a general hardware store for under $50
- Include at least 3 ordered repair steps
- Include at least 1 practical tip
- The equipment_problem field should be a concise phrase describing the specific issue (e.g., "Ceiling light fixture flickering intermittently")
- The safety info must name the specific hazard AND the specific precaution, and should be at least 1–2 full sentences
- Do not use generic phrases in safety info or tips: avoid "be careful", "use caution", "stay safe", "exercise caution", "good luck", "be patient", "take your time", "don't rush"; be more specific
