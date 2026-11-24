"""Labels and keys of the Query/Prompt page."""

SESSION = "__session__"


AUTO_PIPELINE = "auto"  # the orchestrator agent picks the pipeline


AUTO = "auto"


TIER_ICON = {"lite": "⚡ lite", "large": "🧠 large"}


NEW_CHAT = "__new__"


CACHE_LABELS = {"semantic": "Semantic cache (same meaning)",
                "hybrid": "Hybrid cache (meaning + keywords)",
                "exact": "Fixed cache (same question)", "none": "No cache"}


REWRITE_LABELS = {"off": "Off: normal search", "fallback": "Only when search finds nothing",
                  "always": "Always: rewrite before searching"}
WITH_LLM, WITHOUT_LLM = "Ask query with LLM", "Ask without LLM"
