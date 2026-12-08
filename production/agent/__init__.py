"""Medical AI Chatbot: an LLM (Groq) that orchestrates read-only tools.

The LLM never decides anything about a case: every prediction, signal and
decision comes from ProductionService, and the raw tool results are returned
to the client next to the LLM's text.
"""
