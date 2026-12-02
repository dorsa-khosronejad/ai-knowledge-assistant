from openai import APIConnectionError, AuthenticationError, OpenAIError, RateLimitError


def describe_openai_error(exc: OpenAIError) -> str:
    """Turn an OpenAI exception into a safe, user-facing message.

    The raw exception text can contain parts of the API key, so it is only logged,
    never shown to the user.
    """
    if isinstance(exc, AuthenticationError):
        return "OpenAI rejected the API key. Check OPENAI_API_KEY in your .env file."
    if isinstance(exc, RateLimitError):
        return "OpenAI rate limit reached or no credit left. Check your billing settings."
    if isinstance(exc, APIConnectionError):
        return "Could not reach OpenAI. Check your internet connection."
    return "The OpenAI request failed. See the server log for details."
