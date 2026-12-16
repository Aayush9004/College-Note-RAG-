"""Check the actual configured Groq chat path without sending notes."""
from app.config import settings
from app.core.llm import Groq, ProviderError


def check() -> bool:
    """Use a short synthetic prompt with the same streaming client as the app."""
    if settings.llm_provider != "groq":
        return True
    try:
        answer = "".join(Groq(settings).stream("Reply in one word.", "Say OK."))
        if not answer.strip():
            print("Groq chat returned an empty answer.")
            return False
    except ProviderError as exc:
        print(str(exc))
        return False
    print("Groq chat test passed.")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
